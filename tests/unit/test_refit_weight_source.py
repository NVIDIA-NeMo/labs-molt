# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""What a weight sync hands to vLLM's weight-transfer engine.

`ActorWeights` is the trainer's `WeightSource`: vLLM sizes its receive buffers from `metadata` and
reads the bytes from `iter_full`, so the two must list the same tensors in the same order, and each
tensor must carry the checkpoint name vLLM loads it under.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from nemo_automodel.components._peft.lora import LinearLoRA
from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextEngramTableConfig
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

from molt.trainer.fsdp.refit import ActorWeights, gather_full_param


def _model(tied: bool) -> nn.Module:
    model = nn.Module()
    model.config = SimpleNamespace(tie_word_embeddings=tied)
    model.embed_tokens = nn.Embedding(8, 4)
    model.router = nn.Linear(4, 2, bias=False).double()  # a weight kept in another dtype
    model.lm_head = nn.Linear(4, 8, bias=False)
    model.register_buffer("position_ids", torch.arange(8))  # not floating: never a weight
    return model


def test_metadata_lists_what_iter_full_yields():
    source = ActorWeights(_model(tied=False), ep_size=1)
    sent = list(source.iter_full())
    assert [name for name, _ in sent] == ["embed_tokens.weight", "router.weight", "lm_head.weight"]
    assert [(m.name, m.dtype, m.shape) for m in source.metadata] == [
        (name, weight.dtype, tuple(weight.shape)) for name, weight in sent
    ]
    assert dict(sent)["router.weight"].dtype == torch.float64  # each tensor keeps its own dtype


def test_only_the_ngram_table_is_left_out_and_only_by_its_switch():
    """A frozen weight is sent like any other: vLLM may pack it into one tensor with trained weights,
    and reloads that tensor whole. So is an n-gram table frozen some other way (LoRA freezes the whole
    base model). --actor.freeze_ngram_embedding alone leaves the table out, and the engines keep
    theirs. The table is known by its module type, as each model names it differently."""
    model = _model(tied=False)
    model.engram = Qwen3_8_FlashNextEngramTableConfig(num_embeddings=16, embedding_dim=4).build(process_group=None)
    model.requires_grad_(False)
    weights = ["embed_tokens.weight", "router.weight", "lm_head.weight", "engram.weight"]
    assert [m.name for m in ActorWeights(model, ep_size=1).metadata] == weights

    source = ActorWeights(model, ep_size=1, freeze_ngram_embedding=True)
    assert [m.name for m in source.metadata] == weights[:3]
    assert source.unsent_tables == [model.engram]


def test_shift_moves_every_weight_sent():
    """The weight check syncs shifted weights first, to see which engine tensors a sync writes."""
    model = _model(tied=False)
    source = ActorWeights(model, ep_size=1)
    source.shift = 1.0
    sent = dict(source.iter_full())
    torch.testing.assert_close(sent["lm_head.weight"], model.lm_head.weight + 1)


@pytest.fixture
def one_rank_mesh():
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    yield init_device_mesh("cpu", (1,))
    dist.destroy_process_group()


def test_a_weight_travels_in_the_dtype_the_forward_reads_it_in(one_rank_mesh):
    """In the param_dtype of the innermost FSDP unit around it. FSDP casts its own weights to it (the
    embedding), a unit inside with a policy of its own keeps its own (the router), and a weight FSDP
    leaves alone meets the unit's activations (the head here, expert-parallel experts in a model)."""
    model = _model(tied=False)
    fully_shard(model.router, mesh=one_rank_mesh)
    bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16)
    fully_shard(model, mesh=one_rank_mesh, mp_policy=bf16, ignored_params={model.lm_head.weight})
    source = ActorWeights(model, ep_size=1)
    sent = dict(source.iter_full())
    assert [weight.dtype for weight in sent.values()] == [torch.bfloat16, torch.float64, torch.bfloat16]
    assert [m.dtype for m in source.metadata] == [torch.bfloat16, torch.float64, torch.bfloat16]
    for name in ("embed_tokens", "router", "lm_head"):
        master = gather_full_param(getattr(model, name).weight)
        assert torch.equal(sent[f"{name}.weight"], master.to(sent[f"{name}.weight"].dtype))
    # The masters are not on the bf16 grid: the cast is not a no-op here.
    assert not torch.equal(sent["embed_tokens.weight"].float(), gather_full_param(model.embed_tokens.weight))


def test_tied_lm_head_travels_as_embed_tokens():
    source = ActorWeights(_model(tied=True), ep_size=1)
    assert [m.name for m in source.metadata] == ["embed_tokens.weight", "router.weight"]


def test_lora_adapter_travels_merged_into_its_base_weight():
    model = nn.Module()
    model.q_proj = LinearLoRA(nn.Linear(4, 4, bias=False), dim=2, alpha=4)
    nn.init.normal_(model.q_proj.lora_B.weight)  # B starts at zero; make the delta visible
    sd = model.state_dict()
    sent = dict(ActorWeights(model, ep_size=1).iter_full())
    assert list(sent) == ["q_proj.weight"]
    delta = 2.0 * sd["q_proj.lora_B.weight"] @ sd["q_proj.lora_A.weight"]
    torch.testing.assert_close(sent["q_proj.weight"], sd["q_proj.weight"] + delta)


def test_state_dict_adapter_names_the_tensors_and_takes_no_options():
    class Adapter:
        def convert_single_tensor_to_hf(self, fqn, tensor):  # an option would be a TypeError, as in Inkling 2
            return [(f"model.{fqn}.a", tensor[:1]), (f"model.{fqn}.b", tensor[1:])]

    model = nn.Module()
    model.experts = nn.Linear(4, 2, bias=False)
    model.state_dict_adapter = Adapter()
    source = ActorWeights(model, ep_size=1)
    assert [(m.name, m.shape) for m in source.metadata] == [
        ("model.experts.weight.a", (1, 4)),
        ("model.experts.weight.b", (1, 4)),
    ]


def test_adapter_with_the_whole_dict_api_only_names_the_tensors_through_to_hf():
    class Adapter:  # KimiVL's adapter has to_hf / from_hf and nothing per tensor
        def to_hf(self, state_dict):
            return {f"language_model.{name}": tensor for name, tensor in state_dict.items()}

    model = nn.Module()
    model.proj = nn.Linear(4, 2, bias=False)
    model.state_dict_adapter = Adapter()
    assert [m.name for m in ActorWeights(model, ep_size=1).metadata] == ["language_model.proj.weight"]
