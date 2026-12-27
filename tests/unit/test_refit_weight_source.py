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
import torch.nn as nn
from nemo_automodel.components._peft.lora import LinearLoRA
from nemo_automodel.components.models.qwen3_8_flash_next.engram import Qwen3_8_FlashNextEngramTableConfig

from molt.trainer.fsdp.refit import ActorWeights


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


@pytest.mark.parametrize("fp32_list", ["_keep_in_fp32_modules", "_keep_in_fp32_modules_strict"])
def test_an_fp32_master_travels_in_the_engines_dtype_unless_the_model_keeps_it_in_fp32(fp32_list):
    """The engines round an fp32 master to their dtype on load, so the trainer rounds it first: the
    same bytes arrive and half as many travel. A weight the model keeps in fp32 is one an engine may
    read in fp32, so it stays fp32; so does whatever is not an fp32 master."""
    model = _model(tied=False)
    setattr(model, fp32_list, ["lm_head"])
    source = ActorWeights(model, ep_size=1, engine_dtype=torch.bfloat16)
    source.shift = 1.001
    sent = dict(source.iter_full())
    assert [weight.dtype for weight in sent.values()] == [torch.bfloat16, torch.float64, torch.float32]
    assert [m.dtype for m in source.metadata] == [torch.bfloat16, torch.float64, torch.float32]
    # Shifted, then rounded: what an engine makes of the shifted master.
    assert torch.equal(sent["embed_tokens.weight"], (model.embed_tokens.weight + 1.001).to(torch.bfloat16))
    assert torch.equal(sent["lm_head.weight"], model.lm_head.weight + 1.001)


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
    # The merge comes before any rounding: a base weight held in fp32 travels merged, in fp32.
    rounded = dict(ActorWeights(model, ep_size=1, engine_dtype=torch.bfloat16).iter_full())
    assert torch.equal(rounded["q_proj.weight"], sent["q_proj.weight"])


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
