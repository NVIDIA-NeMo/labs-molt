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

"""Actor.forward returns a single named output dict.

Guards the concern that writing ``output["log_probs"]`` (and ``action_log_probs`` /
``entropy``) could clobber a tensor the underlying model already returned. It
cannot: HF causal-LM outputs and NeMo custom forwards never carry those keys, so
the writes are purely additive, and ``logits`` is the only field Actor.forward
intentionally replaces (with its gathered / chunk-sliced version).

The forward itself runs on a toy model whose next-token log-probs are known exactly,
so a one-token shift between the logits, the labels and the action span fails here.
"""

import pytest
import torch
import torch.nn as nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from molt.models import Actor
from molt.models.base import _AttrDict, _normalize_output


def test_hf_causal_lm_output_has_no_logprob_fields():
    # If any of these pre-existed on the model output, Actor.forward's
    # output[...] = ... assignments would overwrite a model-produced tensor.
    fields = set(CausalLMOutputWithPast.__dataclass_fields__)
    assert {"log_probs", "action_log_probs", "entropy"} & fields == set()


def test_adding_log_probs_to_hf_output_is_additive():
    logits = torch.randn(1, 5, 7)
    pkv = ("past",)
    hf_out = CausalLMOutputWithPast(logits=logits, past_key_values=pkv)

    out = _normalize_output(hf_out)
    assert isinstance(out, _AttrDict)
    assert "log_probs" not in out  # nothing to overwrite

    out["log_probs"] = logits[:, :-1, 0]
    out["action_log_probs"] = logits[:, -2:, 0]

    # Model-produced fields survive untouched; the new keys are additions.
    assert out["logits"] is logits
    assert out["past_key_values"] is pkv
    torch.testing.assert_close(out["log_probs"], logits[:, :-1, 0])
    assert out.log_probs is out["log_probs"]  # attribute access == key access

    # The original HF output object is not mutated (normalize copies into _AttrDict).
    assert not hasattr(hf_out, "log_probs")


def test_nemo_custom_raw_tensor_output_wraps_then_adds():
    # NeMo custom MoE/LLM return a raw logits Tensor (no dict, no log_probs).
    logits = torch.randn(1, 4, 9)
    out = _normalize_output(logits)
    assert isinstance(out, _AttrDict)
    assert out["logits"] is logits
    assert "log_probs" not in out

    out["log_probs"] = logits[:, :-1, 0]
    assert out["logits"] is logits  # logits unchanged by the new key


V, TEMPERATURE = 8, 0.5
# Row i holds 0 at one id and a distinct integer <= -20 at the others: in fp32 the logsumexp of a
# row is exactly 0 (also after the division by the temperature), so log p(next=j | current=i) is
# TABLE[i, j] / TEMPERATURE to the bit, and no two (current, next) pairs share a value.
TABLE = torch.tensor([[0.0 if j == (i + 1) % V else -(20.0 + V * i + j) for j in range(V)] for i in range(V)])

# The first row is the right-padded one, so its pad sits in the middle of the packed token order.
SEQUENCES = torch.tensor([[2, 6, 1, 4, 0, 0], [1, 3, 5, 2, 7, 4]])
ATTENTION_MASK = torch.tensor([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]])
ACTION_MASK = torch.tensor([[1, 0, 0], [1, 1, 1]])  # the last 3 of the 5 steps
TOP_IDS = torch.tensor([[[1, 6], [0, 5], [7, 2], [3, 3], [4, 0]], [[5, 1], [2, 2], [0, 7], [6, 4], [1, 3]]])


class _TableLM(nn.Module):
    """bf16 logits that depend on the current token only: ``TABLE[input_ids]``."""

    # Takes the packed stream with AutoModel's THD kwargs (qkv_format, cu_seqlens), which this
    # per-token model can ignore: the packed forward runs on CPU without an attention backend.
    _molt_automodel_custom = True

    def forward(self, input_ids, **kwargs):
        return TABLE[input_ids].to(torch.bfloat16)


@pytest.mark.parametrize("packing", [False, True])
@pytest.mark.parametrize("top_k", [False, True])
def test_forward_scores_token_t_plus_1_under_the_logits_of_token_t(packing, top_k):
    actor = Actor(_TableLM(), packing_samples=packing, temperature=TEMPERATURE)
    out = actor(SEQUENCES, ACTION_MASK, attention_mask=ATTENTION_MASK, top_ids=TOP_IDS if top_k else None)

    # A packed forward drops the pad positions and restores them as zeros.
    real = ATTENTION_MASK[:, :-1] if packing else torch.ones_like(ATTENTION_MASK[:, :-1])
    log_probs = TABLE[SEQUENCES[:, :-1], SEQUENCES[:, 1:]] / TEMPERATURE * real
    assert out["log_probs"].dtype == torch.float32
    assert torch.equal(out["log_probs"], log_probs)
    assert torch.equal(out["action_log_probs"], log_probs[:, -3:] * ACTION_MASK)
    if top_k:
        top_log_probs = TABLE[SEQUENCES[:, :-1, None], TOP_IDS] / TEMPERATURE * real[..., None]
        assert torch.equal(out["action_top_log_probs"], top_log_probs[:, -3:])


class _TableMtpLM(_TableLM):
    """The table model with an MTP head (--actor.mtp_loss_coef): at every depth the head's hidden state
    is the table row of the current token, and the output head, an identity, makes it the logits."""

    def __init__(self):
        super().__init__()
        self.lm_head = nn.Linear(V, V, bias=False)
        self.lm_head.weight.data.copy_(torch.eye(V))
        self.mtp_scale = nn.Parameter(torch.ones(()))

    def get_output_embeddings(self):
        return self.lm_head

    flat_hidden = False  # a packed model may return the head's hidden states without the batch axis

    def forward(self, input_ids, **kwargs):
        hidden = (self.mtp_scale * TABLE[input_ids]).to(torch.bfloat16)
        if self.flat_hidden:
            hidden = hidden.flatten(0, 1)
        return {"logits": TABLE[input_ids].to(torch.bfloat16), "mtp_per_depth_h": [hidden, hidden]}


@pytest.mark.parametrize("packing, flat_hidden", [(False, False), (True, False), (True, True)])
def test_forward_scores_token_t_plus_2_plus_d_under_depth_d_of_the_mtp_head(packing, flat_hidden):
    actor = Actor(_TableMtpLM(), packing_samples=packing, temperature=TEMPERATURE)
    actor.model.flat_hidden = flat_hidden
    out = actor(SEQUENCES, ACTION_MASK, attention_mask=ATTENTION_MASK)

    assert out["mtp_log_probs"].shape == (2, 6, 2)
    for depth in range(2):
        ahead = depth + 2  # the rows left of the last `ahead` are real tokens in both sequences
        log_probs = TABLE[SEQUENCES[:, :-ahead], SEQUENCES[:, ahead:]]  # a plain cross-entropy: no temperature
        assert torch.equal(out["mtp_log_probs"][:, :-ahead, depth], log_probs)
    # A row counts where the token it predicts was generated. ACTION_MASK marks the generated ones among
    # tokens 3-5: token 3 in the first sequence, all three in the second.
    assert out["mtp_mask"][..., 0].nonzero().tolist() == [[0, 1], [1, 1], [1, 2], [1, 3]]
    assert out["mtp_mask"][..., 1].nonzero().tolist() == [[0, 0], [1, 0], [1, 1], [1, 2]]

    # The head's own weights learn from it; the output head it shares with the policy does not.
    out["mtp_log_probs"].sum().backward()
    assert actor.model.mtp_scale.grad is not None and actor.model.lm_head.weight.grad is None


def test_the_mtp_head_is_scored_under_the_merged_output_head_of_lora():
    actor = Actor(_TableMtpLM(), temperature=TEMPERATURE)
    head = actor.model.lm_head
    head.weight.data.zero_()  # the base weight alone would score every token alike
    head.lora_A, head.lora_B, head.scale = nn.Linear(V, V, bias=False), nn.Linear(V, V, bias=False), 0.5
    head.lora_A.weight.data.copy_(torch.eye(V))
    head.lora_B.weight.data.copy_(2 * torch.eye(V))
    out = actor(SEQUENCES, ACTION_MASK, attention_mask=ATTENTION_MASK)

    assert torch.equal(out["mtp_log_probs"][:, :-2, 0], TABLE[SEQUENCES[:, :-2], SEQUENCES[:, 2:]])
