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

import sys

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from nemo_automodel.components.models.common.lm_head import LMHead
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


class _TableHeadLM(_TableLM):
    """The table model as an AutoModel family builds it: the final hidden state is the one-hot current token
    and the output head, an ``LMHead``, holds the table, so the head turns a hidden row into its table row.
    Its forward projects only the last ``logits_to_keep`` positions, which is what lets the actor run the
    head itself, on a chunk of rows at a time."""

    def __init__(self):
        super().__init__()
        self.lm_head = LMHead(V, V, dtype=torch.bfloat16)
        self.lm_head.weight.data.copy_(TABLE.T)

    def get_output_embeddings(self):
        return self.lm_head

    flat_hidden = False  # a packed model may return the hidden state without the batch axis

    def forward(self, input_ids, logits_to_keep=0, output_hidden_states=False, **kwargs):
        hidden = F.one_hot(input_ids, V).to(torch.bfloat16)
        logits = self.lm_head(hidden[..., -logits_to_keep:, :] if logits_to_keep else hidden)
        if self.flat_hidden:
            hidden = hidden.flatten(0, 1)
        return {"logits": logits, "hidden_states": hidden if output_hidden_states else None}


@pytest.mark.parametrize("model_class", [_TableLM, _TableHeadLM])  # the model's logits, the head in chunks
@pytest.mark.parametrize("packing", [False, True])
@pytest.mark.parametrize("top_k", [False, True])
def test_forward_scores_token_t_plus_1_under_the_logits_of_token_t(model_class, packing, top_k):
    actor = Actor(model_class(), packing_samples=packing, temperature=TEMPERATURE)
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
    # Only the model with an LMHead and logits_to_keep had its head run in chunks: it projected one position.
    assert (out["logits"].shape[-2] == 1) == (model_class is _TableHeadLM)


@pytest.mark.parametrize("flat_hidden, flat_labels", [(True, False), (False, True)])
def test_head_in_chunks_takes_the_layouts_models_return(monkeypatch, flat_hidden, flat_labels):
    actor = Actor(_TableHeadLM(), packing_samples=flat_hidden)
    actor.model.flat_hidden = flat_hidden  # a packed model can return the hidden state without the batch axis
    if flat_labels:  # and a context-parallel forward can hand the labels back without it
        backbone = actor._forward_backbone

        def backbone_with_flat_labels(*args, **kwargs):
            output, labels, *rest = backbone(*args, **kwargs)
            return output, labels.flatten(), *rest

        monkeypatch.setattr(actor, "_forward_backbone", backbone_with_flat_labels)
        monkeypatch.setattr(actor, "_restore_full_sequence", lambda t, **_: t.reshape(SEQUENCES.shape))
    out = actor(SEQUENCES, ACTION_MASK, attention_mask=ATTENTION_MASK)

    real = ATTENTION_MASK[:, :-1] if flat_hidden else torch.ones_like(ATTENTION_MASK[:, :-1])
    log_probs = TABLE[SEQUENCES[:, :-1], SEQUENCES[:, 1:]] * real
    assert out["logits"].shape[-2] == 1
    assert torch.equal(out["log_probs"], log_probs)
    assert torch.equal(out["action_log_probs"], log_probs[:, -3:] * ACTION_MASK)


def test_head_in_chunks_matches_the_logits_path_in_value_and_gradient(monkeypatch):
    torch.manual_seed(0)
    sequences = torch.randint(V, (3, 400))  # 1200 rows: five chunks of 256
    token_weights = torch.randn(3, 399)
    log_probs, head_grads = [], []
    for in_chunks in (False, True):
        monkeypatch.setattr(Actor, "_head_in_chunks", in_chunks)
        actor = Actor(_TableHeadLM(), temperature=TEMPERATURE)
        out = actor(sequences, attention_mask=torch.ones_like(sequences))
        assert out["logits"].shape[-2] == (1 if in_chunks else 400)
        (out["log_probs"] * token_weights).sum().backward()
        log_probs.append(out["log_probs"].detach())
        head_grads.append(actor.model.lm_head.weight.grad.float())
        with torch.no_grad():  # the reference model's forward
            assert torch.equal(actor(sequences, attention_mask=torch.ones_like(sequences))["log_probs"], log_probs[-1])

    assert torch.equal(log_probs[0], log_probs[1])
    # Not to the bit: the logits path rounds the head's weight gradient to bf16 once, the chunks' gradients are
    # rounded one by one and summed in fp32.
    assert (head_grads[0] - head_grads[1]).norm() < 0.02 * head_grads[0].norm()


def test_the_logits_path_stays_where_the_head_cannot_run_in_chunks(monkeypatch):
    actor = Actor(_TableHeadLM())
    assert actor._head_in_chunks
    # The entropy reads every row of the logits. (Its fp32 logits would take the Triton kernel, which needs a GPU.)
    monkeypatch.setitem(sys.modules, "flash_attn.ops.triton.cross_entropy", None)
    out = actor(SEQUENCES, ACTION_MASK, attention_mask=ATTENTION_MASK, return_entropy=True)
    assert out["logits"].shape[-2] == SEQUENCES.shape[1] and out["entropy"].shape == (2, 5)
    assert torch.equal(out["log_probs"], TABLE[SEQUENCES[:, :-1], SEQUENCES[:, 1:]])

    class LoRAHead(LMHead):  # AutoModel's LoRA patch gives the head a forward of its own
        def forward(self, input):
            return super().forward(input)

    for unsupported in ("lora", "bias", "plain linear", "no logits_to_keep"):
        model = _TableHeadLM()
        if unsupported == "lora":
            model.lm_head.__class__ = LoRAHead
        elif unsupported == "bias":
            model.lm_head.bias = nn.Parameter(torch.zeros(V, dtype=torch.bfloat16))
        elif unsupported == "plain linear":
            model.lm_head = nn.Linear(V, V, bias=False, dtype=torch.bfloat16)
            model.lm_head.weight.data.copy_(TABLE.T)
        else:
            model.forward = lambda input_ids, **kwargs: model.lm_head(F.one_hot(input_ids, V).to(torch.bfloat16))
        actor = Actor(model)
        assert not actor._head_in_chunks, unsupported
        out = actor(SEQUENCES, ACTION_MASK, attention_mask=ATTENTION_MASK)
        assert torch.equal(out["log_probs"], TABLE[SEQUENCES[:, :-1], SEQUENCES[:, 1:]]), unsupported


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

    assert torch.allclose(out["mtp_loss"], _expected_mtp_loss(), atol=1e-4)
    assert out["mtp_tokens"] == 4  # the generated tokens: one in the first sequence, three in the second

    # The head's own weights learn from it; the output head it shares with the policy does not.
    out["mtp_loss"].backward()
    assert actor.model.mtp_scale.grad is not None and actor.model.lm_head.weight.grad is None


def _expected_mtp_loss():
    """Depth d at row t is scored on token t + 2 + d, where the policy generated that token (ACTION_MASK marks
    the generated ones among tokens 3-5): a plain cross-entropy, no temperature, summed and averaged over depths."""
    generated = torch.cat([torch.zeros(2, 3, dtype=torch.bool), ACTION_MASK.bool()], dim=1)
    total = 0.0
    for ahead in (2, 3):
        log_probs = TABLE[SEQUENCES[:, :-ahead], SEQUENCES[:, ahead:]]
        total = total - (log_probs * generated[:, ahead:]).sum()
    return total / 2


def test_the_mtp_head_is_scored_under_the_merged_output_head_of_lora():
    actor = Actor(_TableMtpLM(), temperature=TEMPERATURE)
    head = actor.model.lm_head
    head.weight.data.zero_()  # the base weight alone would score every token alike
    head.lora_A, head.lora_B, head.scale = nn.Linear(V, V, bias=False), nn.Linear(V, V, bias=False), 0.5
    head.lora_A.weight.data.copy_(torch.eye(V))
    head.lora_B.weight.data.copy_(2 * torch.eye(V))
    out = actor(SEQUENCES, ACTION_MASK, attention_mask=ATTENTION_MASK)

    assert torch.allclose(out["mtp_loss"], _expected_mtp_loss(), atol=1e-4)
