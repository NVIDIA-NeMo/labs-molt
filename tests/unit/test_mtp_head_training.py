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

"""--actor.mtp_loss_coef: the MTP head is trained on the rollouts without touching the policy.

The head's loss must reach the MTP block alone, and the head travels to the engines apart from the
policy's weights. tests/unit/test_actor_forward_output.py checks which tokens the head is scored on.
"""

from types import SimpleNamespace

import torch
import torch.nn as nn

from molt.models.base import _detach_mtp_inputs, _mtp_kwargs
from molt.trainer.fsdp.refit import ActorWeights

VOCAB, HIDDEN = 11, 6


class _Policy(nn.Module):
    """A policy with an MTP head, wired as AutoModel wires it: the head reads the policy's last hidden
    states and the embeddings of the next tokens, and shares the output head."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(tie_word_embeddings=False)
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN)
        self.backbone = nn.Linear(HIDDEN, HIDDEN)
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)
        self.mtp = _Mtp()

    def forward(self, input_ids):
        hidden = self.backbone(self.embed_tokens(input_ids))
        return self.lm_head(hidden), self.mtp(hidden, input_ids=input_ids, embed_fn=self.embed_tokens)


class _Mtp(nn.Module):
    def __init__(self):
        super().__init__()
        self.eh_proj = nn.Linear(2 * HIDDEN, HIDDEN)

    def forward(self, hidden_states, *, input_ids=None, embed_fn=None, embed_inputs=None):
        embeds = embed_inputs[0] if embed_inputs is not None else embed_fn(input_ids.roll(-1, dims=-1))
        return [self.eh_proj(torch.cat([embeds, hidden_states], dim=-1))]


def test_the_mtp_loss_reaches_the_mtp_block_alone():
    torch.manual_seed(0)
    model = _Policy()
    model.mtp.register_forward_pre_hook(_detach_mtp_inputs, with_kwargs=True)
    sequences = torch.randint(0, VOCAB, (2, 9))

    _, mtp_hidden = model(sequences)
    (mtp_hidden[0] @ model.lm_head.weight.detach().T).logsumexp(-1).sum().backward()

    trained = {name for name, param in model.named_parameters() if param.grad is not None}
    assert trained == {"mtp.eh_proj.weight", "mtp.eh_proj.bias"}
    assert model.mtp.eh_proj.weight.grad.abs().sum() > 0

    # The other ways a model hands the head its inputs: the embeddings as one tensor per depth, already
    # rolled, and everything by keyword, the hidden states too.
    embeds = model.embed_tokens(sequences.roll(-1, dims=-1))
    hidden = model.backbone(model.embed_tokens(sequences))
    for call in (
        lambda: model.mtp(hidden, embed_inputs=(embeds,)),
        lambda: model.mtp(hidden_states=hidden, embed_inputs=[embeds]),
        lambda: model.mtp(hidden_states=hidden, input_ids=sequences, embed_fn=model.embed_tokens),
    ):
        model.zero_grad()
        call()[0].sum().backward(retain_graph=True)
        assert {name for name, param in model.named_parameters() if param.grad is not None} == trained


def test_a_weight_sync_sends_the_mtp_head_apart_from_the_policy():
    model = _Policy()
    policy = ["embed_tokens.weight", "backbone.weight", "backbone.bias", "lm_head.weight"]
    head = ["mtp.eh_proj.weight", "mtp.eh_proj.bias"]
    assert [m.name for m in ActorWeights(model).metadata] == policy
    assert [m.name for m in ActorWeights(model, mtp=True).metadata] == head

    # A model that holds the head under an inner module: the split follows the module, not the name.
    class Wrapped(nn.Module):
        mtp = property(lambda self: self.language_model.mtp)

        def __init__(self):
            super().__init__()
            self.language_model, self.config = model, model.config

    assert [m.name for m in ActorWeights(Wrapped()).metadata] == [f"language_model.{name}" for name in policy]
    assert [m.name for m in ActorWeights(Wrapped(), mtp=True).metadata] == [f"language_model.{name}" for name in head]


def test_the_trainer_builds_the_head_only_to_train_it(monkeypatch):
    # Qwen4's config: the head's depth sits in text_config, and AutoModel builds the head only when asked.
    config = SimpleNamespace(text_config=SimpleNamespace(mtp_num_hidden_layers=1))
    monkeypatch.setattr("transformers.AutoConfig.from_pretrained", lambda *args, **kwargs: config)
    assert _mtp_kwargs("checkpoint", build_head=True) == {"num_nextn_predict_layers": 1}
    assert _mtp_kwargs("checkpoint", build_head=False) == {"text_config": {"mtp_num_hidden_layers": 0}}
    config.text_config.mtp_num_hidden_layers = 0  # a checkpoint without a head: nothing to ask for
    assert _mtp_kwargs("checkpoint", build_head=True) == {}
