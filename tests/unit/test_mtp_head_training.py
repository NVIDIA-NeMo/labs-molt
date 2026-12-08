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

"""--actor.train_mtp_head: the MTP head is trained on the rollouts without touching the policy.

The head's loss must reach the MTP block alone, the head must be clipped apart from the policy so that
its gradient does not shrink the policy's update, and the head travels to the engines apart from the
policy's weights.
"""

from types import SimpleNamespace

import torch
import torch.nn as nn

from molt.models.base import _detach_mtp_inputs
from molt.models.loss import mtp_nll
from molt.trainer.fsdp.refit import ActorWeights
from molt.trainer.fsdp.strategy import FsdpStrategy

VOCAB, HIDDEN = 11, 6


def test_mtp_nll_scores_the_tokens_the_engine_would_draft():
    """Depth k at position t predicts token t + 2 + k, and counts only where that token and every
    token since t + 1 were generated: a draft follows a sampled token and never crosses a prompt."""
    torch.manual_seed(0)
    # Two rollouts of 9 tokens. The action mask covers the last 7: a two-turn rollout (generated tokens
    # 2-4 and 6-8, token 5 a tool result) and a one-turn one with padding at the end.
    sequences = torch.randint(0, VOCAB, (2, 9))
    action_mask = torch.tensor([[1, 1, 1, 0, 1, 1, 1], [0, 0, 1, 1, 1, 0, 0]])
    generated = [[2, 3, 4, 6, 7, 8], [4, 5, 6]]
    hidden = [torch.randn(2, 9, HIDDEN, requires_grad=True) for _ in range(2)]
    head = torch.randn(VOCAB, HIDDEN)

    nll = mtp_nll(hidden, head, sequences, action_mask)

    expected = []
    for depth in range(2):
        log_probs = torch.log_softmax(hidden[depth] @ head.T, dim=-1)
        for row in range(2):
            for t in range(9):
                span = range(t + 1, t + 3 + depth)  # the token the draft starts from, up to its target
                if all(token in generated[row] for token in span):
                    expected.append(-log_probs[row, t, sequences[row, t + 2 + depth]])
    # Depth 0: positions 1, 2, 5, 6 of the first rollout and 3, 4 of the second; depth 1: 1, 5 and 3.
    assert len(expected) == 9
    torch.testing.assert_close(nll.sort().values, torch.stack(expected).sort().values, atol=1e-5, rtol=1e-5)


def test_mtp_nll_of_a_rollout_too_short_to_draft_is_empty():
    sequences, action_mask = torch.randint(0, VOCAB, (1, 4)), torch.tensor([[0, 0, 1]])
    nll = mtp_nll([torch.randn(1, 4, HIDDEN)], torch.randn(VOCAB, HIDDEN), sequences, action_mask)
    assert nll.shape == (0,) and nll.dtype == torch.float32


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
    sequences, action_mask = torch.randint(0, VOCAB, (2, 9)), torch.ones(2, 7, dtype=torch.long)

    _, mtp_hidden = model(sequences)
    mtp_nll(mtp_hidden, model.lm_head.weight.detach(), sequences, action_mask).sum().backward()

    trained = {name for name, param in model.named_parameters() if param.grad is not None}
    assert trained == {"mtp.eh_proj.weight", "mtp.eh_proj.bias"}
    assert model.mtp.eh_proj.weight.grad.abs().sum() > 0

    # The other way the model hands the head its embeddings: one tensor per depth, already rolled.
    model.zero_grad()
    embeds = model.embed_tokens(sequences.roll(-1, dims=-1))
    model.mtp(model.backbone(model.embed_tokens(sequences)), embed_inputs=(embeds,))[0].sum().backward()
    assert {name for name, param in model.named_parameters() if param.grad is not None} == trained


def test_the_mtp_head_is_clipped_apart_from_the_policy():
    """Under one norm a large MTP gradient would shrink the policy's update. With the head clipped on
    its own, the policy's update is what it is without the head."""
    updates = []
    for mtp_gradient in (None, 100.0):
        torch.manual_seed(0)
        model = _Policy()
        if mtp_gradient is None:
            del model.mtp
        optimizer = torch.optim.SGD(model.parameters(), lr=1.0)
        before = model.backbone.weight.detach().clone()
        for name, param in model.named_parameters():
            param.grad = torch.full_like(param, mtp_gradient if name.startswith("mtp.") else 0.5)
        strat = FsdpStrategy.__new__(FsdpStrategy)
        strat.max_norm, strat._max_norm_by_optimizer = 1.0, {}
        strat.device_mesh = strat.moe_mesh = strat._optimizer_offloader = None
        strat.dp_size = 1

        strat.optimizer_step(optimizer, model, None, name="actor", accumulate=False)

        updates.append(model.backbone.weight.detach() - before)
        policy_norm = strat.get_grad_norm(model)
    torch.testing.assert_close(updates[0], updates[1])
    assert strat.mtp_grad_norm > 100 and policy_norm < 10  # each part reports its own norm


def test_a_weight_sync_sends_the_mtp_head_apart_from_the_policy():
    model = _Policy()
    policy = ["embed_tokens.weight", "backbone.weight", "backbone.bias", "lm_head.weight"]
    head = ["mtp.eh_proj.weight", "mtp.eh_proj.bias"]
    assert [m.name for m in ActorWeights(model, mtp=False).metadata] == policy
    assert [m.name for m in ActorWeights(model, mtp=True).metadata] == head
    assert [m.name for m in ActorWeights(model).metadata] == policy + head
