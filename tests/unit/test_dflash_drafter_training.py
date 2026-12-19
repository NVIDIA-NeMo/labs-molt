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

"""--actor.dflash_lr: a DFlash 2 drafter is trained on the rollouts, with an update of its own, and
no gradient reaches the policy's tables it reads."""

from types import SimpleNamespace

import torch
import torch.nn as nn
from nemo_automodel.components.speculative.dflash.draft_qwen3_dflash2 import Qwen3DFlash2DraftModel

from molt.trainer.algorithm.experience import Experience
from molt.trainer.workers.policy_actor import PolicyTrainer

V, H, BLOCK, LENGTH = 40, 16, 8, 32


def _trainer():
    """A trainer on one rank that holds a small drafter, a policy's embeddings and its output head."""
    torch.manual_seed(0)
    config = Qwen3DFlash2DraftModel.config_class.from_dict(
        {
            "vocab_size": V,
            "hidden_size": H,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "block_size": BLOCK,
            "num_target_layers": 4,
            "dflash_config": {
                "mask_token_id": V - 1,
                "target_layer_ids": [1, 2],
                "conv_group_size": 4,
                "selector_rank": 4,
                "selector_top_k": 4,
            },
        }
    )
    config._attn_implementation = "sdpa"
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    trainer.draft = Qwen3DFlash2DraftModel(config)
    trainer.draft_optim = torch.optim.AdamW(trainer.draft.parameters(), lr=1e-2, weight_decay=0.0)
    embed, head = nn.Embedding(V, H), nn.Parameter(torch.randn(V, H))
    policy = SimpleNamespace(get_input_embeddings=lambda: embed)
    trainer.actor = SimpleNamespace(model=policy, output_head_weight=lambda: head.detach())
    steps = []

    def optimizer_step(optimizer, model, scheduler, name, accumulate):
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps.append(name)

    trainer.strategy = SimpleNamespace(sync_replicated_grads=lambda params: None, optimizer_step=optimizer_step)
    return trainer, embed, head, steps


def _experience(generated_from):
    """Two rollouts of LENGTH tokens; in the first, the tokens from ``generated_from`` on are generated."""
    sequences = torch.randint(0, V - 1, (2, LENGTH))
    action_mask = torch.zeros(2, LENGTH - 1, dtype=torch.bool)
    action_mask[0, generated_from - 1 :] = True
    return Experience(sequences=sequences, attention_mask=torch.ones_like(sequences), action_mask=action_mask)


def test_the_drafter_learns_from_the_rollouts_and_the_policy_tables_get_no_gradient():
    trainer, embed, head, steps = _trainer()
    experience = _experience(generated_from=4)
    before = [weight.detach().clone() for weight in trainer.draft.parameters()]
    trainer._draft_step(experience, torch.randn(2, LENGTH, 2 * H), num_microbatches=1, step_now=True)

    assert steps == ["draft"]
    moved = {name for (name, new), old in zip(trainer.draft.named_parameters(), before) if not torch.equal(old, new)}
    # The projection of the policy's hidden states, the stack and DFlash 2's candidate selector all learn.
    assert {"fc.weight", "layers.0.self_attn.q_proj.weight", "candidate_selector.successor_codebook"} <= moved
    assert embed.weight.grad is None and head.grad is None
    assert experience.info["dflash_loss"].isfinite()
    assert experience.info["dflash_accept_len"] >= 1  # counted with the token the target adds


def test_a_microbatch_without_a_block_still_joins_the_update():
    trainer, _, _, steps = _trainer()
    experience = _experience(generated_from=LENGTH)  # nothing generated early enough to start a block
    before = [weight.detach().clone() for weight in trainer.draft.parameters()]
    trainer._draft_step(experience, torch.randn(2, LENGTH, 2 * H), num_microbatches=1, step_now=True)

    # The rank still syncs and steps, on zero gradients, in step with the ranks that had blocks.
    assert steps == ["draft"]
    assert all(torch.equal(old, new) for old, new in zip(before, trainer.draft.parameters()))
    assert "dflash_loss" not in experience.info
