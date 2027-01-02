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

"""The microbatch windows of ``PolicyTrainer.policy_train``: which samples train, what each
window divides by, and which microbatch takes the optimizer step."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from molt.models import PolicyLoss
from molt.trainer.algorithm.experience import Experience
from molt.trainer.algorithm.replay_buffer import NaiveReplayBuffer
from molt.trainer.workers.policy_actor import PolicyTrainer


def _run(monkeypatch, n_samples, force_on_policy, accum, dynamic=False):
    """policy_train on one DP rank with 2 samples per fixed microbatch or up to 4 under the token budget.

    Returns the observed microbatches and the 1-based indices at which the optimizer stepped.
    Each row records the samples' token counts and the window's token, sequence and microbatch counts.
    """
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)  # one DP rank with CP=2
    seq_len = n_samples + 1
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(
            dynamic_batch_enable=dynamic,
            force_on_policy=force_on_policy,
            batch_size=2 * accum,
            max_tokens_per_gpu=2 * seq_len,
        ),
        fsdp=SimpleNamespace(cp_size=2, tp_size=1),  # model parallel: the loader keeps the buffer order
        actor=SimpleNamespace(entropy_coef=0.0),
        algo=SimpleNamespace(kl=SimpleNamespace(use_loss=False)),
    )

    def optimizer_step(optimizer, model, scheduler, *, name, accumulate):
        assert not accumulate  # policy_train has already accumulated the window
        optimizer.step()
        optimizer.zero_grad()

    trainer.strategy = SimpleNamespace(
        args=trainer.args,
        accumulated_gradient=1 if dynamic else accum,
        dp_size=1,
        is_rank_0=lambda: False,
        print=lambda *msg: None,
        global_token_count=lambda count: count,  # one DP rank
        all_reduce=lambda value, op: value,
        backward=lambda loss, *args, **kwargs: loss.backward(),
        optimizer_step=optimizer_step,
        get_grad_norm=lambda actor: 0.0,
        compute_perf_metrics=lambda *args: {},
    )
    log_prob = torch.nn.Parameter(torch.tensor(-1.0))
    trainer.actor = Mock(
        side_effect=lambda sequences, action_mask, **kwargs: {"action_log_probs": log_prob.expand_as(action_mask)}
    )
    trainer.actor_optim = torch.optim.SGD([log_prob], lr=0.01)
    trainer.actor_scheduler = SimpleNamespace(get_last_lr=lambda: [0.01])
    trainer.actor_loss_fn = PolicyLoss(loss_agg_mode="seq-mean-token-mean")
    trainer.aux_loss = trainer._defer_grad_sync = False
    trainer.max_epochs = 1
    trainer.dataloader_pin_memory = False
    trainer._mfu = None
    trainer.replay_buffer = NaiveReplayBuffer(2, dynamic_batch=dynamic)
    for tokens in range(1, n_samples + 1):
        rollout_id = str(min(tokens, 128))  # rows beyond 128 are extra turns of the last rollout
        trainer.replay_buffer.append(
            Experience(
                sequences=torch.ones(1, seq_len, dtype=torch.long),
                attention_mask=torch.ones(1, seq_len, dtype=torch.long),
                action_mask=torch.arange(seq_len - 1)[None] < tokens,
                advantages=torch.ones(1, seq_len - 1),
                action_log_probs=None if force_on_policy else torch.full((1, seq_len - 1), -1.0),
                total_length=torch.tensor([seq_len]),
                group_ids=[rollout_id],
                rollout_ids=[rollout_id],
            )
        )
    rows = []
    updates = []
    trainer.actor_optim.register_step_post_hook(lambda *_: updates.append(len(rows)))
    train_microbatch = trainer.training_step

    def training_step(exp, kl_ctl, num_tokens, num_microbatches, is_optimizer_step, num_seqs, prompt_counts):
        sample_tokens = exp.action_mask.sum(dim=-1).tolist()
        rows.append((sample_tokens, int(num_tokens), int(num_seqs), num_microbatches))
        return train_microbatch(exp, kl_ctl, num_tokens, num_microbatches, is_optimizer_step, num_seqs, prompt_counts)

    trainer.training_step = training_step
    trainer._record_status = lambda status, status_list, pbar: None
    trainer.policy_train(kl_ctl=0.0)
    return rows, updates


def test_force_on_policy_accumulates_every_sample_into_one_step(monkeypatch):
    """5 samples: the short last microbatch trains too, and it is the one optimizer step."""
    rows, updates = _run(monkeypatch, 5, force_on_policy=True, accum=1)
    assert rows == [([1, 2], 15, 5, 3), ([3, 4], 15, 5, 3), ([5], 15, 5, 3)]
    assert updates == [3]


def test_grad_accumulation_drops_an_incomplete_window(monkeypatch):
    """6 samples make 3 microbatches: the third cannot fill a window of 2 and does not train."""
    rows, updates = _run(monkeypatch, 6, force_on_policy=False, accum=2)
    assert rows == [([1, 2], 10, 4, 2), ([3, 4], 10, 4, 2)]
    assert updates == [2]


@pytest.mark.parametrize("dynamic", [False, True], ids=["fixed", "dynamic"])
@pytest.mark.parametrize("n_samples", [128, 129], ids=["single-turn", "flattened"])
@pytest.mark.parametrize("force_on_policy", [False, True], ids=["ordinary", "single-update"])
def test_optimizer_updates_follow_the_rollout_windows(monkeypatch, dynamic, n_samples, force_on_policy):
    rows, updates = _run(monkeypatch, n_samples, force_on_policy, accum=32, dynamic=dynamic)
    trained = sorted(tokens for batch, *_ in rows for tokens in batch)
    if force_on_policy:
        assert updates == [len(rows)]
        assert trained == list(range(1, n_samples + 1))
    else:
        assert updates == ([16, 32] if dynamic else [32, 64])
        assert trained == list(range(1, 129))
