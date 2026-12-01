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

import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.algorithm.replay_buffer import NaiveReplayBuffer
from molt.trainer.workers.policy_actor import PolicyTrainer


def _run(monkeypatch, n_samples, force_on_policy, accum):
    """policy_train on one rank that holds samples of 1..n action tokens, in microbatches of 2.

    Returns one row per trained microbatch: its samples' token counts, then the token count,
    sequence count and microbatch count of its window, then whether it takes the optimizer step.
    """
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(dynamic_batch_enable=False, force_on_policy=force_on_policy),
        fsdp=SimpleNamespace(cp_size=2, tp_size=1),  # model parallel: the loader keeps the buffer order
    )
    trainer.strategy = SimpleNamespace(
        accumulated_gradient=accum,
        is_rank_0=lambda: False,
        print=lambda *msg: None,
        global_token_count=lambda count: count,  # one DP rank
        compute_perf_metrics=lambda *args: {},
    )
    trainer.actor_loss_fn = SimpleNamespace(loss_agg_mode="seq-mean-token-mean")
    trainer.max_epochs = 1
    trainer.dataloader_pin_memory = False
    trainer._mfu = None
    trainer.replay_buffer = NaiveReplayBuffer(2)
    for tokens in range(1, n_samples + 1):
        trainer.replay_buffer.append(
            Experience(
                sequences=torch.ones(1, 8, dtype=torch.long),
                attention_mask=torch.ones(1, 8, dtype=torch.long),
                action_mask=torch.arange(7)[None] < tokens,
            )
        )
    rows = []

    def training_step(exp, kl_ctl, num_tokens, num_microbatches, is_optimizer_step, num_seqs, prompt_counts):
        sample_tokens = exp.action_mask.sum(dim=-1).tolist()
        rows.append((sample_tokens, int(num_tokens), int(num_seqs), num_microbatches, is_optimizer_step))

    trainer.training_step = training_step
    trainer._record_status = lambda status, status_list, pbar: None
    trainer.policy_train(kl_ctl=0.0)
    return rows


def test_force_on_policy_accumulates_every_sample_into_one_step(monkeypatch):
    """5 samples: the short last microbatch trains too, and it is the one optimizer step."""
    assert _run(monkeypatch, 5, force_on_policy=True, accum=1) == [
        ([1, 2], 15, 5, 3, False),
        ([3, 4], 15, 5, 3, False),
        ([5], 15, 5, 3, True),
    ]


def test_grad_accumulation_drops_an_incomplete_window(monkeypatch):
    """6 samples make 3 microbatches: the third cannot fill a window of 2 and does not train."""
    assert _run(monkeypatch, 6, force_on_policy=False, accum=2) == [
        ([1, 2], 10, 4, 2, False),
        ([3, 4], 10, 4, 2, True),
    ]
