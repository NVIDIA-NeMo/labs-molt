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

from types import SimpleNamespace

import torch

from molt.trainer.algorithm.experience import Experience
from molt.trainer.workers import critic_actor


class _Strategy:
    """Records what the critic's training_step hands to backward()."""

    def __init__(self):
        self.args = SimpleNamespace(
            critic=SimpleNamespace(value_clip=0.2, max_epochs=1),
            train=SimpleNamespace(dynamic_batch_enable=False, max_epochs=1, force_on_policy=True),
            fsdp=SimpleNamespace(cp_size=1, tp_size=1),
        )
        self.dp_size = 1
        self.accumulated_gradient = 1  # what backward() falls back to when the window is not passed
        self.backward_kwargs = []

    def backward(self, loss, model, optimizer, **kwargs):
        self.backward_kwargs.append(kwargs)

    def optimizer_step(self, *args, **kwargs):
        pass

    def sync_replicated_grads(self, params):
        pass

    def get_grad_norm(self, model):
        return 0.0

    def is_rank_0(self):
        return True

    # One DP rank: the reductions are the identity.
    def global_token_count(self, count):
        return count

    def all_reduce(self, data, op="mean"):
        return data

    def compute_perf_metrics(self, *args, **kwargs):
        return {}


class _Critic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.param = torch.nn.Parameter(torch.zeros(()))
        self.model = None  # the MFU probe reads this and gives up on CPU

    def forward(self, sequences, action_mask, attention_mask=None, cp_context_stack=None, **kwargs):
        return {"action_values": self.param + torch.zeros(action_mask.shape, dtype=torch.float32)}

    def value_head_parameters(self):
        return [self.param]


def _make_trainer(monkeypatch):
    monkeypatch.setattr(critic_actor, "torch_dist_barrier_and_cuda_sync", lambda: None)
    strategy, critic = _Strategy(), _Critic()
    optimizer = torch.optim.SGD(critic.parameters(), lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    return critic_actor.CriticTrainer(strategy, critic, optimizer, scheduler), strategy


def _experience(batch=1, steps=4):
    return Experience(
        sequences=torch.ones(batch, steps + 1, dtype=torch.long),
        attention_mask=torch.ones(batch, steps + 1, dtype=torch.long),
        action_mask=torch.ones(batch, steps, dtype=torch.bool),
        values=torch.zeros(batch, steps),
        returns=torch.ones(batch, steps),
    )


def test_critic_backward_gets_the_window_microbatch_count(monkeypatch):
    # The MoE aux-loss backward scale averages over the optimizer-step window, which under
    # force_on_policy or dynamic batching is not strategy.accumulated_gradient. The critic runs the
    # same window contract as the actor, so it passes the window size the caller actually used.
    trainer, strategy = _make_trainer(monkeypatch)

    trainer.training_step(
        _experience(), batch_num_tokens=torch.tensor(4.0), num_microbatches=3, is_optimizer_step=True
    )

    assert strategy.backward_kwargs[-1]["num_microbatches"] == 3
    assert strategy.accumulated_gradient != 3  # the fallback would have scaled the aux gradient wrong


def test_force_on_policy_value_train_accumulates_every_sample(monkeypatch):
    # 5 samples of 4 action tokens in microbatches of 2: the short last microbatch trains too,
    # shares the window's token count and is the one optimizer step.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: None)
    trainer, _ = _make_trainer(monkeypatch)
    trainer.dataloader_pin_memory = False
    trainer.replay_buffer.sample_batch_size = 2
    for _ in range(5):
        trainer.replay_buffer.append(_experience())
    rows = []

    def training_step(exp, num_tokens, num_microbatches, is_optimizer_step):
        rows.append((len(exp.sequences), int(num_tokens), num_microbatches, is_optimizer_step))
        return 0.0, 0.0, None

    trainer.training_step = training_step
    trainer.value_train()

    assert rows == [(2, 20, 3, False), (2, 20, 3, False), (1, 20, 3, True)]
