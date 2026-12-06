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

"""--train.colocate_vllm: what the trainer asks of the vLLM engines around a training step and its weight
sync, next to what it asks of engines on GPUs of their own."""

from types import SimpleNamespace

import pytest
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

from molt.trainer import rl_trainer
from molt.trainer.workers import policy_actor

TrainingActor = getattr(rl_trainer.TrainingActor, "__ray_actor_class__", rl_trainer.TrainingActor)


def _trainer(monkeypatch, colocate, prefix_caching=False):
    """A TrainingActor over fakes, and the list its lock, engine and actor-group calls are recorded in."""
    calls = []
    monkeypatch.setattr(rl_trainer.ray, "get", lambda ref: ref)
    monkeypatch.setattr(
        rl_trainer, "batch_vllm_engine_call", lambda engines, method, *args: calls.append((method, *args))
    )
    trainer = TrainingActor.__new__(TrainingActor)
    trainer.vllm_engines = [object()]
    trainer.vllm_lock = SimpleNamespace(
        acquire=SimpleNamespace(remote=lambda: calls.append(("lock",))),
        release=SimpleNamespace(remote=lambda: calls.append(("unlock",))),
    )
    trainer.actor_model_group = SimpleNamespace(
        async_run_method=lambda method_name, **kwargs: calls.append((method_name,)) or []
    )
    trainer.critic_model_group = None
    trainer._colocate_vllm, trainer._prefix_caching_enabled, trainer._vllm_pause_held = colocate, prefix_caching, False
    return trainer, calls


def test_engines_on_their_own_gpus_pause_for_the_sync_only(monkeypatch):
    trainer, calls = _trainer(monkeypatch, colocate=False, prefix_caching=True)
    trainer.broadcast_to_vllm()
    assert calls == [
        ("lock",),
        ("pause_generation",),
        ("broadcast_to_vllm",),
        ("reset_prefix_cache",),
        ("resume_generation",),
        ("unlock",),
    ]


def _base_step(monkeypatch, calls, sync):
    """Replace the step TrainingActor wraps: it trains, then syncs unless the actor is frozen."""

    def train_step(self, rollout_samples, global_step):
        calls.append(("train",))
        if sync:
            self.broadcast_to_vllm()
        return {}, global_step + 1

    monkeypatch.setattr(rl_trainer.BaseRLTrainer, "train_step", train_step)


def test_colocated_engines_sleep_for_the_step_and_wake_weights_before_the_kv_cache(monkeypatch):
    trainer, calls = _trainer(monkeypatch, colocate=True, prefix_caching=True)
    _base_step(monkeypatch, calls, sync=True)
    status, global_step = trainer.train_step([], 4)
    assert calls == [
        ("lock",),
        ("sleep",),
        ("train",),
        ("wake_up", ["weights"]),
        ("broadcast_to_vllm",),
        ("wake_up",),
        ("unlock",),
    ]
    assert global_step == 5 and {"timing/vllm_sleep", "timing/vllm_wake"} <= set(status)


def test_colocated_step_without_a_sync_still_wakes_the_engines(monkeypatch):
    """A frozen actor (critic warmup) skips the sync; the engines must come back all the same."""
    trainer, calls = _trainer(monkeypatch, colocate=True)
    _base_step(monkeypatch, calls, sync=False)
    trainer.train_step([], 0)
    assert calls == [("lock",), ("sleep",), ("train",), ("wake_up",), ("unlock",)]


def test_engines_on_their_own_gpus_stay_awake_through_the_step(monkeypatch):
    trainer, calls = _trainer(monkeypatch, colocate=False)
    _base_step(monkeypatch, calls, sync=True)
    status, _ = trainer.train_step([], 0)
    assert calls == [
        ("train",),
        ("lock",),
        ("pause_generation",),
        ("broadcast_to_vllm",),
        ("resume_generation",),
        ("unlock",),
    ]
    assert status == {}


def test_colocated_sync_outside_a_step_sleeps_the_engines_itself(monkeypatch):
    """The sync of a resumed checkpoint runs before the first step, with the engines awake."""
    trainer, calls = _trainer(monkeypatch, colocate=True)
    trainer.broadcast_to_vllm()
    assert calls == [
        ("lock",),
        ("sleep",),
        ("wake_up", ["weights"]),
        ("broadcast_to_vllm",),
        ("wake_up",),
        ("unlock",),
    ]


def test_colocated_engines_sleep_through_a_checkpoint_save(monkeypatch):
    """A save gathers weights on the GPUs the engines share, and it runs after the step woke them."""
    trainer, calls = _trainer(monkeypatch, colocate=True)
    trainer._save_checkpoint("global_step5", {}, None, None)
    assert calls == [("lock",), ("sleep",), ("save_checkpoint",), ("wake_up",), ("unlock",)]

    trainer, calls = _trainer(monkeypatch, colocate=False)
    trainer._save_checkpoint("global_step5", {}, None, None)
    assert calls == [("save_checkpoint",)]


@pytest.mark.parametrize("colocate", [False, True])
def test_a_failure_while_paused_releases_the_lock(monkeypatch, colocate):
    trainer, calls = _trainer(monkeypatch, colocate)
    with pytest.raises(RuntimeError, match="boom"), trainer._vllm_paused():
        raise RuntimeError("boom")
    assert calls[-1] == ("unlock",)
    with trainer._vllm_paused():  # and the next pause is a fresh one, not a nested one
        pass
    assert calls[-4:-3] == [("lock",)]


@pytest.mark.parametrize("colocate, init_info_cls", [(True, IPCTrainerInitInfo), (False, NCCLTrainerInitInfo)])
def test_colocated_engines_receive_the_weights_over_cuda_ipc(monkeypatch, colocate, init_info_cls):
    """An engine on the trainer's own GPUs is served by vLLM's IPC backend, one elsewhere by NCCL."""
    handed = {}
    monkeypatch.setattr(
        policy_actor.WeightTransferTrainerFactory, "trainer_init", lambda **kwargs: handed.update(kwargs)
    )
    monkeypatch.setattr(policy_actor.torch.distributed, "get_rank", lambda: 3)
    monkeypatch.setattr(policy_actor.ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    trainer = policy_actor.PolicyTrainer.__new__(policy_actor.PolicyTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(colocate_vllm=colocate),
        vllm=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1),
    )
    trainer.vllm_engines = [object()]
    trainer.actor, trainer.strategy = SimpleNamespace(model=None), SimpleNamespace(ep_size=1)
    trainer._init_vllm_weight_transfer()
    init_info = handed["init_info"]
    assert type(init_info) is init_info_cls
    assert (init_info.rank, init_info.packed, init_info.packed_buffer_size_bytes) == (3, True, 512 * 1024**2)
