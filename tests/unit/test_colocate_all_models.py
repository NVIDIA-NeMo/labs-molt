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

"""--train.colocate_all_models: the vLLM engines and the FSDP models take turns on the same GPUs. What the
trainer asks of both around a training step, a weight sync and a checkpoint save, next to what it asks
of engines on GPUs of their own, and what the sampler does with the lock they meet at. And the weight
lag a step logs: how many of those syncs its samples trail it by."""

from collections import deque
from types import SimpleNamespace

import pytest
import torch
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo

from molt.trainer import rl_trainer
from molt.trainer.algorithm.experience import Experience
from molt.trainer.fsdp import strategy as fsdp_strategy
from molt.trainer.workers import policy_actor
from molt.trainer.workers.actor_group import BaseModelActor

TrainingActor = getattr(rl_trainer.TrainingActor, "__ray_actor_class__", rl_trainer.TrainingActor)
GenerateSamplesActor = getattr(rl_trainer.GenerateSamplesActor, "__ray_actor_class__", rl_trainer.GenerateSamplesActor)

# The two handovers, as the fakes below record them.
TO_FSDP = [("engines sleep", "weights dropped"), ("fsdp to", "cuda")]
TO_FSDP_KEEPING_WEIGHTS = [("engines sleep", "weights kept"), ("fsdp to", "cuda")]
TO_VLLM = [("fsdp to", "cpu"), ("engines wake up",)]
# A weight sync, then its number: what the engines label the tokens they sample from here on with.
SYNC = [("broadcast_to_vllm",), ("update_weight_version", "1")]


def _trainer(monkeypatch, colocated, prefix_caching=False, freezing_actor_steps=0, freeze_ngram_embedding=False):
    """A TrainingActor over fakes, and the list its lock, engine and FSDP-group calls are recorded in."""
    calls = []
    monkeypatch.setattr("ray.get", lambda refs: refs)
    monkeypatch.setattr(
        rl_trainer, "batch_vllm_engine_call", lambda engines, method, *args: calls.append((method, *args))
    )
    engine = SimpleNamespace(
        sleep=SimpleNamespace(
            remote=lambda drop: calls.append(("engines sleep", "weights dropped" if drop else "weights kept"))
        ),
        wake_up=SimpleNamespace(remote=lambda: calls.append(("engines wake up",))),
    )

    def run_on_fsdp_group(method_name, *args, **kwargs):
        calls.append(("fsdp to", *args) if method_name == "to_device" else (method_name,))
        return []

    trainer = TrainingActor.__new__(TrainingActor)
    trainer.args = SimpleNamespace(actor=SimpleNamespace(freeze_ngram_embedding=freeze_ngram_embedding))
    trainer.vllm_engines = [engine]
    trainer.vllm_lock = SimpleNamespace(
        acquire=SimpleNamespace(remote=lambda: calls.append(("lock",))),
        release=SimpleNamespace(remote=lambda: calls.append(("unlock",))),
    )
    trainer.actor_model_group = SimpleNamespace(async_run_method=run_on_fsdp_group)
    trainer.critic_model_group = None
    trainer._fsdp_groups = [trainer.actor_model_group]
    trainer.freezing_actor_steps = freezing_actor_steps
    trainer._colocated, trainer._prefix_caching_enabled, trainer._rollout_pause_held = colocated, prefix_caching, False
    trainer._weight_version = 0
    return trainer, calls


def _base_step(monkeypatch, calls):
    """Replace the step TrainingActor wraps: it trains, then syncs unless the actor is frozen."""

    def train_step(self, rollout_samples, global_step):
        calls.append(("train",))
        if global_step >= self.freezing_actor_steps:
            self.broadcast_to_vllm()
        return {}, global_step + 1

    monkeypatch.setattr(rl_trainer.BaseRLTrainer, "train_step", train_step)


def test_engines_on_their_own_gpus_pause_for_the_sync_only(monkeypatch):
    trainer, calls = _trainer(monkeypatch, colocated=False, prefix_caching=True)
    _base_step(monkeypatch, calls)
    status, _ = trainer.train_step([], 0)
    assert calls == [
        ("train",),
        ("lock",),
        ("pause_generation",),
        *SYNC,
        ("reset_prefix_cache",),
        ("resume_generation",),
        ("unlock",),
    ]
    assert status == {}


def test_colocated_step_is_one_turn_of_the_fsdp_models_ending_with_the_sync(monkeypatch):
    """The engines drop their weights for the step: its sync rewrites them, with the KV cache still away."""
    trainer, calls = _trainer(monkeypatch, colocated=True, prefix_caching=True)
    _base_step(monkeypatch, calls)
    status, global_step = trainer.train_step([], 4)
    assert calls == [
        ("lock",),
        *TO_FSDP,
        ("train",),
        ("wake_up", ["weights"]),
        *SYNC,
        *TO_VLLM,
        ("unlock",),
    ]
    assert global_step == 5
    assert {"timing/gpus_to_fsdp", "timing/gpus_to_vllm", "timing/step_lock_wait"} <= set(status)


def test_colocated_engines_keep_their_weights_through_a_step_without_a_sync(monkeypatch):
    """A frozen actor (critic warmup) skips the sync, so nothing would rewrite dropped weights."""
    trainer, calls = _trainer(monkeypatch, colocated=True, freezing_actor_steps=3)
    _base_step(monkeypatch, calls)
    trainer.train_step([], 2)
    assert calls == [("lock",), *TO_FSDP_KEEPING_WEIGHTS, ("train",), *TO_VLLM, ("unlock",)]


def test_colocated_engines_keep_their_weights_when_the_ngram_table_is_not_synced(monkeypatch):
    """An engine that dropped its weights would not get the table back."""
    trainer, calls = _trainer(monkeypatch, colocated=True, freeze_ngram_embedding=True)
    _base_step(monkeypatch, calls)
    trainer.train_step([], 4)
    assert calls[:3] == [("lock",), *TO_FSDP_KEEPING_WEIGHTS]


def test_colocated_sync_outside_a_step_is_a_turn_of_its_own(monkeypatch):
    """The sync of a resumed checkpoint runs before the first step, with the engines awake."""
    trainer, calls = _trainer(monkeypatch, colocated=True)
    trainer.broadcast_to_vllm()
    assert calls == [("lock",), *TO_FSDP, ("wake_up", ["weights"]), *SYNC, *TO_VLLM, ("unlock",)]


def test_colocated_checkpoint_save_is_a_turn_of_the_fsdp_models(monkeypatch):
    """A save gathers weights on the GPUs, and it runs after the step handed them back to the engines."""
    trainer, calls = _trainer(monkeypatch, colocated=True)
    trainer._save_checkpoint("global_step5", {}, None, None)
    assert calls == [("lock",), *TO_FSDP_KEEPING_WEIGHTS, ("save_checkpoint",), *TO_VLLM, ("unlock",)]

    trainer, calls = _trainer(monkeypatch, colocated=False)
    trainer._save_checkpoint("global_step5", {}, None, None)
    assert calls == [("save_checkpoint",)]


def _fit(trainer, batches, force_sync=False):
    """Run the trainer's queue loop against a sampler that makes its next batch the moment it gets a
    slot. Returns the status logged for each step."""
    batches, queue, logged = iter(batches), deque(), []

    def on_slot(global_step=0, block=True):
        batch = next(batches, None)
        queue.append("done" if batch is None else (batch, {}, {}, 0.0, 0.0))

    trainer.args.train = SimpleNamespace(force_sync_mode=force_sync)
    trainer.wandb_logger = trainer.tensorboard_logger = None
    trainer.rollout_slots = SimpleNamespace(put=on_slot)
    trainer.rollout_queue = SimpleNamespace(get=lambda block: queue.popleft())
    trainer.save_logs_and_checkpoints = lambda global_step, status, client_states: logged.append(status)
    on_slot()  # the slot a run starts with
    trainer.fit()
    return logged


@pytest.mark.parametrize("colocated", [False, True])
@pytest.mark.parametrize("force_sync, lags", [(True, [0, 0, 0]), (False, [0, 1, 1])])
def test_a_batch_trails_by_the_syncs_since_it_was_generated(monkeypatch, colocated, force_sync, lags):
    """Synchronous: a batch is generated after the sync before it. Otherwise: during the step before it."""
    trainer, calls = _trainer(monkeypatch, colocated)
    _base_step(monkeypatch, calls)

    def sampler():  # labels a batch with the syncs so far, as the engines do
        for _ in lags:
            yield [Experience(weight_versions=[(trainer._weight_version, trainer._weight_version)])]

    logged = _fit(trainer, sampler(), force_sync)
    assert [status["rollout/weight_lag_max"] for status in logged] == lags
    assert [status["rollout/mixed_weights_frac"] for status in logged] == [0, 0, 0]


def test_a_sample_trails_by_the_syncs_since_its_oldest_token(monkeypatch):
    """And it has mixed weights when its newest token has a later version."""
    trainer, calls = _trainer(monkeypatch, colocated=False, freezing_actor_steps=1)  # the step syncs nothing
    _base_step(monkeypatch, calls)
    trainer._weight_version = 3
    batch = [
        Experience(weight_versions=[(0, 0)]),  # before every sync
        Experience(weight_versions=[(1, 2)]),  # in flight during the second sync
        Experience(weight_versions=[(3, 3)]),  # by the current weights
        Experience(),  # versions not known (a warm resume, an old dump): before every sync
    ]
    (status,) = _fit(trainer, [batch])
    assert status["rollout/weight_lag_mean"] == (3 + 2 + 0 + 3) / 4
    assert status["rollout/weight_lag_max"] == 3
    assert status["rollout/mixed_weights_frac"] == 1 / 4


@pytest.mark.parametrize("colocated", [False, True])
def test_a_failure_while_paused_releases_the_lock(monkeypatch, colocated):
    trainer, calls = _trainer(monkeypatch, colocated)
    with pytest.raises(RuntimeError, match="boom"), trainer._rollout_paused():
        raise RuntimeError("boom")
    assert calls[-1] == ("unlock",)
    del calls[:]
    with trainer._rollout_paused():  # and the next pause is a fresh one, not a nested one
        pass
    assert calls[0] == ("lock",) and calls[-1] == ("unlock",)


@pytest.mark.parametrize(
    "partial_rollout, expected", [(False, [("lock",), ("generate",), ("unlock",)]), (True, [("generate",)])]
)
def test_the_sampler_holds_the_lock_for_a_batch_unless_rollout_is_partial(monkeypatch, partial_rollout, expected):
    """The other side of the trainer's pause: a batch in generation makes it wait, or under partial
    rollout does not. A failed generation gives the lock back."""
    calls = []
    monkeypatch.setattr("ray.get", lambda refs: refs)
    sampler = GenerateSamplesActor.__new__(GenerateSamplesActor)
    sampler._partial_rollout = partial_rollout
    sampler.vllm_lock = SimpleNamespace(
        acquire=SimpleNamespace(remote=lambda: calls.append(("lock",))),
        release=SimpleNamespace(remote=lambda: calls.append(("unlock",))),
    )
    with pytest.raises(RuntimeError, match="boom"), sampler._generation_lock():
        calls.append(("generate",))
        raise RuntimeError("boom")
    assert calls == expected


def test_an_actor_has_nothing_to_move_before_its_model_is_built():
    """The engines first leave the GPUs for the model load itself."""
    moved = []
    actor = BaseModelActor.__new__(BaseModelActor)
    actor.to_device("cuda")
    actor.strategy = SimpleNamespace(to_device=lambda *args: moved.append(args))
    actor.model_and_optimizer = ("model", "optimizer")
    actor.to_device("cpu")
    assert moved == [("model", "optimizer", "cpu")]


@pytest.mark.parametrize(
    "offload, moves_model, moves_moments", [("none", True, True), ("optimizer", True, False), ("full", False, False)]
)
def test_moving_a_model_leaves_what_fsdp_offload_keeps_on_the_cpu(monkeypatch, offload, moves_model, moves_moments):
    moved = []
    monkeypatch.setattr(fsdp_strategy, "set_local_shard", lambda tensor, shard: moved.append(tuple(tensor.shape)))
    strategy = fsdp_strategy.FsdpStrategy.__new__(fsdp_strategy.FsdpStrategy)
    strategy.cpu_offload, strategy.offload_optimizer = offload == "full", offload == "optimizer"
    model = SimpleNamespace(to=lambda device: moved.append(("model", device)))
    moments = {"step": torch.tensor(3.0), "exp_avg": torch.zeros(2), "exp_avg_sq": torch.zeros(2)}
    strategy.to_device(model, SimpleNamespace(state={"parameter": moments}), "cpu")
    assert moved == [("model", "cpu")] * moves_model + [(2,), (2,)] * moves_moments  # never the step count


@pytest.mark.parametrize("colocated, init_info_cls", [(True, IPCTrainerInitInfo), (False, NCCLTrainerInitInfo)])
def test_colocated_engines_receive_the_weights_over_cuda_ipc(monkeypatch, colocated, init_info_cls):
    """An engine on the trainer's own GPUs is served by vLLM's IPC backend, one elsewhere by NCCL."""
    handed = {}
    monkeypatch.setattr(
        policy_actor.WeightTransferTrainerFactory, "trainer_init", lambda **kwargs: handed.update(kwargs)
    )
    monkeypatch.setattr(policy_actor.torch.distributed, "get_rank", lambda: 3)
    monkeypatch.setattr(policy_actor.ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    trainer = policy_actor.PolicyTrainer.__new__(policy_actor.PolicyTrainer)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(colocate_all_models=colocated),
        actor=SimpleNamespace(freeze_ngram_embedding=False),
        vllm=SimpleNamespace(tensor_parallel_size=2, pipeline_parallel_size=1, data_parallel_size=1),
    )
    trainer.vllm_engines = [object()]
    trainer.actor, trainer.strategy = SimpleNamespace(model=None), SimpleNamespace(ep_size=1)
    trainer._init_vllm_weight_transfer()
    init_info = handed["init_info"]
    assert type(init_info) is init_info_cls
    assert (init_info.rank, init_info.packed, init_info.packed_buffer_size_bytes) == (3, True, 512 * 1024**2)
