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

"""Weight lag: how many weight syncs a sample trails the step that trains on it by, the metrics that
report it, and --train.max_weight_lag, which keeps the prompt groups past a bound out of training.
The versions are the engines' labels of the tokens they sample: test_colocate_all_models hands them
the number of a sync, test_router reads them from a reply, and test_agents_base and test_chat_server
keep them per segment."""

import itertools
import subprocess
import sys
from collections import deque
from types import SimpleNamespace

import pytest

from molt.trainer import rl_trainer
from molt.trainer.algorithm.experience import Experience

TrainingActor = getattr(rl_trainer.TrainingActor, "__ray_actor_class__", rl_trainer.TrainingActor)


def _trainer(monkeypatch, *, colocated=False, force_sync=False, max_weight_lag=None, syncs=True, dp_ranks=1):
    """A TrainingActor over fakes, and the batches its steps trained on. A step trains, then syncs
    the weights (``syncs=False``: its actor is frozen); the engines keep the number of their last sync."""
    monkeypatch.setattr("ray.get", lambda refs: refs)

    def engine_call(engines, method, *args):
        if method == "update_weight_version":
            engines.weight_version = int(args[0])

    monkeypatch.setattr(rl_trainer, "batch_vllm_engine_call", engine_call)
    for name in ("offload_vllm_reload_fsdp", "offload_fsdp_reload_vllm"):
        monkeypatch.setattr(rl_trainer, name, lambda *args: None)
    monkeypatch.setattr(rl_trainer.BaseRLTrainer, "broadcast_to_vllm", lambda self: None)
    monkeypatch.setattr(rl_trainer.BaseRLTrainer, "_save_checkpoint", lambda self, *args: None)
    trained = []

    def train_step(self, rollout_samples, global_step):
        trained.append(rollout_samples)
        if global_step >= self.freezing_actor_steps:
            self.broadcast_to_vllm()
        return {}, global_step + 1

    monkeypatch.setattr(rl_trainer.BaseRLTrainer, "train_step", train_step)

    trainer = TrainingActor.__new__(TrainingActor)
    trainer.args = SimpleNamespace(
        train=SimpleNamespace(force_sync_mode=force_sync, max_weight_lag=max_weight_lag),
        actor=SimpleNamespace(freeze_ngram_embedding=False, num_nodes=1, num_gpus_per_node=dp_ranks),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    lock = SimpleNamespace(remote=lambda: None)
    trainer.vllm_lock = SimpleNamespace(acquire=lock, release=lock)
    trainer.vllm_engines, trainer._fsdp_groups = SimpleNamespace(weight_version=0), []
    trainer.freezing_actor_steps = 0 if syncs else float("inf")
    trainer._colocated, trainer._prefix_caching_enabled, trainer._rollout_pause_held = colocated, False, False
    trainer._weight_version = 0
    trainer.wandb_logger = trainer.tensorboard_logger = None
    return trainer, trained


def _fit(trainer, batches, rollout_metrics=()):
    """Run the trainer's queue loop against a sampler that makes its next batch the moment it gets a
    slot. Returns the status logged for each step."""
    batches, queue, logged = iter(batches), deque(), []

    def on_slot(global_step=0, block=True):
        batch = next(batches, None)
        queue.append("done" if batch is None else (batch, {}, dict(rollout_metrics), 0.0, 0.0))

    trainer.rollout_slots = SimpleNamespace(put=on_slot)
    trainer.rollout_queue = SimpleNamespace(get=lambda block: queue.popleft())
    trainer.save_logs_and_checkpoints = lambda global_step, status, client_states: logged.append(status)
    on_slot()  # the slot a run starts with
    trainer.fit()
    return logged


def _sample(group, oldest, newest):
    return Experience(group_ids=[group], weight_versions=[(oldest, newest)])


@pytest.mark.parametrize(
    "force_sync, colocated, lags",
    [
        (True, False, [0, 0, 0]),  # synchronous: a batch is generated after the sync before it
        (True, True, [0, 0, 0]),
        (False, False, [0, 1, 1]),  # asynchronous: generated during the step before it
        (False, True, [0, 1, 1]),
    ],
)
def test_a_batch_trails_by_what_its_mode_implies(monkeypatch, force_sync, colocated, lags):
    trainer, _ = _trainer(monkeypatch, colocated=colocated, force_sync=force_sync)

    def sampler():
        while True:
            version = trainer.vllm_engines.weight_version  # the engines' label when the batch is generated
            yield [_sample("group", version, version)]

    logged = _fit(trainer, itertools.islice(sampler(), 3))
    assert [status["rollout/weight_lag_max"] for status in logged] == lags
    assert [status["rollout/spans_sync_rate"] for status in logged] == [0, 0, 0]


def test_a_sample_trails_by_the_syncs_since_its_oldest_token(monkeypatch):
    """And it spans a sync when its newest token has a later version. Without a bound all are trained on."""
    trainer, trained = _trainer(monkeypatch, syncs=False)
    trainer._weight_version = 3
    batch = [
        _sample("a", 0, 0),  # before every sync
        _sample("b", 1, 2),  # in flight during the second sync
        _sample("c", 3, 3),  # by the current weights
        Experience(group_ids=["d"]),  # saved before the versions were recorded: before every sync
    ]
    (status,) = _fit(trainer, [batch])
    assert status["rollout/weight_lag_mean"] == (3 + 2 + 0 + 3) / 4
    assert status["rollout/weight_lag_max"] == 3
    assert status["rollout/spans_sync_rate"] == 1 / 4
    assert trained[0] is batch
    assert not any(name.startswith("rollout/dropped") for name in status)


def test_a_group_past_the_bound_is_not_trained_on(monkeypatch):
    """The segments of a rollout have each their own lag. One past the bound takes its whole prompt
    group with it, and the step trains on the groups that are left."""
    trainer, trained = _trainer(monkeypatch, max_weight_lag=1, syncs=False)
    trainer._weight_version = 3
    old_segment, new_segment = _sample("stale", 1, 1), _sample("stale", 3, 3)  # lags 2 and 0
    kept = [_sample("fresh", 2, 2), _sample("fresh", 3, 3)]  # lags 1 and 0
    batch = [old_segment, kept[0], new_segment, kept[1]]
    (status,) = _fit(trainer, [batch], rollout_metrics={"rollout/dropped/total": 3.0})
    assert trained == [kept]
    assert status["rollout/weight_lag_max"] == 1
    assert status["rollout/weight_lag_mean"] == 0.5
    assert status["rollout/dropped/weight_lag"] == 2
    assert status["rollout/dropped/total"] == 3 + 2  # with what the sampler dropped


def test_a_batch_left_with_fewer_samples_than_dp_ranks_is_skipped(monkeypatch):
    """Its slot goes back, so the sampler makes the next batch and the run goes on."""
    trainer, trained = _trainer(monkeypatch, max_weight_lag=1, syncs=False, dp_ranks=2)
    trainer._weight_version = 3
    mostly_stale = [_sample("a", 0, 0), _sample("b", 3, 3)]
    current = [_sample("c", 3, 3), _sample("d", 3, 3)]
    logged = _fit(trainer, [mostly_stale, current])
    assert trained == [current]
    assert len(logged) == 1 and "rollout/dropped/weight_lag" not in logged[0]


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--train.max_weight_lag", "0"], "--train.max_weight_lag 0 is below 1"),
        (["--train.max_weight_lag", "1", "--train.async_queue_size", "3", "--train.force_sync_mode"], "is below 2"),
        # A bound the mode can meet passes, and the check after it speaks.
        (["--train.max_weight_lag", "0", "--train.force_sync_mode"], "requires n_samples_per_prompt > 1"),
    ],
)
def test_cli_rejects_a_bound_below_the_lag_of_every_batch(flags, message):
    result = subprocess.run(
        [sys.executable, "-m", "molt.cli.train_rl_ray", "--actor.model_name_or_path", "unused"]
        + ["--vllm.num_engines", "1", "--data.max_len", "2048", "--train.agent_path", "unused"]
        + ["--algo.advantage.estimator", "rloo", "--rollout.n_samples_per_prompt", "1", *flags],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode != 0
    assert message in result.stderr
