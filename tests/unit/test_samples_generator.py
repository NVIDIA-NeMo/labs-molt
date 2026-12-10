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

import sys
import types
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

if "ray" not in sys.modules:
    fake_ray = types.ModuleType("ray")

    def remote(*args, **kwargs):
        if args and len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]

        def decorator(obj):
            return obj

        return decorator

    fake_ray.remote = remote
    fake_ray.put = MagicMock()
    fake_ray.get = MagicMock()
    fake_ray.wait = MagicMock()
    fake_ray.cancel = MagicMock()
    fake_util = types.ModuleType("ray.util")
    fake_placement_group = types.ModuleType("ray.util.placement_group")
    fake_placement_group.PlacementGroup = type("PlacementGroup", (), {})
    fake_placement_group.placement_group = MagicMock()
    fake_util.placement_group = fake_placement_group
    fake_scheduling = types.ModuleType("ray.util.scheduling_strategies")
    fake_scheduling.PlacementGroupSchedulingStrategy = type("PlacementGroupSchedulingStrategy", (), {})
    fake_util.scheduling_strategies = fake_scheduling
    fake_ray.util = fake_util
    sys.modules["ray"] = fake_ray
    sys.modules["ray.util"] = fake_util
    sys.modules["ray.util.placement_group"] = fake_placement_group
    sys.modules["ray.util.scheduling_strategies"] = fake_scheduling
if "vllm" not in sys.modules:
    fake_vllm = types.ModuleType("vllm")

    class SamplingParams:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_vllm.SamplingParams = SamplingParams
    sys.modules["vllm"] = fake_vllm

from molt.agents.base import Trajectory
from molt.trainer.algorithm.replay_buffer import NaiveReplayBuffer
from molt.trainer.rollout import samples_generator
from molt.trainer.rollout.samples_generator import SamplesGenerator


def _new_generator():
    """A SamplesGenerator from its constructor; a test then sets the args and collaborators it uses."""
    return SamplesGenerator(SimpleNamespace(args=None), None, None, None, None)


def _sample(group_id):
    return SimpleNamespace(group_ids=[group_id])


def _prompt_loader(num_prompts):
    """A dataloader yielding one prompt per item, as (index, prompts, labels, images, tools)."""
    return [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(num_prompts)]


def _wire_fake_vllm(generator, monkeypatch, to_sample):
    """Wire the streaming generator to an in-memory vLLM that finishes rollouts FIFO.

    Each dispatched prompt becomes one in-flight rollout handle tagged with its prompt
    string; ray.wait hands them back in dispatch order and ray.get turns a handle into
    the runner's result — a list of ``(light, drop_reason)`` (here one usable light that
    ``to_sample`` maps from the prompt tag).
    """
    generator._dispatch_to_agent_runners = lambda prompts, labels, images, **kw: [
        SimpleNamespace(group_id=prompt) for prompt in prompts
    ]
    monkeypatch.setattr(
        samples_generator.ray,
        "wait",
        lambda handles, num_returns=1, timeout=None, fetch_local=True: ([handles[0]], list(handles[1:])),
    )
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: [(to_sample(handle.group_id), None)])


def test_generate_samples_takes_the_oldest_finished_group_first(monkeypatch):
    """With a trainer slower than the engines the whole pool has finished at every call, and Ray, asked
    for one ready ref, may name any of them: the batch must still be the groups dispatched first."""
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    def wait(handles, num_returns=1, timeout=None, fetch_local=True):
        # Every rollout has finished, its object on another node: a wait that fetches would not see it.
        # Of more ready refs than it is asked for, this Ray names the newest.
        assert not fetch_local
        ready = handles[-num_returns:]
        return ready, [handle for handle in handles if handle not in ready]

    monkeypatch.setattr(samples_generator.ray, "wait", wait)

    samples, *_ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2"]
    assert [handle.group_id for handle in generator._inflight_groups] == ["p3", "p4", "p5", "p6"]


def test_generate_samples_returns_batch_as_rollouts_finish_and_keeps_pool_saturated(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, rollout_metrics, prompts_dispatched, exhausted = generator.generate_samples()

    # Returns exactly batch_size (3) finished groups, in completion (= dispatch) order.
    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2"]
    # Pool stays saturated: 5 dispatched up front, then one refill per completion →
    # 7 dispatched total, the 4 unclaimed rollouts stay in flight for the next call.
    assert prompts_dispatched == 7
    assert [handle.group_id for handle in generator._inflight_groups] == ["p3", "p4", "p5", "p6"]
    assert generator._finished_samples == []
    # No drops and no dynamic filtering → no rollout metrics emitted.
    assert rollout_metrics == {}
    assert exhausted is False


def test_generate_samples_emits_short_batch_when_dataloader_exhausted(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=4, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(2)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, _, prompts_dispatched, exhausted = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1"]
    assert prompts_dispatched == 2
    assert exhausted is True
    assert generator._inflight_groups == []


def _wire_eval_generator(generator, monkeypatch, num_prompts):
    generator.eval_dataloader = _prompt_loader(num_prompts)
    dispatch_sizes = []

    def dispatch(prompts, labels, images, **kwargs):
        dispatch_sizes.append(len(prompts))
        return [SimpleNamespace(group_id=prompt) for prompt in prompts]

    generator._dispatch_to_agent_runners = dispatch
    monkeypatch.setattr(
        samples_generator.ray, "wait", lambda handles, num_returns=1, timeout=None: ([handles[0]], list(handles[1:]))
    )
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: [(_sample(handle.group_id), None)])
    return dispatch_sizes


def test_generate_eval_samples_uses_independent_eval_batch_size(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=1, n_samples_per_prompt=1),
        eval=SimpleNamespace(batch_size=4),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
    )
    dispatch_sizes = _wire_eval_generator(generator, monkeypatch, num_prompts=5)

    samples = generator.generate_eval_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2", "p3", "p4"]
    assert dispatch_sizes == [4, 1]


def test_generate_eval_samples_defaults_to_rollout_batch_size(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1),
        eval=SimpleNamespace(batch_size=None),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
    )
    dispatch_sizes = _wire_eval_generator(generator, monkeypatch, num_prompts=5)

    samples = generator.generate_eval_samples()

    assert len(samples) == 5
    assert dispatch_sizes == [2, 2, 1]


def test_generate_samples_pool_persists_across_calls(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    second, _, prompts_dispatched, _ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in first] == ["p0", "p1", "p2"]
    # The second batch is served from rollouts already in flight after the first call
    # (p3-p5) — vLLM never drained between steps — and the pool is topped back up.
    assert [sample.group_ids[0] for sample in second] == ["p3", "p4", "p5"]
    assert prompts_dispatched == 3  # only the 3 refills, not a fresh batch of 5
    assert [handle.group_id for handle in generator._inflight_groups] == ["p6", "p7", "p8", "p9"]


def test_generate_samples_terminates_when_dataset_not_divisible_by_batch(monkeypatch):
    """A dataset size not divisible by rollout.batch_size must still end its epoch.

    The dataloader drains mid-call while rollouts are still in flight; that exhausted
    iterator (None) with a non-empty pool must NOT be mistaken for a fresh round, which
    used to rebuild the iterator, drop the in-flight tail, and restart the epoch forever.
    """
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(7)  # 7 % 3 != 0
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, _, _, exhausted1 = generator.generate_samples()
    second, _, _, exhausted2 = generator.generate_samples()
    third, _, _, exhausted3 = generator.generate_samples()

    # Three batches tile the 7 prompts exactly once: 3 + 3 + 1, and the last call
    # (which serves the in-flight tail with the dataloader already exhausted) ends
    # the epoch instead of restarting it from p0.
    assert [s.group_ids[0] for s in first] == ["p0", "p1", "p2"]
    assert [s.group_ids[0] for s in second] == ["p3", "p4", "p5"]
    assert [s.group_ids[0] for s in third] == ["p6"]
    assert exhausted1 is False and exhausted2 is False
    assert exhausted3 is True
    assert generator._inflight_groups == [] and generator._finished_samples == []


def test_generate_samples_drops_epoch_tail_smaller_than_dp_groups(monkeypatch):
    """An epoch tail with fewer samples than DP groups is dropped, not enqueued.

    balance_experiences raises when a batch cannot give every DP rank at least one
    sample, so shipping such a tail would kill the run at the end of every epoch.
    """
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=2),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(7)  # tail = 1 sample < 2 DP groups
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    second, *_ = generator.generate_samples()
    third, _, _, exhausted = generator.generate_samples()

    assert len(first) == 3 and len(second) == 3
    assert third == [] and exhausted is True


def test_generator_keeps_no_checkpoint_state_and_resumes_from_dataloader(monkeypatch):
    """The in-flight pool is intentionally NOT persisted.

    Persisting the in-flight (prompt, label, images) payloads bloated checkpoints
    ~1000x (22-78 MB vs ~7 KB) and crashed the driver on resume, so the generator
    is stateless across checkpoints: state_dict() is empty and load_state_dict is a
    no-op tolerant of None/{}. The StatefulDataLoader cursor already points past the
    in-flight prefetch, so on resume those few prompts are skipped (a bounded loss,
    negligible for multi-epoch RL) rather than redispatched.
    """
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=True),  # the in-flight p3-p6 need the saturated pool
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    first, *_ = generator.generate_samples()
    assert [sample.group_ids[0] for sample in first] == ["p0", "p1", "p2"]
    # p3-p6 are in flight at the checkpoint; the generator carries no state for them.
    assert generator.state_dict() == {}

    restored = _new_generator()
    restored.args = generator.args
    # The StatefulDataLoader cursor in the checkpoint already points past the
    # prefetched prompts (p0-p6 were read), so resume starts at p7.
    restored.prompts_dataloader = [(i, [f"p{i}"], [f"l{i}"], [None], [None]) for i in range(7, 10)]
    _wire_fake_vllm(restored, monkeypatch, _sample)
    restored.load_state_dict(None)  # tolerate a missing payload
    restored.load_state_dict({})  # and an empty one

    second, _, newly_dispatched, _ = restored.generate_samples()
    # Resume continues from the dataloader cursor; the in-flight p3-p6 are not retrained.
    assert [sample.group_ids[0] for sample in second] == ["p7", "p8", "p9"]
    assert newly_dispatched == 3


def test_generate_samples_drops_filtered_groups_and_refills_their_slots(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=2, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(dynamic_filtering_enable=True, dynamic_filtering_range=(0.0, 1.0)),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)

    # p1's mean score (1.0) sits on the boundary of the open range (0, 1) → filtered out.
    group_score = {"p0": 0.5, "p1": 1.0, "p2": 0.5, "p3": 0.5}

    def scored_sample(group_id):
        return SimpleNamespace(group_ids=[group_id], scores=[torch.tensor(group_score[group_id])])

    _wire_fake_vllm(generator, monkeypatch, scored_sample)

    samples, rollout_metrics, prompts_dispatched, _ = generator.generate_samples()

    # p1 is dropped; p2 (refilled into p1's freed slot) completes the batch. Without partial rollout
    # only the dropped group's replacement goes out, so the pool is empty when the batch ships.
    assert [sample.group_ids[0] for sample in samples] == ["p0", "p2"]
    assert prompts_dispatched == 3  # p0,p1 up front; p2 replaces the dropped p1
    assert rollout_metrics["dynamic_filtering_pass_rate"] == 2 / 3 * 100
    # The filtered group is tallied by reason for observability.
    assert rollout_metrics["rollout/dropped/dynamic_filter"] == 1.0
    assert rollout_metrics["rollout/dropped/total"] == 1.0


def test_generate_samples_stops_once_a_whole_pool_of_rollouts_failed(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=2, vllm_generate_batch_size=3),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    # Rollouts dropped for any other reason keep refilling their slots until the dataset is spent.
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: [(None, "no_action_tokens")] * 2)
    samples, rollout_metrics, _, exhausted = generator.generate_samples()
    assert samples == [] and exhausted and rollout_metrics["rollout/dropped/no_action_tokens"] == 20.0

    # Every rollout failing in the runner stops the run after one pool: 3 prompts x 2 rollouts.
    monkeypatch.setattr(samples_generator.ray, "get", lambda handle: [(None, "runner_error")] * 2)
    with pytest.raises(RuntimeError, match="6 rollouts failed with no group accepted in between"):
        generator.generate_samples()


def test_generate_samples_stops_once_a_whole_pool_fails_after_an_accepted_group(monkeypatch):
    """An outage that starts in the middle of a batch stops the run as well, instead of spending the
    rest of the dataset on rollouts that fail."""
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=3),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(100)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    # p0 is accepted; from then on every rollout fails in the runner.
    monkeypatch.setattr(
        samples_generator.ray,
        "get",
        lambda handle: [(_sample("p0"), None)] if handle.group_id == "p0" else [(None, "runner_error")],
    )

    with pytest.raises(RuntimeError, match="3 rollouts failed with no group accepted in between"):
        generator.generate_samples()
    assert len(list(generator._dataloader_iter)) == 95  # p0-p4 went out: the rest of the dataset is untouched


def test_generate_samples_goes_on_while_groups_are_accepted_between_failed_ones(monkeypatch):
    """The guard counts the rollouts that failed since a group was last accepted, not all of them."""
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=4, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(20)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    # Every second rollout fails in the runner: p1, p3, p5.
    failed = {"p1", "p3", "p5"}
    monkeypatch.setattr(
        samples_generator.ray,
        "get",
        lambda handle: [(None, "runner_error")] if handle.group_id in failed else [(_sample(handle.group_id), None)],
    )

    samples, rollout_metrics, *_ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p2", "p4", "p6"]
    assert rollout_metrics["rollout/dropped/runner_error"] == 3.0  # more than one pool (2) in all


def test_generate_samples_stops_when_no_group_is_accepted_between_failed_rollouts(monkeypatch):
    """Groups dropped for another reason do not hide an outage: with none accepted, the failures add up."""
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=2),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    # In turn a rollout comes back without action tokens and the next one fails in the runner.
    monkeypatch.setattr(
        samples_generator.ray,
        "get",
        lambda handle: [(None, "runner_error" if int(handle.group_id[1:]) % 2 else "no_action_tokens")],
    )

    with pytest.raises(RuntimeError, match="2 rollouts failed with no group accepted in between"):
        generator.generate_samples()


def test_generate_samples_stops_when_every_group_loses_a_rollout(monkeypatch):
    """Half the runners broken: every group is short of a rollout, so none is accepted and none runs
    without a failure. The failures add up to a pool and the run stops."""
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=2, vllm_generate_batch_size=3),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(100)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    monkeypatch.setattr(
        samples_generator.ray, "get", lambda handle: [(_sample(handle.group_id), None), (None, "runner_error")]
    )

    with pytest.raises(RuntimeError, match="6 rollouts failed with no group accepted in between"):
        generator.generate_samples()


def test_dynamic_filtering_counts_compaction_segments_once_per_rollout(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(n_samples_per_prompt=2),
        algo=SimpleNamespace(dynamic_filtering_range=(0.4, 0.6)),
    )
    samples = [
        SimpleNamespace(rollout_ids=[rollout_id], scores=torch.tensor([score]))
        for rollout_id, score in [("a", 1.0), ("a", 1.0), ("a", 1.0), ("b", 0.0)]
    ]
    # run_group now builds each response into a (light Experience, drop_reason) on the runner;
    # _filter_group just unpacks and applies the DAPO group filter.
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(sample, None) for sample in samples])
    score_stats = defaultdict(float)

    kept = generator._filter_group(object(), True, defaultdict(int), score_stats=score_stats)

    assert kept == samples
    assert dict(score_stats) == {"score_sum": 1.0, "score_n": 2, "groups": 1.0, "all_pass": 0.0, "all_fail": 0.0}


def test_training_drops_a_group_that_lost_a_rollout_and_eval_keeps_it(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(rollout=SimpleNamespace(n_samples_per_prompt=2))
    kept_rollout = SimpleNamespace(rollout_ids=["a"], scores=torch.tensor([1.0]))
    monkeypatch.setattr(samples_generator.ray, "get", lambda _: [(kept_rollout, None), (None, "runner_error")])

    drops = defaultdict(int)
    assert generator._filter_group(object(), False, drops, whole_groups=True) == []  # training: refilled
    assert dict(drops) == {"runner_error": 1, "incomplete_group": 1}
    assert generator._filter_group(object(), False, defaultdict(int)) == [kept_rollout]  # eval


def test_process_response_preserves_text_info_through_replay_buffer_append():
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=list(range(8)),
            action_ranges=[(2, 4), (6, 7)],
            rollout_log_probs=[float(i) for i in range(8)],
            reward=1.0,
            scores=1.0,
            extra_logs={"feedback": "wrong unit"},
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert drop_reason is None
    assert experience.info["feedback"] == "wrong unit"
    assert experience.response_length.item() == 3
    assert experience.action_mask.sum().item() == 3
    torch.testing.assert_close(
        experience.action_mask,
        torch.tensor([[False, True, True, False, False, True, False]]),
    )
    torch.testing.assert_close(
        experience.rollout_log_probs,
        torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]]),
    )

    replay_buffer = NaiveReplayBuffer(sample_batch_size=1, cpu_offload=False)
    replay_buffer.append(experience)
    assert replay_buffer.items[0].info["feedback"] == "wrong unit"


def test_process_response_rejects_action_ranges_outside_trajectory():
    with pytest.raises(ValueError, match="Invalid action range"):
        SamplesGenerator._process_response_into_experience(
            Trajectory(
                prompt="p",
                label="l",
                images=None,
                observation_text="",
                observation_tokens=[0, 1, 2],
                action_ranges=[(2, 4)],
                rollout_log_probs=[0.0, 0.0, 0.0],
                reward=1.0,
                scores=1.0,
            ),
            media_ids=set(),
            truncate_length=8,
        )


def test_process_response_skips_misaligned_rollout_logprobs():
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=[0, 1, 2],
            action_ranges=[(1, 3)],
            rollout_log_probs=[0.0, 0.0],
            reward=1.0,
            scores=1.0,
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert experience is None
    assert drop_reason == "logprob_misalign"


def test_process_response_drops_a_rollout_that_sampled_an_image_placeholder():
    # Token 9 is the image placeholder: in the prompt (position 1) it has an image behind it, among
    # the generated tokens (action range 3..5) it has none.
    def process(observation_tokens):
        return SamplesGenerator._process_response_into_experience(
            Trajectory(
                prompt="p",
                label="l",
                images=None,
                observation_text="",
                observation_tokens=observation_tokens,
                action_ranges=[(3, 5)],
                rollout_log_probs=[0.0] * 5,
                reward=1.0,
                scores=1.0,
            ),
            media_ids={9},
            truncate_length=8,
        )

    assert process([0, 9, 2, 3, 9]) == (None, "sampled_media_token")
    experience, drop_reason = process([0, 9, 2, 3, 4])
    assert drop_reason is None and experience.response_length.item() == 2


def test_warm_resume_state_dict_materializes_lazy_samples(tmp_path, monkeypatch):
    """Under distributed rollout every finished sample is offloaded (heavy_ref set). state_dict()
    must MATERIALIZE a local copy (copy + reload) so the warm buffer survives a runner restart,
    while leaving the originals lazy so the current step still ships them cheaply."""
    import os

    from molt.trainer.algorithm import experience as exp_mod
    from molt.trainer.algorithm.experience import Experience

    # Fake Ray object store so offload()/reload() work without a live Ray.
    store, counter = {}, {"n": 0}

    def fake_put(obj):
        counter["n"] += 1
        key = f"ref{counter['n']}"
        store[key] = obj
        return key

    monkeypatch.setattr(exp_mod.ray, "put", fake_put)
    monkeypatch.setattr(exp_mod.ray, "get", lambda ref: store[ref])

    # A finished-but-untrained sample, offloaded (lazy) exactly as the runner leaves it.
    e = Experience(
        sequences=torch.tensor([[1, 2, 3]]),
        attention_mask=torch.tensor([[1, 1, 1]]),
        rewards=torch.tensor([1.0]),
        group_ids=["g0"],
        rollout_ids=["r0"],
    )
    e.offload()
    assert e.heavy_ref is not None and e.sequences is None  # lazy: heavy tensors in the store

    gen = _new_generator()
    gen.args = SimpleNamespace(ckpt=SimpleNamespace(warm_resume_rollouts=True, path=str(tmp_path / "ckpt")))
    gen._finished_samples = [e]

    sd = gen.state_dict()
    assert sd.get("buffer_file") and os.path.exists(sd["buffer_file"])
    # Original stays lazy — materialization happened on a copy, not in place.
    assert e.heavy_ref is not None and e.sequences is None

    # A fresh generator (post-restart) restores the untrained tail as fully-local Experiences.
    gen2 = _new_generator()
    gen2.load_state_dict(sd)
    restored = gen2._resumed_samples
    assert len(restored) == 1
    assert restored[0].heavy_ref is None  # local, not a dead handle
    assert torch.equal(restored[0].sequences, torch.tensor([[1, 2, 3]]))
    assert restored[0].group_ids == ["g0"]


def test_warm_resume_state_dict_noop_when_disabled(tmp_path):
    """The flag gates the whole feature: with warm_resume_rollouts off, no file is written."""
    gen = _new_generator()
    gen.args = SimpleNamespace(ckpt=SimpleNamespace(warm_resume_rollouts=False, path=str(tmp_path / "ckpt")))
    gen._finished_samples = [SimpleNamespace(group_ids=["g0"], heavy_ref=None)]
    assert gen.state_dict() == {}


def test_dispatch_spreads_each_groups_rollouts_over_runners_and_rejoins_them(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(n_samples_per_prompt=4),
        algo=SimpleNamespace(advantage=SimpleNamespace(is_correction_level="off")),
    )
    generator._rr = 0
    calls = []

    def runner(name):
        def remote(prompt, label, img, sampling_params, max_length, n_samples, tools=None, group_id=None, **_):
            calls.append((prompt, n_samples, group_id))
            return f"{name}:{prompt}"

        return SimpleNamespace(run_group=SimpleNamespace(remote=remote))

    generator.agent_runners = [runner("r0"), runner("r1")]
    monkeypatch.setattr(samples_generator, "_gather_group", SimpleNamespace(remote=lambda *parts: list(parts)))

    refs = generator._dispatch_to_agent_runners(["p0", "p1"], ["l0", "l1"])

    # One re-joined ref per prompt group; its n_samples rollouts were dispatched one per call,
    # round-robined across the runners...
    assert refs == [["r0:p0", "r1:p0", "r0:p0", "r1:p0"], ["r0:p1", "r1:p1", "r0:p1", "r1:p1"]]
    assert all(n_samples == 1 for _, n_samples, _ in calls)
    # ...and all of a prompt's rollouts share one group_id that differs across prompts.
    group_ids = {prompt: {gid for p, _, gid in calls if p == prompt} for prompt in ("p0", "p1")}
    assert len(group_ids["p0"]) == 1 and len(group_ids["p1"]) == 1 and group_ids["p0"] != group_ids["p1"]


def test_without_partial_rollout_the_pool_holds_one_batch_and_drains(monkeypatch):
    """partial_rollout_enable off (the default): the pool never holds more rollouts than the batch still
    needs, so nothing is in flight when the trainer refits vLLM between batches."""
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=3, n_samples_per_prompt=1, vllm_generate_batch_size=5),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(10)
    _wire_fake_vllm(generator, monkeypatch, _sample)

    samples, _, prompts_dispatched, _ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0", "p1", "p2"]
    assert prompts_dispatched == 3  # capacity 5, but only the batch's 3 prompts go out
    assert generator._inflight_groups == []  # pool drained: the refit sees no in-flight rollout


def test_prompts_drained_flags_the_spent_epoch_while_rollouts_are_still_in_flight(monkeypatch):
    # 20 prompts, 4 per batch, 8 in flight (partial rollout keeps the pool refilled): the loader is
    # spent several batches before the episode ends. From the batch that dispatches the last prompt
    # on, the checkpoint must point at the next episode (prompts_drained) even though rollouts are
    # still in the pool; before that it is mid-epoch.
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=4, n_samples_per_prompt=1, vllm_generate_batch_size=8),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        ckpt=SimpleNamespace(warm_resume_rollouts=False),
        actor=SimpleNamespace(num_nodes=1, num_gpus_per_node=1),
        fsdp=SimpleNamespace(cp_size=1, tp_size=1),
        train=SimpleNamespace(partial_rollout_enable=True),
    )
    generator.prompts_dataloader = _prompt_loader(20)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    assert generator.prompts_drained is False  # nothing dispatched yet

    dispatched_total, drained_with_pool = 0, False
    for _ in range(10):
        _, _, dispatched, exhausted = generator.generate_samples()
        dispatched_total += dispatched
        assert generator.prompts_drained is (dispatched_total == 20)
        if generator.prompts_drained and generator._inflight_groups:
            drained_with_pool = True  # the spent-loader / non-empty-pool state the fix is about
        if exhausted:
            break
    assert exhausted and dispatched_total == 20 and drained_with_pool


def test_stateful_dataloader_restores_a_spent_iterator_as_a_fresh_epoch():
    # The fact the trainer's checkpoint rule rests on: a StatefulDataLoader snapshot taken after
    # its iterator raised StopIteration does not resume "finished" — it yields the whole epoch again.
    from torchdata.stateful_dataloader import StatefulDataLoader

    loader = StatefulDataLoader(list(range(6)), batch_size=2, shuffle=False)
    it = iter(loader)
    assert [b.tolist() for b in it] == [[0, 1], [2, 3], [4, 5]]
    spent = loader.state_dict()

    restored = StatefulDataLoader(list(range(6)), batch_size=2, shuffle=False)
    restored.load_state_dict(spent)
    assert [b.tolist() for b in restored] == [[0, 1], [2, 3], [4, 5]]


def test_process_response_scatters_the_sampler_top_k_onto_the_step_axis():
    top = (np.array([[5, 6], [7, 8]]), np.array([[-0.5, -1.5], [-0.2, -2.2]], dtype=np.float32))
    experience, drop_reason = SamplesGenerator._process_response_into_experience(
        Trajectory(
            prompt="p",
            label="l",
            images=None,
            observation_text="",
            observation_tokens=[0, 1, 2, 3, 4],
            action_ranges=[(2, 4)],
            rollout_log_probs=[0.0] * 5,
            rollout_top_logprobs=[top],
            reward=1.0,
            scores=1.0,
        ),
        media_ids=set(),
        truncate_length=8,
    )

    assert drop_reason is None
    # Tokens 2 and 3 were generated: their candidates sit at steps 1 and 2 (step = token - 1), seq last.
    torch.testing.assert_close(experience.rollout_top_ids, torch.tensor([[[0, 5, 7, 0], [0, 6, 8, 0]]]))
    torch.testing.assert_close(
        experience.rollout_top_log_probs, torch.tensor([[[0.0, -0.5, -0.2, 0.0], [0.0, -1.5, -2.2, 0.0]]])
    )
    # Rides the replay-buffer split / unpad like every other step tensor.
    replay_buffer = NaiveReplayBuffer(sample_batch_size=1, cpu_offload=False)
    replay_buffer.append(experience)
    assert replay_buffer.items[0].rollout_top_ids.shape == (2, 4)


def test_dispatch_always_asks_for_the_sampled_tokens_logprob(monkeypatch):
    # A KL to the rollout policy (--algo.kl.ref rollout) reads it off the samples with the IS
    # correction off, so the rollout records it on every run.
    sent = []
    runner = SimpleNamespace(run_group=SimpleNamespace(remote=lambda *args, **kwargs: sent.append(args[3])))
    monkeypatch.setattr(samples_generator, "_gather_group", SimpleNamespace(remote=lambda *parts: None))
    generator = _new_generator()
    generator.agent_runners, generator._rr = [runner], 0
    generator.args = SimpleNamespace(rollout=SimpleNamespace(n_samples_per_prompt=1))

    generator._dispatch_to_agent_runners(["p"], ["l"])

    assert sent[0].logprobs == 1


def test_generate_samples_warns_while_no_rollout_finishes(monkeypatch):
    generator = _new_generator()
    generator.args = SimpleNamespace(
        rollout=SimpleNamespace(batch_size=1, n_samples_per_prompt=1, vllm_generate_batch_size=1),
        algo=SimpleNamespace(dynamic_filtering_enable=False),
        train=SimpleNamespace(partial_rollout_enable=False),
    )
    generator.prompts_dataloader = _prompt_loader(3)
    _wire_fake_vllm(generator, monkeypatch, _sample)
    timeouts_left = [2]  # the first two waits end with nothing ready

    def wait(handles, num_returns=1, timeout=None, fetch_local=True):
        if not timeouts_left[0]:
            return [handles[0]], list(handles[1:])
        timeouts_left[0] -= bool(timeout)  # a look at what has finished (timeout 0) finds nothing either
        return [], handles

    monkeypatch.setattr(samples_generator.ray, "wait", wait)
    warnings = []
    monkeypatch.setattr(samples_generator.logger, "warning", warnings.append)

    samples, *_ = generator.generate_samples()

    assert [sample.group_ids[0] for sample in samples] == ["p0"]  # it kept waiting for the rollout
    assert warnings == [
        "No rollout finished in 600 s; 1 in flight.",
        "No rollout finished in 1200 s; 1 in flight.",
    ]
