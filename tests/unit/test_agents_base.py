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

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from molt.agents.base import Env, Result, StepEnvRunner, _extract_generation_logprobs


class _Tokenizer:
    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
        return {"input_ids": torch.tensor([[ord(ch) for ch in text]], dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(token_id) for token_id in token_ids)


class _OneStepEnv(Env):
    async def step(self, state, **kwargs):
        state["sampling_params"].max_tokens = 1
        return Result(reward=[2.0], score=[3.0], observation="!", terminated=True)


class _Engine:
    def __init__(self):
        self.seen_sampling_params = []

    async def generate(self, prompt_token_ids, sampling_params, multi_modal_data=None, session_id=None):
        self.seen_sampling_params.append(sampling_params)
        # generate() returns (RequestOutput, off_policy_len); off_policy_len=0 = no
        # mid-generation weight broadcast (on-policy), the partial_rollout-off case.
        return (
            SimpleNamespace(outputs=[SimpleNamespace(token_ids=[65], text="A", finish_reason="stop", logprobs=None)]),
            0,
        )


def test_step_env_runner_isolates_sampling_params_per_trajectory():
    """Validates list-shaped reward/score unwrap to scalars without a dedicated
    normaliser, and that two concurrent rollouts do not share sampling-param state."""
    params = SimpleNamespace(max_tokens=8, logprobs=None)
    engine = _Engine()
    runner = StepEnvRunner(_OneStepEnv)

    async def _run():
        return await asyncio.gather(
            runner.execute("p", "l", params, 64, _Tokenizer(), engine),
            runner.execute("p", "l", params, 64, _Tokenizer(), engine),
        )

    outputs = asyncio.run(_run())

    assert params.max_tokens == 8
    assert len({id(item) for item in engine.seen_sampling_params}) == 2
    assert [output.reward for output in outputs] == [2.0, 2.0]
    assert [output.scores for output in outputs] == [3.0, 3.0]


def test_generation_logprobs_fail_fast_when_vllm_omits_them():
    with pytest.raises(RuntimeError, match="did not return token logprobs"):
        _extract_generation_logprobs([1], None)


class _ClosingEnv(Env):
    closes = 0

    async def close(self):
        type(self).closes += 1


class _TerminatesEnv(_ClosingEnv):
    async def step(self, state, **kwargs):
        return Result(reward=[1.0], observation="!", terminated=True)


class _NeverEndsEnv(_ClosingEnv):
    async def step(self, state, **kwargs):
        return Result(reward=[0.0], observation="x" * 8, terminated=False)


class _StepRaisesEnv(_ClosingEnv):
    async def step(self, state, **kwargs):
        raise RuntimeError("boom in step")


class _ResetRaisesEnv(_ClosingEnv):
    async def reset(self, state):
        raise RuntimeError("boom in reset")

    async def step(self, state, **kwargs):
        return Result(reward=[0.0], observation="", terminated=True)


class _CloseRaisesEnv(_TerminatesEnv):
    async def close(self):
        await super().close()
        raise RuntimeError("boom in close")


def _execute(env_cls, max_length=64):
    params = SimpleNamespace(max_tokens=8, logprobs=None)
    return asyncio.run(StepEnvRunner(env_cls).execute("p", "l", params, max_length, _Tokenizer(), _Engine()))


def test_env_close_runs_once_on_every_exit_path():
    """Teardown must not depend on step() returning terminated/truncated: context
    exhaustion and reset/step exceptions are routine exits for OS-resource envs."""
    for env_cls, raises in [
        (_TerminatesEnv, None),
        (_NeverEndsEnv, None),  # exits via remaining-context exhaustion
        (_StepRaisesEnv, "boom in step"),
        (_ResetRaisesEnv, "boom in reset"),
    ]:
        env_cls.closes = 0
        if raises:
            with pytest.raises(RuntimeError, match=raises):
                _execute(env_cls, max_length=32)
        else:
            _execute(env_cls, max_length=32)
        assert env_cls.closes == 1, env_cls.__name__


def test_env_close_failure_keeps_the_trajectory():
    _CloseRaisesEnv.closes = 0
    trajectory = _execute(_CloseRaisesEnv)
    assert trajectory.reward == 1.0
    assert _CloseRaisesEnv.closes == 1


def test_step_env_runner_caps_feedback_at_max_length():
    trajectory = _execute(_NeverEndsEnv, max_length=32)
    assert len(trajectory.observation_tokens) == 32
    assert trajectory.truncated is True


class _TwoTurnEnv(Env):
    def __init__(self):
        self.turns = 0

    async def step(self, state, **kwargs):
        self.turns += 1
        return Result(reward=float(self.turns == 2), observation="ok", terminated=self.turns == 2)


class _RoutingEngine:
    """Returns the routing of every token it processed, and a different one on every request: a later
    turn that re-processes the whole context (no prefix-cache hit) and routes it differently."""

    def __init__(self):
        self.routing = []

    async def generate(self, prompt_token_ids, sampling_params, multi_modal_data=None, session_id=None):
        tokens = [69, 70] if self.routing else [66, 67, 68]
        rows = np.full((len(prompt_token_ids) + len(tokens) - 1, 2, 2), len(self.routing) + 1, dtype=np.int16)
        self.routing.append(rows)
        logprobs = [{token: SimpleNamespace(logprob=-float(token))} for token in tokens]
        generation = SimpleNamespace(
            token_ids=tokens, text="", finish_reason="stop", logprobs=logprobs, routed_experts=rows
        )
        return SimpleNamespace(outputs=[generation]), 0


def _two_turn_rollout(per_turn):
    runner, engine = StepEnvRunner(_TwoTurnEnv), _RoutingEngine()
    runner.routing_replay_per_turn = per_turn
    params = SimpleNamespace(max_tokens=8, logprobs=1)
    out = asyncio.run(runner.execute("pq", "l", params, 64, _Tokenizer(), engine))
    return (out if isinstance(out, list) else [out]), engine.routing


def test_routing_replay_per_turn_replays_each_turn_under_its_own_request():
    from molt.trainer.rollout.samples_generator import SamplesGenerator

    (merged,), _ = _two_turn_rollout(per_turn=False)
    turns, routing = _two_turn_rollout(per_turn=True)

    # Every turn's sample holds exactly what its own request returned; the last sampled token and
    # the feedback after it were never routed.
    for turn, rows in zip(turns, routing, strict=True):
        routed, unrouted = turn.routed_experts[: len(rows)], turn.routed_experts[len(rows) :]
        assert all((a == b).all() for a, b in zip(routed, rows, strict=True))
        assert unrouted and all(r is None for r in unrouted)
    # The gap the flag closes: the merged sample replays turn 1's routing where turn 2 ran on its own.
    assert (merged.routed_experts[0] == 1).all() and (turns[1].routed_experts[0] == 2).all()

    # The turns partition the merged sample: same tokens, each action range and its logprobs once.
    assert turns[1].observation_tokens == merged.observation_tokens
    assert turns[0].observation_tokens == merged.observation_tokens[: len(turns[0].observation_tokens)]
    assert [r for turn in turns for r in turn.action_ranges] == merged.action_ranges
    for turn in turns:
        ((start, end),) = turn.action_ranges
        assert turn.rollout_log_probs[start:end] == merged.rollout_log_probs[start:end]
    assert [(turn.reward, turn.scores) for turn in turns] == [(merged.reward, merged.scores)] * 2

    samples = [SamplesGenerator._process_response_into_experience(turn, None, 64)[0] for turn in turns]
    assert [int(sample.action_mask.sum()) for sample in samples] == [3, 2]
    assert (samples[1].routed_experts[0, :, :, : len(routing[1])] == 2).all()
