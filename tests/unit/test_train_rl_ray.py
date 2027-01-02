# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import runpy
import sys

import pytest
import ray

from molt.cli import train_rl_ray
from molt.cli.train_rl_ray import _ray_runtime_env_vars


def test_ray_runtime_env_forwards_wandb_settings(monkeypatch):
    expected = {
        "WANDB_API_KEY": "test-api-key",
        "WANDB_ENTITY": "test-entity",
        "WANDB_MODE": "offline",
    }
    for name, value in expected.items():
        monkeypatch.setenv(name, value)

    env_vars = _ray_runtime_env_vars()

    assert {name: env_vars[name] for name in expected} == expected


def test_ray_runtime_env_omits_empty_optional_settings(monkeypatch):
    for name in ("WANDB_API_KEY", "WANDB_ENTITY", "WANDB_MODE"):
        monkeypatch.delenv(name, raising=False)

    env_vars = _ray_runtime_env_vars()

    assert not {"WANDB_API_KEY", "WANDB_ENTITY", "WANDB_MODE"} & env_vars.keys()


@pytest.mark.parametrize(
    ("top_k", "force_on_policy", "max_epochs", "eval_only", "accepted"),
    [
        (32, False, 1, False, False),
        (32, True, 1, False, True),
        (32, True, 2, False, False),
        (0, False, 1, False, True),
        (32, False, 1, True, True),
    ],
    ids=["two-windows", "single-update", "two-epochs", "centering-off", "eval-only"],
)
def test_score_centering_training_requires_a_single_update(
    monkeypatch, top_k, force_on_policy, max_epochs, eval_only, accepted
):
    argv = [
        "train_rl_ray",
        "--actor.model_name_or_path=unused-model",
        "--actor.num_gpus_per_node=1",
        "--vllm.num_engines=1",
        "--train.agent_path=unused-agent.py",
        "--rollout.batch_size=128",
        "--rollout.n_samples_per_prompt=1",
        "--train.batch_size=64",
        f"--train.max_epochs={max_epochs}",
        f"--algo.advantage.score_centering_top_k={top_k}",
        "--algo.advantage.is_correction_level=off",
    ]
    if force_on_policy:
        argv.append("--train.force_on_policy")
    if eval_only:
        argv.extend(["--eval.eval_only", "--eval.dataset=unused-eval-dataset"])

    def stop_before_strategy_init(args):
        assert args.train.force_on_policy is force_on_policy
        assert args.eval.eval_only is eval_only
        raise SystemExit("reached strategy setup")

    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    monkeypatch.setattr("molt.utils.get_strategy", stop_before_strategy_init)
    expected = (
        pytest.raises(SystemExit, match="^reached strategy setup$")
        if accepted
        else pytest.raises(ValueError, match=r"score_centering_top_k.*--train\.force_on_policy.*--train\.max_epochs 1")
    )
    with expected:
        runpy.run_path(train_rl_ray.__file__, run_name="__main__")
