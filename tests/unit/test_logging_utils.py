# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import Mock

from molt.utils.logging_utils import WandbLogger


def test_wandb_logs_generated_samples_with_their_training_step():
    logger = WandbLogger.__new__(WandbLogger)
    logger.handle = Mock()
    logger.samples_table = SimpleNamespace(columns=["global_step", "text", "reward"], data=[])
    metrics = {"generated_samples": ["reply", 0.0], "loss": 0.5}

    logger.log_train(7, metrics)

    logger.samples_table.add_data.assert_called_once_with(7, "reply", 0.0)
    logger.handle.log.assert_called_once_with(
        {"train/global_step": 7, "train/generated_samples": logger.samples_table, "train/loss": 0.5}
    )
    assert metrics["generated_samples"] == ["reply", 0.0]  # TensorBoard reads the same metrics.


def test_wandb_eval_metrics_use_global_step(monkeypatch):
    wandb = SimpleNamespace(
        api=SimpleNamespace(api_key="already-set"),
        login=Mock(),
        init=Mock(),
        define_metric=Mock(),
        Table=Mock(return_value=SimpleNamespace(columns=[], data=[])),
    )
    monkeypatch.setitem(__import__("sys").modules, "wandb", wandb)
    args = SimpleNamespace(
        logger=SimpleNamespace(
            wandb=SimpleNamespace(key="env", org=None, project="test-project", group=None, run_name="test")
        )
    )

    WandbLogger(args)

    wandb.define_metric.assert_any_call("eval/global_step")
    wandb.define_metric.assert_any_call("eval/*", step_metric="eval/global_step", step_sync=True)


def test_wandb_run_config_omits_api_key(monkeypatch):
    wandb = SimpleNamespace(
        api=SimpleNamespace(api_key=None),
        login=Mock(),
        init=Mock(),
        define_metric=Mock(),
        Table=Mock(return_value=SimpleNamespace(columns=[], data=[])),
    )
    monkeypatch.setitem(__import__("sys").modules, "wandb", wandb)
    args = SimpleNamespace(
        logger=SimpleNamespace(
            wandb=SimpleNamespace(key="secret-key", org=None, project="test-project", group=None, run_name="test")
        )
    )

    WandbLogger(args)

    wandb.login.assert_called_once_with(key="secret-key")
    assert "secret-key" not in repr(wandb.init.call_args.kwargs["config"])
    # Nested dicts all the way down: wandb would store a nested namespace as one opaque string.
    assert wandb.init.call_args.kwargs["config"] == {
        "logger": {"wandb": {"key": None, "org": None, "project": "test-project", "group": None, "run_name": "test"}}
    }
    assert args.logger.wandb.key == "secret-key"  # the caller's args are left intact
