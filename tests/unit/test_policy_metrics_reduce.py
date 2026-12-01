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

"""``PolicyTrainer._record_status``: one microbatch's metrics, reduced across ranks by key."""

from types import SimpleNamespace

import pytest
import torch

from molt.trainer.workers.policy_actor import PolicyTrainer


def _status(num_tokens, policy_loss, **per_sample):
    """What training_step reports for a microbatch of two samples: a token-weighted scalar and
    sample-weighted per-sample values."""
    metrics = {"policy_loss": torch.tensor(policy_loss), **{k: torch.tensor(v) for k, v in per_sample.items()}}
    weights = {"policy_loss": "token", **dict.fromkeys(per_sample, "sample")}
    return {"metrics": metrics, "weights": weights, "num_samples": 2.0, "num_action_tokens": float(num_tokens)}


def _reduce(statuses):
    """Run _record_status as every rank of one group and return each rank's merged status."""
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    pbar = SimpleNamespace(set_postfix=lambda status: None)
    gathered = []  # what each rank sends, in rank order
    trainer.strategy = SimpleNamespace(all_gather_object=lambda local: gathered.append(local) or [local])
    for status in statuses:
        trainer._record_status(status, [], pbar)
    trainer.strategy = SimpleNamespace(all_gather_object=lambda local: gathered)
    merged = []
    for status in statuses:
        trainer._record_status(status, merged, pbar)
    return merged


def test_uniform_keys_give_the_weighted_mean_over_ranks():
    """Every rank reports every key: the token- and sample-weighted means over both ranks."""
    for merged in _reduce([_status(10, 1.0, reward=[1.0, 0.0]), _status(30, 3.0, reward=[1.0, 1.0])]):
        assert merged["policy_loss"] == pytest.approx(2.5)  # (1 * 10 + 3 * 30) / 40 tokens
        assert merged["reward"] == pytest.approx(0.75)  # 3 of 4 samples
        assert (merged["_num_action_tokens"], merged["_num_samples"]) == (20, 2)  # per-rank means


def test_key_on_one_rank_is_averaged_over_that_rank_and_moves_nothing_else():
    """image_tokens exists on the first rank only (the other holds text-only rows)."""
    ranks = [_status(10, 1.0, reward=[1.0, 0.0], image_tokens=[64.0, 32.0]), _status(30, 3.0, reward=[1.0, 1.0])]
    for merged in _reduce(ranks):
        assert merged["image_tokens"] == pytest.approx(48.0)
        assert merged["policy_loss"] == pytest.approx(2.5)
        assert merged["reward"] == pytest.approx(0.75)
        assert (merged["_num_action_tokens"], merged["_num_samples"]) == (20, 2)
