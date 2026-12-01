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

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from molt.models.utils import mismatch_metrics


@pytest.mark.parametrize(
    "kl,exit_code",
    [(-0.5, 1), (0.5, 1), (-0.01, 0), (0.01, 0), (-0.009, 0), (0.009, 0), (0.0, 0), (None, 0)],
)
def test_e2e_summary_checks_magnitude_of_signed_kl(tmp_path, kl, exit_code):
    metrics = {"reward": 1.0, "actor_grad_norm": 1.0}
    if kl is not None:
        metrics["vllm_kl"] = kl
    log = tmp_path / "train.log"
    log.write_text(f"Global step 1: {metrics!r}\nGlobal step 2: {metrics!r}\n")
    summary = tmp_path / "summary.md"

    result = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "e2e/summarize_metrics.py"),
            str(log),
            "--out",
            str(summary),
        ],
        capture_output=True,
        text=True,
        timeout=10,
    )

    assert result.returncode == exit_code, result.stderr
    assert summary.read_text().strip() == result.stdout.strip()
    if exit_code:
        assert f"vllm_kl mean {kl:.2e}" in result.stdout
        assert "rollout and trainer log-probs disagree" in result.stdout
    else:
        assert "No alerts." in result.stdout


def test_bitwise_frac_counts_last_bit_differences_that_a_printed_value_hides():
    rollout = torch.tensor([[-0.5, -1.25, -2.0, -3.0]])
    train = rollout.clone()
    train[0, 1] = torch.nextafter(train[0, 1], torch.tensor(0.0))  # one ulp away: same 6-decimal print
    mask = torch.tensor([[True, True, True, False]])  # the masked token is never counted
    m = mismatch_metrics(rollout, train, mask)
    assert abs(m["mismatch/bitwise_frac"].item() - 1 / 3) < 1e-6
    assert m["mismatch/abs_diff_mean"].item() > 0
    assert m["mismatch/k3_kl"].item() >= 0


def test_identical_bytes_read_exactly_zero_everywhere():
    rollout = torch.randn(2, 5)
    mask = torch.ones(2, 5, dtype=torch.bool)
    m = mismatch_metrics(rollout, rollout.clone(), mask)
    # Every importance weight is exactly 1; the difference metrics are exactly 0.
    assert m.pop("mismatch/is_weight_mean").item() == m.pop("mismatch/is_weight_sq_mean").item() == 1.0
    assert all(v.item() == 0.0 for v in m.values())


def test_importance_weight_moments_match_a_direct_computation():
    rollout = torch.tensor([[-1.0, -2.0, -0.5, -3.0], [-0.1, -4.0, -1.5, -2.5]])
    d = torch.tensor([[0.3, -0.7, 3.0, 5.0], [-1.2, 0.0, 0.5, -2.0]])  # train - rollout
    mask = torch.tensor([[True, True, True, False], [True, True, True, True]])
    m = mismatch_metrics(rollout, rollout + d, mask)

    weights = d[mask].exp()  # the masked token is left out
    torch.testing.assert_close(m["mismatch/is_weight_mean"], weights.mean())
    torch.testing.assert_close(m["mismatch/is_weight_sq_mean"], weights.square().mean())
    # Effective sample size as a fraction of the tokens: one of the seven carries most of the weight.
    ess = m["mismatch/is_weight_mean"] ** 2 / m["mismatch/is_weight_sq_mean"]
    assert 1 / 7 < ess.item() < 2 / 7

    # The loss's clamp: a NaN log-ratio weighs 1 and the log-ratio stops at 30.
    m = mismatch_metrics(torch.zeros(1, 2), torch.tensor([[float("nan"), 40.0]]), torch.ones(1, 2, dtype=torch.bool))
    torch.testing.assert_close(m["mismatch/is_weight_mean"], (1 + torch.tensor(30.0).exp()) / 2)
    torch.testing.assert_close(m["mismatch/is_weight_sq_mean"], (1 + torch.tensor(60.0).exp()) / 2)
