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

"""CPU checks of FIPO against the paper's suffix sum and Molt's PPO objective."""

import importlib.util
import math
import sys
from pathlib import Path
from textwrap import dedent
from unittest.mock import Mock

import pytest
import torch

from molt.cli import train_rl_ray
from molt.models import FIPOConfig, PolicyLoss, compute_discounted_future_kl, compute_fipo_influence
from molt.models.loss import fipo_policy_loss, ppo_policy_loss
from molt.models.score_centering import score_centering_correction
from molt.models.utils import LOG_RATIO_LIMIT, masked_mean
from molt.trainer.algorithm import Experience

DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
METRICS = {"fipo_future_kl", "fipo_influence_weight", "fipo_clipfrac", "fipo_safety_triggered_ratio"}


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 16, 64, 128, 256])
@pytest.mark.parametrize("gamma", [None, 0.0, 0.73, 1.0])
def test_scan_matches_full_triangular_sum(chunk_size, gamma):
    torch.manual_seed(13)
    x = torch.randn(5, 267, dtype=torch.float64)
    positions = torch.arange(x.size(1))
    active = (torch.rand(5, 534) > 0.5)[:, ::2]
    active[0] = True
    active[1] = positions % 29 == 0
    active[2] = positions % 11 < 5
    active[3] = False
    participating = torch.rand_like(x) > 0.25
    participating[0] = True
    values = x.masked_fill(~(active & participating), 0)
    distance = positions[None, :] - positions[:, None]
    discount = 2 ** (-1 / 32) if gamma is None else gamma
    matrix = (discount ** distance.clamp_min(0).double()).triu()
    expected = (values @ matrix.T).masked_fill(~active, 0)
    actual = compute_discounted_future_kl(x, active, participating, gamma=gamma, chunk_size=chunk_size)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    if gamma == 0:
        assert torch.equal(actual, values)
    if gamma == 1:
        assert torch.equal(actual, values.flip(1).cumsum(1).flip(1).masked_fill(~active, 0))


def test_masked_observations_preserve_distance_and_subnormal_half_life_keeps_diagonal():
    x = torch.tensor([[1.0, torch.nan, 8.0, 4.0]])
    active = torch.tensor([[1, 0, 1, 1]])
    participating = torch.tensor([[1, 1, 0, 1]])
    future = compute_discounted_future_kl(x, active, participating, gamma=0.5, chunk_size=2)
    assert torch.equal(future, torch.tensor([[1.5, 0.0, 2.0, 4.0]]))
    instant = compute_discounted_future_kl(x, active, participating, decay_rate=5e-324)
    assert torch.equal(instant, torch.tensor([[1.0, 0.0, 0.0, 4.0]]))
    assert torch.equal(compute_discounted_future_kl(x[:, :1]), x[:, :1])


def test_positive_gamma_underflow_preserves_exact_fp32_diagonal():
    gamma = FIPOConfig(decay_rate=1e-3).effective_gamma
    assert gamma == 2.0**-1000 > 0 and torch.tensor(gamma, dtype=torch.float32) == 0
    basis = torch.eye(5, dtype=torch.float32)
    future = compute_discounted_future_kl(basis, decay_rate=1e-3, chunk_size=2)
    assert torch.isfinite(future).all()
    assert torch.equal(future, basis)


@pytest.mark.parametrize("length", [4096, 8192])
def test_long_scan_matches_recurrence(length):
    torch.manual_seed(length)
    x = torch.randn(2, length, dtype=torch.float64)
    active = torch.rand_like(x) > 0.3
    expected = torch.zeros_like(x)
    carry = 0
    for t in reversed(range(length)):
        carry = x[:, t] * active[:, t] + 2 ** (-1 / 32) * carry
        expected[:, t] = active[:, t] * carry
    torch.testing.assert_close(compute_discounted_future_kl(x, active), expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("container", [list, tuple, torch.tensor])
@pytest.mark.parametrize("lengths", [[0, 5, 0, 3], [1, 1, 1], [7, 2, 6]])
@pytest.mark.parametrize("gamma", [0.0, 0.75, 1.0])
def test_packed_scan_matches_padded_rows_and_isolates_segments(container, lengths, gamma):
    torch.manual_seed(3)
    rows = torch.randn(len(lengths), max(lengths), dtype=torch.float64)
    valid = torch.arange(rows.size(1)) < torch.tensor(lengths)[:, None]
    active = valid & (torch.arange(rows.size(1)) % 3 != 1)
    x, mask = rows[valid][None], active[valid][None]
    kwargs = dict(gamma=gamma, chunk_size=2, packed_seq_lens=container(lengths))
    actual = compute_discounted_future_kl(x, mask, **kwargs)
    expected = compute_discounted_future_kl(rows, active, gamma=gamma, chunk_size=2)
    assert torch.equal(actual, expected[valid][None])
    boundary = sum(lengths[:-1])
    x[:, boundary:] += 1e15
    changed = compute_discounted_future_kl(x, mask, **kwargs)
    assert torch.equal(actual[:, :boundary], changed[:, :boundary])
    assert not torch.equal(actual[:, boundary:], changed[:, boundary:])


def test_packed_policy_loss_resets_future_kl():
    logp = torch.tensor([[0.0, 0.0, 0.1, 0.05]], requires_grad=True)
    fn = PolicyLoss(loss_mode="fipo")
    mask = torch.ones_like(logp, dtype=torch.bool)
    packed = fn(logp, torch.zeros_like(logp), torch.ones_like(logp), packed_seq_lens=[2, 2])
    metrics = fn.last_fipo_metrics
    rows = logp.view(2, 2)
    dense = fn(rows, torch.zeros_like(rows), torch.ones_like(rows), mask.view(2, 2))
    assert metrics is not fn.last_fipo_metrics
    torch.testing.assert_close(metrics, fn.last_fipo_metrics)
    torch.testing.assert_close(packed, dense)
    assert torch.equal(torch.autograd.grad(packed[0], logp)[0][:, :2], torch.full((1, 2), -0.25))


@pytest.mark.parametrize(
    "lengths",
    [
        [1, 1],
        [-1, 4],
        [True, 2],
        [1.0, 2],
        ["3"],
        3,
        [],
        "3",
        torch.tensor(3),
        torch.tensor([[3]]),
        torch.tensor([3.0]),
        torch.tensor([True, True, True]),
    ],
)
def test_invalid_packed_lengths(lengths):
    with pytest.raises(ValueError, match="packed_seq_lens"):
        compute_discounted_future_kl(torch.ones(1, 3), packed_seq_lens=lengths)


@pytest.mark.parametrize("mode", ["k1", "k2", "k3"])
def test_analytic_influence_and_nonfinite_inputs(mode):
    d = torch.tensor([[0.25, -0.4, 0.1]], dtype=torch.float64, requires_grad=True)
    cfg = FIPOConfig(kl_mode=mode, gamma=0.5, alpha=1.5, clip_low=None, clip_high=None)
    weight, metrics = compute_fipo_influence(d, d.exp(), torch.ones_like(d), cfg)
    delta = {"k1": d, "k2": d.square() / 2, "k3": torch.expm1(-d) + d}[mode]
    a, b, c = delta.unbind(1)
    expected = torch.stack([a + b / 2 + c / 4, b + c / 2, c], 1)
    torch.testing.assert_close(weight, (expected * 1.5).exp())
    torch.testing.assert_close(metrics["fipo_future_kl"], expected.mean())
    torch.testing.assert_close(metrics["fipo_influence_weight"], weight.mean())
    assert not weight.requires_grad
    assert set(metrics) == METRICS
    assert all(v.ndim == 0 and v.device == d.device and not v.requires_grad for v in metrics.values())

    dirty = torch.tensor([[torch.nan, torch.inf, -torch.inf] * 2])
    active = torch.tensor([[1, 1, 1, 0, 0, 0]])
    clean = torch.tensor([[0.0, LOG_RATIO_LIMIT, -LOG_RATIO_LIMIT] * 2])
    actual = compute_fipo_influence(dirty, dirty, dirty, cfg, action_mask=active)
    reference = compute_fipo_influence(clean, clean.exp(), torch.zeros_like(clean), cfg, action_mask=active)
    torch.testing.assert_close(actual, reference)
    assert torch.isfinite(actual[0]).all() and all(torch.isfinite(v) for v in actual[1].values())


@pytest.mark.parametrize("threshold", [2.0, None])
def test_safety_is_strict_and_only_applies_to_negative_advantages(threshold):
    ratio = torch.tensor([[3.0, 3.0, 2.0, 3.0, 3.0, 0.024]])
    adv = torch.tensor([[-1.0, 1.0, -1.0, 0.0, -1.0, 1.0]])
    cfg = FIPOConfig(gamma=1, clip_low=0.5, safety_threshold=threshold)
    weight, metrics = compute_fipo_influence(ratio.log(), ratio, adv, cfg)
    # The last ratio suppresses the suffix at positions 2 through 5.
    expected = torch.tensor([[1.2, 1.2, 0.5, 0.5, 0.5, 0.5]])
    if threshold is not None:
        expected[0, 0], expected[0, 4] = 1.0, 0.8
    torch.testing.assert_close(weight, expected)
    assert metrics["fipo_safety_triggered_ratio"].item() == pytest.approx(2 / 6 if threshold else 0)
    assert metrics["fipo_clipfrac"] == 1


@pytest.mark.parametrize("exclude", [True, False])
def test_dual_clip_excludes_contributions_but_keeps_outputs(exclude):
    ratio = torch.tensor([[1.0, 4.0, 2.0]])
    adv = torch.tensor([[1.0, -1.0, 1.0]])
    cfg = FIPOConfig(gamma=1, dual_clip_participation_mask=exclude, clip_high=None, safety_threshold=None)
    weight, _ = compute_fipo_influence(ratio.log(), ratio, adv, cfg, dual_clip=2)
    expected = torch.tensor([[2.0, 2.0, 2.0]]) if exclude else torch.tensor([[8.0, 8.0, 2.0]])
    torch.testing.assert_close(weight, expected)
    logp = ratio.log().requires_grad_()
    fn = PolicyLoss(loss_mode="fipo", dual_clip=2, fipo_config=cfg)
    loss, *_ = fn(logp, torch.zeros_like(logp), adv, torch.ones_like(adv))
    torch.testing.assert_close(loss, (expected * torch.tensor([[-1.0, 2.0, -1.2]])).mean())
    loss.backward()
    assert logp.grad[0, 1] == 0


@pytest.mark.parametrize("dtype", DTYPES)
def test_unbounded_weight_has_exponent_headroom_under_autocast(dtype):
    x = torch.full((1, 8), 30.0, dtype=dtype)
    cfg = FIPOConfig(max_future_kl=100, clip_low=None, clip_high=None)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        future = compute_discounted_future_kl(x)
        weight, metrics = compute_fipo_influence(x, x.exp(), x, cfg)
    assert future.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    assert weight.dtype == dtype and torch.isfinite(weight).all()
    assert torch.isfinite(weight.square()).all()
    assert weight[0, 0].item() == pytest.approx(min(math.exp(100), math.sqrt(torch.finfo(dtype).max)), rel=0.004)
    assert metrics["fipo_clipfrac"] == 0
    assert all(torch.isfinite(v) for v in metrics.values())


def test_fp16_explicit_ceiling_uses_compute_precision():
    x = torch.tensor([[7.0, 20.0]], dtype=torch.float16)
    cfg = FIPOConfig(gamma=0, clip_high=1e6)
    weight, metrics = compute_fipo_influence(x, x.exp(), x, cfg)
    assert weight[0, 0] == x[0, 0].exp()
    assert weight[0, 1] == torch.finfo(x.dtype).max
    assert metrics["fipo_clipfrac"] == 0.5


def test_fp16_oversized_lower_bound_saturates_at_finite_max():
    x = torch.zeros(1, 2, dtype=torch.float16)
    cfg = FIPOConfig(clip_low=1e40, clip_high=None)
    weight, metrics = compute_fipo_influence(x, x.exp(), x, cfg, action_mask=torch.tensor([[1, 0]]))
    assert weight.dtype == x.dtype and torch.isfinite(weight).all()
    assert weight.tolist() == [[torch.finfo(x.dtype).max, 1.0]]
    assert metrics["fipo_clipfrac"] == 1


@pytest.mark.parametrize("dtype", DTYPES)
def test_nonfinite_policy_inputs_and_unclipped_extremes(dtype):
    logp = torch.tensor(
        [[torch.nan, torch.inf, -torch.inf, 40.0, 40.0, 40.0, 40.0, torch.nan]], dtype=dtype, requires_grad=True
    )
    adv = torch.tensor([[1.0, torch.inf, -torch.inf, -1.0, 0.0, 1.0, 1.0, torch.nan]], dtype=dtype)
    mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
    cfg = FIPOConfig(max_future_kl=100, clip_low=None, clip_high=None, safety_threshold=None)
    fn = PolicyLoss(loss_mode="fipo", fipo_config=cfg)
    loss, reported, clip, kl, *_ = fn(logp, torch.zeros_like(logp), adv, mask)
    assert all(torch.isfinite(v) for v in (loss, reported, clip, kl, *fn.last_fipo_metrics.values()))
    loss.backward()
    assert torch.isfinite(logp.grad).all()


@pytest.mark.parametrize("shape", [(0, 4), (3, 0), (2, 5)])
def test_empty_action_set_has_zero_metrics_and_zero_gradients(shape):
    x = torch.full(shape, torch.nan, requires_grad=True)
    mask = torch.zeros(shape, dtype=torch.bool)
    weight, metrics = compute_fipo_influence(x, x, x, FIPOConfig(), action_mask=mask)
    assert torch.equal(weight, torch.ones_like(x))
    assert all(v.item() == 0 for v in metrics.values())
    loss, reported, clip, kl, *_ = PolicyLoss(loss_mode="fipo")(x, x.detach(), x.detach(), mask)
    assert loss.item() == reported.item() == clip.item() == kl.item() == 0
    loss.backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("dual_clip", [None, 2.0])
@pytest.mark.parametrize("on_policy", [False, True])
def test_unit_influence_recovers_ppo_exactly(dual_clip, on_policy):
    torch.manual_seed(9)
    logp = torch.randn(4, 11, requires_grad=True)
    old = logp.detach() if on_policy else torch.randn_like(logp)
    adv, mask = torch.randn_like(logp), torch.rand_like(logp) > 0.2
    cfg = FIPOConfig(alpha=1.0 if on_policy else 0.0)
    fn = PolicyLoss(loss_mode="fipo", dual_clip=dual_clip, fipo_config=cfg)
    actual = fn(logp, old, adv, mask)
    expected = PolicyLoss(dual_clip=dual_clip)(logp, old, adv, mask)
    assert len(actual) == 6
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert torch.equal(torch.autograd.grad(actual[0], logp)[0], torch.autograd.grad(expected[0], logp)[0])
    assert fn.last_fipo_metrics["fipo_influence_weight"] == 1
    if on_policy:
        assert fn.last_fipo_metrics["fipo_future_kl"] == 0


@pytest.mark.parametrize("dual_clip", [None, 2.0])
@pytest.mark.parametrize("correct", [False, True])
@pytest.mark.parametrize("center", [False, True])
def test_disabled_matches_plain_ppo_with_corrections(dual_clip, correct, center, monkeypatch):
    monkeypatch.setattr("molt.models.loss.compute_fipo_influence", Mock(side_effect=AssertionError))
    fn = PolicyLoss(
        loss_mode="ppo",
        dual_clip=dual_clip,
        score_centering=center,
        is_correction_level="token" if correct else "off",
        is_correction_threshold=[0.5, 2.0],
    )
    for seed in range(3):
        torch.manual_seed(seed)
        logp = torch.randn(3, 9, requires_grad=True)
        old, rollout = torch.randn_like(logp), torch.randn_like(logp)
        mask = torch.rand_like(logp) > 0.25
        adv = torch.randn_like(logp)
        head = torch.randn(3, 9, 4).log_softmax(-1)
        sampler = torch.randn_like(head).log_softmax(-1)
        output = fn(logp, old, adv, mask, rollout, top_log_probs=head, rollout_top_log_probs=sampler)
        assert fn.last_fipo_metrics is None
        d = (logp - old).masked_fill(~mask, 0)
        tokens, clip = ppo_policy_loss(
            d.exp(), adv, logp, mask, clip_eps_low=0.2, clip_eps_high=0.2, dual_clip=dual_clip
        )
        vllm_kl = filtered = None
        if correct:
            ratio = (old - rollout).exp()
            keep = (ratio >= 0.5) & (ratio <= 2)
            tokens = tokens * ratio.masked_fill(~keep, 0)
            filtered = masked_mean((~keep).float(), mask)
            vllm_kl = masked_mean(rollout - old, mask)
        if center:
            tokens = tokens + adv * score_centering_correction(
                head, sampler, mode="mask" if correct else "none", low=0.5, high=2.0
            )
        loss = masked_mean(tokens, mask)
        expected = (loss, loss.detach(), clip, masked_mean(-d.detach(), mask), vllm_kl, filtered)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        assert torch.equal(torch.autograd.grad(output[0], logp)[0], torch.autograd.grad(loss, logp)[0])


@pytest.mark.parametrize("aggregation", ["token-mean", "seq-mean-token-mean", "prompt-mean-token-mean"])
@pytest.mark.parametrize("level", ["token", "seq", "geo"])
def test_weighted_ppo_matches_full_dp_loss_and_gradients(aggregation, level):
    logp = torch.tensor([[0.02, 0.03, -0.05], [0.1, 0.0, 0.0]], requires_grad=True)
    old = torch.zeros_like(logp)
    adv = torch.tensor([[1.0, 2.0, -0.5], [-2.0, 0.0, 0.0]])
    mask = adv != 0
    args = dict(loss_agg_mode=aggregation, is_correction_level=level, is_correction_threshold=[0.5, 2.0])
    batch = dict(
        rollout_log_probs=torch.tensor([[-0.1, -0.2, 0.1], [-1.0, 0.0, 0.0]]),
        dp_size=2,
        batch_num_tokens=12,
        global_batch_size=4,
        prompt_token_counts=torch.tensor([7, 3]),
    )
    cfg = FIPOConfig(gamma=0.5, clip_low=None)
    fn = PolicyLoss(loss_mode="fipo", fipo_config=cfg, **args)
    actual = fn(logp, old, adv, mask, **batch)
    # Frozen weights from the two independent suffixes keep the PPO gradient local.
    weights = torch.tensor([[0.0225, 0.005, -0.05], [0.1, 0.0, 0.0]]).exp()
    expected = PolicyLoss(**args)(logp, old, adv * weights, mask, **batch)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(torch.autograd.grad(actual[0], logp), torch.autograd.grad(expected[0], logp))


def test_later_log_ratio_shift_amplifies_only_earlier_gradients_with_geometric_decay():
    gamma, k, shift = 0.5, 3, 0.1
    logp = torch.zeros(2, 6)
    logp[1, k] = shift
    logp.requires_grad_()
    fn = PolicyLoss(loss_mode="fipo", fipo_config=FIPOConfig(gamma=gamma, chunk_size=2))
    loss, *_ = fn(logp, torch.zeros_like(logp), torch.ones_like(logp))
    baseline, perturbed = torch.autograd.grad(loss, logp)[0]

    # Only token k changes its own PPO ratio. Earlier tokens see just the detached influence.
    gain = perturbed[:k] / baseline[:k]
    assert (gain > 1).all()
    torch.testing.assert_close(gain, torch.exp(shift * gamma ** (k - torch.arange(k))))
    assert torch.equal(perturbed[k + 1 :], baseline[k + 1 :])


def test_gradcheck_surrogate_holds_future_signal_fixed():
    logp = torch.tensor([[0.03, 0.05, 0.07]], dtype=torch.float64, requires_grad=True)
    adv = torch.tensor([[1.0, -2.0, 0.5]], dtype=torch.float64)
    mask = torch.ones_like(adv, dtype=torch.bool)
    cfg = FIPOConfig(gamma=0.5)

    # The signal stays fixed for finite differences but carries a unit derivative.
    # Missing stop-gradient would add that derivative to autograd's Jacobian.
    signal = logp.detach().clone()

    def surrogate(x):
        return fipo_policy_loss(
            x.exp(),
            adv,
            x,
            mask,
            policy_log_ratio=signal + (x - x.detach()),
            fipo_config=cfg,
            dual_clip=None,
            clip_eps_low=0.2,
            clip_eps_high=0.2,
        )[0]

    assert torch.autograd.gradcheck(surrogate, (logp,))
    weights, _ = compute_fipo_influence(logp, logp.exp(), adv, cfg)
    assert not weights.requires_grad
    torch.testing.assert_close(torch.autograd.grad(surrogate(logp).sum(), logp)[0], -logp.exp() * adv * weights)


@pytest.mark.parametrize(
    "options",
    [
        dict(loss_mode="gspo"),
        dict(loss_mode="fipo", is_correction_level="seq"),
        dict(is_correction_level="geo"),
        dict(loss_agg_mode="seq-mean-token-mean"),
        dict(loss_agg_mode="prompt-mean-token-mean"),
        dict(token_level_loss=False),
    ],
)
def test_packed_rejects_row_reductions(options):
    x = torch.ones(1, 3)
    with pytest.raises(ValueError, match="packed_seq_lens"):
        PolicyLoss(**options)(x, x, x, x, packed_seq_lens=[1, 2])


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("decay_rate", [0, -1, None]),
        ("gamma", [-0.1, 1.1]),
        ("alpha", [-1, None]),
        ("clip_low", [-1]),
        ("clip_high", [-1]),
        ("safety_threshold", [0, -1]),
        ("safety_min_weight", [-1, 1.1, None]),
        ("max_future_kl", [0, -1, None]),
        ("chunk_size", [0, -1, 1.0]),
    ],
)
def test_numeric_validation(field, invalid):
    for value in [*invalid, True, False, "1", 1j, math.nan, math.inf, -math.inf]:
        with pytest.raises(ValueError, match=field):
            FIPOConfig(**{field: value})
        if field in ("decay_rate", "gamma", "chunk_size"):
            with pytest.raises(ValueError, match=field):
                compute_discounted_future_kl(torch.ones(1, 1), **{field: value})


def test_configuration_and_shape_guards():
    assert FIPOConfig(decay_rate=2).effective_gamma == 2**-0.5
    assert FIPOConfig(gamma=0).effective_gamma == 0
    for invalid in [dict(kl_mode="k4"), dict(kl_mode=[]), dict(dual_clip_participation_mask=1), dict(clip_low=1.3)]:
        with pytest.raises(ValueError):
            FIPOConfig(**invalid)
    with pytest.raises(ValueError, match="only valid"):
        PolicyLoss(loss_mode="ppo", fipo_config=FIPOConfig())
    with pytest.raises(ValueError, match="fipo_config"):
        PolicyLoss(loss_mode="fipo", fipo_config={})
    for mode in ["cispo", "gspo"]:
        with pytest.raises(ValueError, match="dual_clip"):
            PolicyLoss(loss_mode=mode, clip_eps_high=1.2, dual_clip=2)
    x, cfg = torch.ones(2, 3), FIPOConfig()
    for args in [(x[0],), (x, x[:1]), (x, x, x[:, :2])]:
        with pytest.raises(ValueError):
            compute_discounted_future_kl(*args)
    with pytest.raises(ValueError, match="batch"):
        compute_discounted_future_kl(x, packed_seq_lens=[3])
    for args in [(x[0], x[0], x[0], cfg), (x, x[:1], x, cfg), (x, x, x[:1], cfg), (x, x, x, None)]:
        with pytest.raises(ValueError):
            compute_fipo_influence(*args)
    with pytest.raises(ValueError, match="action_mask"):
        compute_fipo_influence(x, x, x, cfg, action_mask=x[:1])
    for dual_clip in [1, 0, True, "2", math.inf, math.nan]:
        with pytest.raises(ValueError, match="dual_clip"):
            compute_fipo_influence(x, x, x, cfg, dual_clip=dual_clip)


def _parse_rl(monkeypatch, *flags):
    """Run the real parser and validation with the Ray entry point replaced."""
    path = Path(train_rl_ray.__file__)
    main = path.read_text(encoding="utf-8").split('if __name__ == "__main__":')[1]
    train = Mock()
    argv = [str(path), "--actor.model_name_or_path", "model", "--vllm.num_engines", "1", "--train.agent_path", "agent"]
    monkeypatch.setattr(sys, "argv", [*argv, *flags])
    exec(compile(dedent(main), str(path), "exec"), dict(vars(train_rl_ray), train=train))
    return train.call_args.args[0]


def test_cli_defaults_overrides_and_validation(monkeypatch, capsys):
    args = _parse_rl(monkeypatch)
    assert args.actor.loss_mode == "ppo"
    assert FIPOConfig.from_namespace(args.actor.fipo) == FIPOConfig.from_namespace(None) == FIPOConfig()
    flags = """--actor.loss_mode fipo --actor.fipo.decay_rate 16 --actor.fipo.gamma 0 --actor.fipo.alpha 2
        --actor.fipo.kl_mode k3 --actor.fipo.clip_low_high none 1.5 --actor.fipo.safety_threshold none
        --actor.fipo.safety_min_weight 0.7 --no-actor.fipo.dual_clip_participation_mask
        --actor.fipo.max_future_kl 10 --actor.fipo.chunk_size 32 --train.force_on_policy"""
    args = _parse_rl(monkeypatch, *flags.split())
    assert "Future-KL is zero" in capsys.readouterr().out
    assert FIPOConfig.from_namespace(args.actor.fipo) == FIPOConfig(
        decay_rate=16,
        gamma=0,
        alpha=2,
        kl_mode="k3",
        clip_low=None,
        clip_high=1.5,
        safety_threshold=None,
        safety_min_weight=0.7,
        dual_clip_participation_mask=False,
        max_future_kl=10,
        chunk_size=32,
    )
    with pytest.raises(ValueError, match="gamma"):
        _parse_rl(monkeypatch, "--actor.loss_mode", "fipo", "--actor.fipo.gamma", "nan")


def test_trainer_reduces_all_fipo_metrics_by_action_count(monkeypatch):
    if importlib.util.find_spec("vllm") is None:
        for name in (
            "vllm",
            "vllm.distributed.weight_transfer.ipc_engine",
            "vllm.distributed.weight_transfer.nccl_engine",
            "vllm.utils.network_utils",
            "molt.trainer.fsdp.refit",
            "molt.trainer.vllm.vllm_engine",
        ):
            monkeypatch.setitem(sys.modules, name, Mock())
        monkeypatch.setitem(sys.modules, "vllm.distributed.weight_transfer", Mock(RayVLLMWeightSyncClient=object))
        # Keep the worker bound to these stubs out of the module cache.
        spec = importlib.util.find_spec("molt.trainer.workers.policy_actor")
        policy_actor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(policy_actor)
    else:
        from molt.trainer.workers import policy_actor

    args = _parse_rl(monkeypatch, "--actor.loss_mode", "fipo", "--actor.fipo.gamma", "0")
    monkeypatch.setattr(policy_actor, "torch_dist_barrier_and_cuda_sync", lambda: None)
    strategy = Mock(args=args, dp_size=2)
    actor = Mock()
    scheduler = Mock()
    scheduler.get_last_lr.return_value = [0.001]
    trainer = policy_actor.PolicyTrainer(strategy, actor, None, scheduler)
    assert trainer.actor_loss_fn.fipo_config == FIPOConfig(gamma=0)
    gathered = []
    strategy.all_gather_object.side_effect = lambda local: gathered.append(local) or gathered
    merged = []
    for ratios, advantages in [([3.0], [-1.0]), ([1.1, 1.1, 1.1], [1.0, 1.0, 1.0])]:
        d = torch.tensor([ratios]).log()
        actor.return_value = {"action_log_probs": d}
        exp = Experience(
            action_log_probs=torch.zeros_like(d),
            action_mask=torch.ones_like(d, dtype=torch.bool),
            advantages=torch.tensor([advantages]),
        )
        status = trainer.training_step(exp, 0, torch.tensor(4), 1, False)
        assert all(status["weights"][k] == "token" for k in METRICS)
        trainer._record_status(status, merged, Mock())
    assert merged[-1]["fipo_future_kl"] == pytest.approx((math.log(3) + 3 * math.log(1.1)) / 4)
    assert merged[-1]["fipo_influence_weight"] == pytest.approx((1 + 3 * 1.1) / 4)
    assert merged[-1]["fipo_clipfrac"] == merged[-1]["fipo_safety_triggered_ratio"] == 0.25


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("seed", range(6))
def test_randomized_finiteness_bounds_and_gradients(dtype, seed):
    torch.manual_seed(seed)
    shape = (1 + seed % 3, 1 + 11 * seed)
    x = torch.randn(shape, dtype=dtype, requires_grad=True)
    old, adv = torch.randn_like(x), torch.randn_like(x)
    mask = torch.rand(shape) > 0.35
    cfg = FIPOConfig(
        kl_mode=("k1", "k2", "k3")[seed % 3],
        gamma=(None, 0, 1, 0.91)[seed % 4],
        chunk_size=1 + seed,
        alpha=0.5 * seed,
        clip_low=0.6,
        clip_high=1.4,
        safety_threshold=2 if seed % 2 else None,
    )
    dual = 2.5 if seed % 2 else None
    d = x - old
    w, metrics = compute_fipo_influence(d, d.exp(), adv, cfg, action_mask=mask, dual_clip=dual)
    assert torch.isfinite(w).all() and ((w >= 0.6) & (w <= 1.4)).all()
    assert (w[~mask] == 1).all()
    assert all(torch.isfinite(v) for v in metrics.values())
    assert 0 <= metrics["fipo_clipfrac"] <= 1 and 0 <= metrics["fipo_safety_triggered_ratio"] <= 1
    loss, *_ = PolicyLoss(loss_mode="fipo", fipo_config=cfg, dual_clip=dual)(x, old, adv, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(x.grad).all() and (x.grad[~mask] == 0).all()
