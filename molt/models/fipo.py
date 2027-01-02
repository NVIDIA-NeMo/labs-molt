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

"""Future-KL Influenced Policy Optimization (https://arxiv.org/abs/2603.19835, Eqs. 4–7)."""

import math
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Dict, Optional, Sequence, Tuple

import torch

from .utils import LOG_RATIO_LIMIT, masked_mean


def _finite_real(name, value):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


@dataclass(frozen=True)
class FIPOConfig:
    """Control the Future-KL signal and its effect on PPO advantages.

    ``kl_mode`` selects the token signal. ``decay_rate`` is its half-life in tokens
    unless ``gamma`` sets the discount directly. ``chunk_size`` sets the scan block
    width. ``dual_clip_participation_mask`` excludes ratios above the dual clip
    from the sum while still assigning those tokens a weight.

    ``max_future_kl`` bounds the sum's magnitude before ``alpha`` scales it.
    ``clip_low`` and ``clip_high`` bound the exponential independently (None disables
    either bound). If the advantage is negative and the ratio exceeds ``safety_threshold``,
    clamp again to [``safety_min_weight``, 1]. A None threshold disables this step.
    """

    decay_rate: float = 32.0
    gamma: Optional[float] = None
    alpha: float = 1.0
    kl_mode: str = "k1"
    clip_low: Optional[float] = 1.0
    clip_high: Optional[float] = 1.2
    safety_threshold: Optional[float] = 2.0
    safety_min_weight: float = 0.8
    dual_clip_participation_mask: bool = True
    max_future_kl: float = 20.0
    chunk_size: int = 128

    def __post_init__(self):
        if _finite_real("decay_rate", self.decay_rate) <= 0:
            raise ValueError("decay_rate must be positive")
        if self.gamma is not None and not 0 <= _finite_real("gamma", self.gamma) <= 1:
            raise ValueError("gamma must be in [0, 1]")
        if _finite_real("alpha", self.alpha) < 0:
            raise ValueError("alpha must be non-negative")
        if not isinstance(self.kl_mode, str) or self.kl_mode not in ("k1", "k2", "k3"):
            raise ValueError("kl_mode must be k1, k2 or k3")
        for name, bound in (("clip_low", self.clip_low), ("clip_high", self.clip_high)):
            if bound is not None and _finite_real(name, bound) < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.clip_low is not None and self.clip_high is not None and self.clip_low > self.clip_high:
            raise ValueError("clip_low must be <= clip_high")
        if self.safety_threshold is not None and _finite_real("safety_threshold", self.safety_threshold) <= 0:
            raise ValueError("safety_threshold must be positive")
        if not 0 <= _finite_real("safety_min_weight", self.safety_min_weight) <= 1:
            raise ValueError("safety_min_weight must be in [0, 1]")
        if not isinstance(self.dual_clip_participation_mask, bool):
            raise ValueError("dual_clip_participation_mask must be a bool")
        if _finite_real("max_future_kl", self.max_future_kl) <= 0:
            raise ValueError("max_future_kl must be positive")
        if isinstance(self.chunk_size, bool) or not isinstance(self.chunk_size, Integral) or self.chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")

    @property
    def effective_gamma(self) -> float:
        return float(self.gamma) if self.gamma is not None else 2.0 ** (-1.0 / self.decay_rate)

    @classmethod
    def from_namespace(cls, ns) -> "FIPOConfig":
        options = vars(ns).copy() if ns is not None else {}
        if "clip_low_high" in options:
            options["clip_low"], options["clip_high"] = options.pop("clip_low_high")
        return cls(**options)


def compute_discounted_future_kl(
    kl_values: torch.Tensor,
    action_mask: Optional[torch.Tensor] = None,
    participation_mask: Optional[torch.Tensor] = None,
    *,
    decay_rate: float = 32.0,
    gamma: Optional[float] = None,
    chunk_size: int = 128,
    packed_seq_lens: Optional[Sequence[int] | torch.Tensor] = None,
) -> torch.Tensor:
    """Compute F[t] = x[t] + gamma * F[t+1] per row, resetting at each packed boundary.

    Both masks zero contributions to x without shortening distances. Only the
    action mask also zeros outputs. The default discount is 2**(-1 / decay_rate).
    """
    if kl_values.ndim != 2:
        raise ValueError("kl_values must be 2D")
    for name, mask in (("action_mask", action_mask), ("participation_mask", participation_mask)):
        if mask is not None and mask.shape != kl_values.shape:
            raise ValueError(f"{name} must match kl_values shape")
    gamma = FIPOConfig(decay_rate=decay_rate, gamma=gamma, chunk_size=chunk_size).effective_gamma
    batch, length = kl_values.shape
    lengths = [length]
    if packed_seq_lens is not None:
        if batch != 1:
            raise ValueError("packed_seq_lens requires batch size 1")
        lengths = packed_seq_lens
        if isinstance(lengths, torch.Tensor):
            if lengths.ndim != 1 or lengths.is_floating_point() or lengths.is_complex() or lengths.dtype == torch.bool:
                raise ValueError("packed_seq_lens must be a 1D integer tensor")
            lengths = lengths.tolist()
        if (
            not isinstance(lengths, Sequence)
            or isinstance(lengths, (str, bytes))
            or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 0 for n in lengths)
        ):
            raise ValueError("packed_seq_lens must contain non-negative integers")
        if sum(lengths) != length:
            raise ValueError("packed_seq_lens must sum to the sequence length")

    dtype = torch.float64 if kl_values.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=kl_values.device.type, enabled=False):
        x = kl_values.to(dtype)
        if action_mask is not None:
            x = torch.where(action_mask > 0, x, 0.0)
        if participation_mask is not None:
            x = torch.where(participation_mask > 0, x, 0.0)
        if not x.numel() or gamma == 0.0:
            return x

        if gamma != 1.0:
            width = min(chunk_size, max(lengths))
            steps = torch.arange(width, device=x.device, dtype=dtype)
            distance = steps[None, :] - steps[:, None]
            # A tiny positive gamma can round to zero in the scan dtype. Keep exp(0) on the diagonal.
            log_gamma = max(math.log(gamma), -torch.finfo(dtype).max)
            decay = torch.exp(log_gamma * distance.clamp_min(0)).triu()
            tail_pow = torch.exp(log_gamma * (width - steps))

        future = torch.empty_like(x)
        offset = 0
        for size in lengths:
            end = offset + size
            if gamma == 1.0:
                future[:, offset:end] = x[:, offset:end].flip(1).cumsum(1).flip(1)
            else:
                # Anchor blocks at the sequence start so right padding never changes
                # the summation order. The next block's first suffix is the entire tail.
                carry = x.new_zeros((batch, 1))
                for start in reversed(range(offset, end, width)):
                    stop = min(start + width, end)
                    n = stop - start
                    block = x[:, start:stop] @ decay[:n, :n].T + carry * tail_pow[-n:]
                    future[:, start:stop] = block
                    carry = block[:, :1]
            offset = end
        return future if action_mask is None else torch.where(action_mask > 0, future, 0.0)


@torch.no_grad()
def compute_fipo_influence(
    policy_log_ratio: torch.Tensor,
    ratio: torch.Tensor,
    advantages: torch.Tensor,
    config: FIPOConfig,
    *,
    action_mask: Optional[torch.Tensor] = None,
    dual_clip: Optional[float] = None,
    packed_seq_lens: Optional[Sequence[int] | torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Return detached advantage weights and action-token means for the trainer.

    For d = log(pi / pi_old), k1, k2 and k3 contribute d, d²/2 and exp(-d) - 1 + d
    respectively. Each action gets clip(exp(alpha * F[t])) for its bounded
    discounted suffix F, followed by the safety clamp. Inactive slots get one.
    """
    if not isinstance(config, FIPOConfig):
        raise ValueError("config must be a FIPOConfig")
    if (
        policy_log_ratio.ndim != 2
        or ratio.shape != policy_log_ratio.shape
        or advantages.shape != policy_log_ratio.shape
    ):
        raise ValueError("policy_log_ratio, ratio and advantages must have matching 2D shapes")
    if action_mask is not None and action_mask.shape != policy_log_ratio.shape:
        raise ValueError("action_mask must match policy_log_ratio shape")
    if dual_clip is not None and _finite_real("dual_clip", dual_clip) <= 1:
        raise ValueError("dual_clip must be > 1")

    out_dtype = policy_log_ratio.dtype if policy_log_ratio.is_floating_point() else torch.float32
    compute_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=policy_log_ratio.device.type, enabled=False):
        log_ratio = policy_log_ratio.to(compute_dtype).nan_to_num().clamp(-LOG_RATIO_LIMIT, LOG_RATIO_LIMIT)
        safe_ratio = ratio.to(compute_dtype).nan_to_num(nan=1.0, neginf=0.0)
        safe_advantages = advantages.to(compute_dtype).nan_to_num(posinf=0.0, neginf=0.0)
        if config.kl_mode == "k1":
            delta = log_ratio
        elif config.kl_mode == "k2":
            delta = 0.5 * log_ratio.square()
        else:
            delta = (-log_ratio).exp() - 1.0 + log_ratio

        active = action_mask > 0 if action_mask is not None else torch.ones_like(delta, dtype=torch.bool)
        participating = active
        if config.dual_clip_participation_mask and dual_clip is not None:
            participating = active & (safe_ratio <= dual_clip)
        future_kl = compute_discounted_future_kl(
            delta,
            active,
            participating,
            decay_rate=config.decay_rate,
            gamma=config.gamma,
            chunk_size=config.chunk_size,
            packed_seq_lens=packed_seq_lens,
        )

        # Leave headroom for products after exponentiation. With an explicit ceiling
        # compare in compute precision before narrowing to the output dtype.
        scaled = config.alpha * future_kl.clamp(-config.max_future_kl, config.max_future_kl)
        compute_safe_log = 0.5 * math.log(torch.finfo(compute_dtype).max)
        out = torch.finfo(out_dtype)
        if config.clip_high is None:
            out_safe_log = 0.5 * math.log(out.max)
            raw_weight = scaled.clamp_max(min(compute_safe_log, out_safe_log)).exp()
            # Rounding exp(log(sqrt(max))) up to the next power of two can
            # overflow a product of two weights (e.g. 256 squared in fp16).
            raw_weight = raw_weight.clamp_max(math.sqrt(out.max) * (1 - out.eps / 2))
            upper = out.max
        else:
            raw_weight = scaled.clamp_max(compute_safe_log).exp()
            upper = min(config.clip_high, out.max)
        lower = None if config.clip_low is None else min(config.clip_low, out.max)
        weight = raw_weight.clamp(min=lower, max=upper)
        clipped = active & (weight != raw_weight)

        safety_triggered = torch.zeros_like(active)
        if config.safety_threshold is not None:
            safety_triggered = active & (safe_advantages < 0) & (safe_ratio > config.safety_threshold)
            weight = torch.where(safety_triggered, weight.clamp(config.safety_min_weight, 1.0), weight)
        weight = torch.where(active, weight, 1.0)
        metrics = {
            "fipo_future_kl": masked_mean(future_kl, active),
            "fipo_influence_weight": masked_mean(weight, active),
            "fipo_clipfrac": masked_mean(clipped.to(compute_dtype), active),
            "fipo_safety_triggered_ratio": masked_mean(safety_triggered.to(compute_dtype), active),
        }
        return weight.to(out_dtype).detach(), metrics
