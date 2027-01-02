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

"""Pluggable advantage estimators.

An estimator turns per-rollout rewards (already clipped, deduped, and grouped by
prompt) into per-token advantages and returns, one tensor per experience:

    estimator(rewards, groups, ctx) -> (advantages, returns)
        rewards     (R,) tensor          one clipped scalar reward per rollout
        groups      list[list[int]]      rollout rows sharing a prompt (the GRPO group)
        ctx         AdvantageContext     sample/mask/kl/gamma tensors + flags
        advantages  list[(B, L) tensor]  per experience, ready for the policy loss
        returns     list[(B, L) tensor]  per experience (advantages before whitening; gae: the value target)

Estimators call the helpers `broadcast_advantages` (scalar advantage -> token-level
`advantage * action_mask`) and `normalize_advantages` (cross-batch whitening), both
operating on plain tensors — estimators never see `Experience`. The outcome-reward
estimators broadcast flat; `reinforce` is REINFORCE++ (per-token KL reward +
discounted cumulative returns). The trainer clips rewards, builds the context, and
assembles the results back onto the experiences. An estimator that does not whiten
returns a clone of its returns as the advantages, so that the two are separate tensors.

Register a custom estimator without editing this file::

    @register_advantage_estimator("my_estimator")
    def my_estimator(rewards, groups, ctx):
        adv = rewards.clone()
        for group in groups:
            adv[group] = rewards[group] - rewards[group].median()
        returns = broadcast_advantages(adv, ctx)
        return normalize_advantages(returns, ctx), returns
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import torch


@dataclass
class AdvantageContext:
    """Small tensor/scalar inputs an estimator needs (never the `Experience` objects)."""

    sample_to_rollout: torch.Tensor  # (S,) maps each concat-order sample to its rollout row
    exp_len: List[int]  # samples per experience (to re-split per-sample tensors)
    action_masks: List[torch.Tensor]  # per experience (B, L)
    kl_coef: float  # per-token KL reward coefficient (REINFORCE++ / GAE)
    gamma: float  # discount factor (REINFORCE++ / GAE)
    lam: float | str  # GAE lambda (PPO); 1.0 = Monte-Carlo return minus the value baseline; or "length_adaptive"
    kls: List[torch.Tensor]  # per experience (B, L) per-token KL
    length_adaptive_alpha: float | None = None  # alpha of lam = "length_adaptive"
    values: List[torch.Tensor] | None = None  # per experience (B, L) critic V(s) at collection (PPO/gae)
    no_whiten: bool = False  # skip whitening entirely: raw returns (no mean-center, no std)


Estimator = Callable[
    [torch.Tensor, List[List[int]], "AdvantageContext"],
    Tuple[List[torch.Tensor], List[torch.Tensor]],
]

ADVANTAGE_ESTIMATORS: Dict[str, Estimator] = {}


def register_advantage_estimator(name: str) -> Callable[[Estimator], Estimator]:
    """Register an estimator under `name`."""

    def decorator(fn: Estimator) -> Estimator:
        if name in ADVANTAGE_ESTIMATORS and ADVANTAGE_ESTIMATORS[name] is not fn:
            raise ValueError(f"Advantage estimator '{name}' is already registered")
        ADVANTAGE_ESTIMATORS[name] = fn
        return fn

    return decorator


def get_advantage_estimator(name: str) -> Estimator:
    if name not in ADVANTAGE_ESTIMATORS:
        raise ValueError(f"Unknown advantage estimator '{name}'. Registered: {sorted(ADVANTAGE_ESTIMATORS)}")
    return ADVANTAGE_ESTIMATORS[name]


# ──────────────── tensor helpers (no Experience; the trainer assembles those) ────────────────


def broadcast_advantages(rollout_advantages: torch.Tensor, ctx: AdvantageContext) -> List[torch.Tensor]:
    """Broadcast each rollout's scalar advantage onto its response tokens (`advantage * action_mask`)."""
    sample_advantages = rollout_advantages[ctx.sample_to_rollout].split(ctx.exp_len)
    return [adv.unsqueeze(-1) * mask for adv, mask in zip(sample_advantages, ctx.action_masks)]


def normalize_advantages(advantages: List[torch.Tensor], ctx: AdvantageContext) -> List[torch.Tensor]:
    """Whiten per-experience (B, L) advantages across the batch (action-mask-weighted statistics)."""
    if ctx.no_whiten:  # raw returns as advantages — no batch mean/std coupling (single-rollout / async)
        return advantages
    flat_adv = torch.cat([a.flatten() for a in advantages], dim=0).float()
    flat_mask = torch.cat([m.flatten() for m in ctx.action_masks], dim=0)
    num_actions = flat_mask.sum()
    if num_actions == 0:
        # No action tokens anywhere in the batch -> nothing to whiten. Return zeros
        # rather than a 0/0 NaN mean (mirrors agg_loss's denom==0 guard).
        return [torch.zeros_like(a) for a in advantages]

    mean = (flat_adv * flat_mask).sum() / num_actions
    rstd = (((flat_adv - mean).pow(2) * flat_mask).sum() / num_actions).clamp(min=1e-8).rsqrt()
    return [(a - mean) * rstd for a in advantages]


# Estimators that score each sample independently: in multi-turn rollouts that split one
# trajectory into several samples they must NOT merge (see compute_advantages_and_returns).
# Every other name, a registered custom estimator included, gets the rollout-reward merge
# (one reward per rollout, grouped by prompt), so a baseline counts each rollout once.
PER_SAMPLE_ADVANTAGE_ESTIMATORS = frozenset({"reinforce", "gae", "on_policy_distill"})


# ──────────────────────────────── estimators ────────────────────────────────


@register_advantage_estimator("reinforce")
def reinforce(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """REINFORCE++ (https://arxiv.org/abs/2501.03262): no group baseline.

    Each rollout's clipped scalar reward is placed on its last response token, a per-token KL
    penalty (-kl_coef * kl) is added, and discounted cumulative returns are accumulated. The
    resulting advantages are whitened across the batch.
    """
    sample_rewards = rewards[ctx.sample_to_rollout].split(ctx.exp_len)
    returns = []
    for reward, mask, kl in zip(sample_rewards, ctx.action_masks, ctx.kls):
        token_reward = (-ctx.kl_coef * kl).float()  # (B, L) per-token KL penalty
        has_action = mask.bool().any(dim=1)
        last = mask.size(1) - 1 - mask.long().fliplr().argmax(dim=1, keepdim=True)  # last action token
        if has_action.any():
            token_reward[has_action] = token_reward[has_action].scatter_add(
                1, last[has_action], reward[has_action, None].to(token_reward.dtype)
            )
        token_reward = token_reward * mask

        # discounted reverse-cumulative returns: G_t = r_t + gamma * G_{t+1}
        if ctx.gamma == 1.0:
            seq_returns = token_reward.flip(1).cumsum(1).flip(1)
        else:
            seq_returns = torch.zeros_like(token_reward)
            running = torch.zeros(token_reward.size(0), device=token_reward.device)
            for t in reversed(range(token_reward.size(1))):
                running = token_reward[:, t] + ctx.gamma * running
                seq_returns[:, t] = running
        returns.append(seq_returns)

    return normalize_advantages(returns, ctx), returns


@register_advantage_estimator("on_policy_distill")
def on_policy_distill(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """On-policy distillation (slime / Thinking Machines): the dense per-token training
    signal is the *reverse* KL to a frozen teacher, which here is just the reference model.

    With ``--algo.kl.estimator k1`` each ``ctx.kls`` entry is the per-token ``log pi_student -
    log pi_teacher``, so the advantage is ``-kl_coef * kl = kl_coef * (log pi_teacher -
    log pi_student)`` — the negative per-token reverse KL. No scalar task reward, no group
    baseline, no whitening, discount 0 (immediate per-token term only). The policy loss then
    gives the standard policy-gradient estimator of the reverse-KL gradient, so the student is
    pulled onto the teacher on its *own* on-policy samples. Point the teacher at a (bigger)
    checkpoint with ``--ref.model_name_or_path`` and set the strength with ``--algo.kl.init_coef``;
    keep ``--algo.kl.use_loss`` off so the KL flows through the advantage, not a separate loss term.
    """
    returns = [(-ctx.kl_coef * kl) * mask for kl, mask in zip(ctx.kls, ctx.action_masks)]
    return [ret.clone() for ret in returns], returns


@register_advantage_estimator("reinforce_baseline")
def reinforce_baseline(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Group-mean baseline; advantages whitened across the batch."""
    advantages = rewards.clone()
    for group in groups:
        advantages[group] = rewards[group] - rewards[group].mean()
    returns = broadcast_advantages(advantages, ctx)
    return normalize_advantages(returns, ctx), returns


@register_advantage_estimator("flash_reinforce")
def flash_reinforce(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """FlashREINFORCE: A_i = R_i - mean(R) over the WHOLE rollout batch (the n=1 regime
    has no prompt group to average), no whitening. For binary rewards this balances the
    positive and negative gradient mass; a batch with a single outcome class is a no-op step.
    """
    advantages = rewards - rewards.mean()
    returns = broadcast_advantages(advantages, ctx)
    return [ret.clone() for ret in returns], returns


@register_advantage_estimator("dr_grpo")
def dr_grpo(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Dr.GRPO (https://arxiv.org/abs/2503.20783): group-mean baseline, no std, no whitening."""
    advantages = rewards.clone()
    for group in groups:
        advantages[group] = rewards[group] - rewards[group].mean()
    returns = broadcast_advantages(advantages, ctx)
    return [ret.clone() for ret in returns], returns


@register_advantage_estimator("grpo")
def grpo(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """GRPO group-normalized advantage: (r - mean) / (std + eps)."""
    advantages = rewards.clone()
    for group in groups:
        group_rewards = rewards[group]
        # Equal rewards carry no signal, so they get 0 directly. Normalizing them would divide float32 rounding
        # error by itself: eight 0.1 rewards have a mean an ulp off and a ~1e-8 std (above eps), so each gets -0.83.
        if (group_rewards == group_rewards[0]).all():
            advantages[group] = 0.0
        else:
            advantages[group] = (group_rewards - group_rewards.mean()) / (group_rewards.std() + 1e-9)
    returns = broadcast_advantages(advantages, ctx)
    return [ret.clone() for ret in returns], returns


@register_advantage_estimator("rloo")
def rloo(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Leave-one-out baseline (RLOO, https://arxiv.org/abs/2402.14740).

    Each rollout's baseline is the mean of the *other* rollouts in its group: `(sum - r) / (n - 1)`.
    """
    advantages = rewards.clone()
    for group in groups:
        group_rewards = rewards[group]
        if len(group) > 1:
            advantages[group] = group_rewards - (group_rewards.sum() - group_rewards) / (len(group) - 1)
        # singleton group: no leave-one-out baseline exists, so the advantage stays the raw
        # reward (REINFORCE without baseline) — intentional, not zeroed.
    returns = broadcast_advantages(advantages, ctx)
    return [ret.clone() for ret in returns], returns


@register_advantage_estimator("gae")
def gae(
    rewards: torch.Tensor, groups: List[List[int]], ctx: AdvantageContext
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """PPO advantage with a learned value baseline (GAE).

    The per-token reward mirrors ``reinforce`` — ``-kl_coef * kl`` on every step,
    plus the clipped outcome reward on the last action token — and the advantages
    and returns follow the standard GAE recursion::

        delta_t = r_t + gamma * V(s_{t+1}) - V(s_t)
        A_t     = delta_t + gamma * lam * A_{t+1}        (V(s_{T+1}) = 0)
        ret_t   = A_t + V(s_t)                            (value-regression target)

    ``ctx.values`` holds the critic's collection-time V(s), one (B, L) tensor per
    experience. Masked positions (right-padding and multi-turn observation/tool
    tokens) are made *transparent* to the recursion: the bootstrap value
    ``V(s_{t+1})`` and the running GAE are carried across them, so the last action
    token before an interior gap bootstraps off the next action token's value rather
    than a spurious terminal ``V = 0``, and a masked token contributes no TD error of
    its own. This masked-GAE treatment is required for correct multi-turn advantages
    whenever ``lam < 1``. At the
    default ``lam = 1`` it reduces to ``A_t = G_t - V(s_t)`` with ``G_t`` the
    discounted return (interior values cancel by telescoping, so carry-vs-terminal is
    invisible there).

    Length-adaptive GAE (``ctx.lam == "length_adaptive"``, VAPO https://arxiv.org/abs/2504.05118):
    each sample gets ``lam = max(0, 1 - 1 / (alpha * H))``, ``H`` its action-token count.
    A fixed ``lam < 1`` leaves the outcome reward a weight of ``lam ** H`` at the first token,
    which vanishes for long responses; this keeps it near ``exp(-1 / alpha)`` at any length.
    The value target is then decoupled and uses ``lam = 1``, the Monte-Carlo return.

    Advantages are then batch-whitened (mean/std over action tokens, unless ``no_whiten``).
    Whitening touches only the advantages fed to the policy loss; ``returns = A + V(s)`` is left
    un-whitened so it stays the correct value-regression target for the value loss.
    """
    if ctx.values is None:
        raise ValueError("gae requires AdvantageContext.values (advantage_estimator=gae needs a critic)")
    sample_rewards = rewards[ctx.sample_to_rollout].split(ctx.exp_len)
    advantages, returns = [], []
    for reward, mask, kl, values in zip(sample_rewards, ctx.action_masks, ctx.kls, ctx.values):
        # per-token reward: KL penalty + clipped scalar reward on the last action token
        token_reward = (-ctx.kl_coef * kl).float()  # (B, L)
        has_action = mask.bool().any(dim=1)
        last = mask.size(1) - 1 - mask.long().fliplr().argmax(dim=1, keepdim=True)  # last action token
        if has_action.any():
            token_reward[has_action] = token_reward[has_action].scatter_add(
                1, last[has_action], reward[has_action, None].to(token_reward.dtype)
            )
        token_reward = token_reward * mask

        if ctx.gamma == 1.0 and ctx.lam == 1.0:
            # The critic values telescope, leaving the undiscounted reward-to-go.
            seq_returns = token_reward.flip(1).cumsum(1).flip(1)
            advantages.append((seq_returns - values) * mask)
            returns.append(seq_returns * mask)
            continue

        # Zero V(s) off the action span: the value target below (returns = A + V) then carries no
        # critic output there, and the recursion carries the next action token's value across it.
        values = values * mask

        # A_t = (r_t + gamma * V_{t+1} - V_t) + gamma * lam * A_{t+1}, run twice side by side, each
        # row with its own lambda: row 0 gives the policy's advantage, row 1 the value target.
        m = mask.float()
        if ctx.lam == "length_adaptive":
            horizon = m.sum(dim=1).clamp(min=1)  # H: the sample's action tokens
            policy_lam = (1 - 1 / (ctx.length_adaptive_alpha * horizon)).clamp(min=0)
            lam = torch.stack([policy_lam, torch.ones_like(policy_lam)])  # decoupled: Monte-Carlo value target
        else:
            lam = torch.full((2, token_reward.size(0)), ctx.lam, device=token_reward.device)
        adv = torch.zeros(2, *token_reward.shape, device=token_reward.device)
        running = torch.zeros_like(lam)
        next_value = torch.zeros(token_reward.size(0), device=token_reward.device)  # V(s_{T+1}) = 0
        reward_steps = token_reward.unbind(1)
        value_steps = values.unbind(1)
        mask_steps = m.unbind(1)
        inverse_mask_steps = (1 - m).unbind(1)
        for t in reversed(range(token_reward.size(1))):
            delta = reward_steps[t] + ctx.gamma * next_value - value_steps[t]
            running_t = delta + ctx.gamma * lam * running
            next_value = value_steps[t] + inverse_mask_steps[t] * next_value
            running = running_t * mask_steps[t] + inverse_mask_steps[t] * running
            adv[..., t] = running
        advantages.append(adv[0] * mask)
        returns.append((adv[1] + values) * mask)  # value-regression target: returns = A + V(s)
    # Whitening moves the off-action positions away from 0: mask them again.
    advantages = [a * m for a, m in zip(normalize_advantages(advantages, ctx), ctx.action_masks)]
    return advantages, returns
