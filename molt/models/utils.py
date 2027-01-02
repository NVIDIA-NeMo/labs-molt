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
#
# Adapted from OpenRLHF (https://github.com/OpenRLHF/OpenRLHF),
# Copyright (c) OpenRLHF contributors, licensed under the Apache License, Version 2.0.

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.utils.checkpoint
from torch.distributed.tensor import DTensor

# Bound on the log-ratios the losses and metrics exponentiate: exp(30) is still finite in fp32.
LOG_RATIO_LIMIT = 30.0


def resolve_ac_mode(value: Union[bool, str, None]) -> Union[bool, str]:
    """Normalize the gradient_checkpoint CLI value into AutoModel's
    ActivationCheckpointingMode (``bool | "selective"``).

    The flag is ``nargs="?"`` with ``const="full"``: a bare
    ``--…gradient_checkpoint`` -> ``"full"``, or an explicit mode string.
    ``"full"``/``"true"`` -> ``True`` (full-block AC, the value every
    AutoModel MoE/deepep recipe uses), ``"selective"`` -> per-op AC, and
    falsy words -> ``False``. Used by BOTH the MoE path (base.py ->
    DistributedSetup) and the dense/HF path (strategy.py -> FSDP2Config) so they
    never disagree on the AC mode.
    """
    if isinstance(value, str):
        v = value.strip().lower()
        if v == "selective":
            return "selective"
        return v not in ("", "false", "none", "off", "0")
    return bool(value)


def compute_approx_kl(
    log_probs: torch.Tensor,
    log_probs_base: torch.Tensor,
    kl_estimator: str = "k1",
    kl_ref: str = "model",
) -> torch.Tensor:
    """
    Per-token KL estimate from the two log-probs of the sampled token; the comments below write
    p for ``log_probs`` and q for ``log_probs_base``. Schulman blog: http://joschu.net/blog/kl-approx.html

    Args:
        log_probs: Log probabilities of the new distribution.
        log_probs_base: Log probabilities of the base distribution.
        kl_estimator: --algo.kl.estimator -- "k1" the signed log-ratio (unclamped), "k2" half its
            square, "k3" the unbiased non-negative estimator; k2 and k3 are bounded at 10.
        kl_ref: --algo.kl.ref -- "model" (a frozen reference; the policy sampled the tokens) or
            "rollout" (the reference itself sampled them). k3 is unbiased for the KL from the sampler
            to the other side, so its form follows this.
    """

    log_ratio = torch.nan_to_num(
        log_probs.float() - log_probs_base.float(),
        nan=0.0,
        posinf=LOG_RATIO_LIMIT,
        neginf=-LOG_RATIO_LIMIT,
    )

    if kl_estimator == "k1":
        # Signed log-ratio p - q, returned unclamped: the nan_to_num above already
        # bounds true infinities to ±LOG_RATIO_LIMIT, and on-policy distillation consumes this as
        # a dense per-token reward (advantage = -kl_coef * kl) that must not be capped
        # on the most-divergent tokens (matches slime, which never clamps it). Only the
        # non-negative loss-side estimators (k2/k3) get the ±10 bound below.
        return log_ratio

    if kl_estimator == "k2":
        # Non-negative KL approximation: (p - q)^2 / 2
        # http://joschu.net/blog/kl-approx.html
        # Approximately equivalent to one-step KL penalty with k1
        # used in https://arxiv.org/pdf/2310.10505.
        kl = log_ratio**2 / 2.0
    elif kl_estimator == "k3" and kl_ref == "model":
        # Non-negative KL approximation of KL(policy || base): exp(q - p) - 1 - (q - p)
        # http://joschu.net/blog/kl-approx.html
        kl = (-log_ratio).exp() - 1 + log_ratio
    elif kl_estimator == "k3":
        # The rollout policy sampled the tokens: the roles swap, exp(p - q) - 1 - (p - q) is unbiased for
        # KL(rollout || policy) and its gradient is (pi/mu - 1) * grad log pi on the sampled token --
        # exact in expectation, zero where pi == mu (https://huggingface.co/blog/NormalUhr/sfc-kl).
        kl = log_ratio.exp() - 1 - log_ratio
    else:
        raise ValueError(f"Unknown kl_estimator: {kl_estimator}")

    return kl.clamp(min=-10, max=10)


# Rows per chunk of the scorer: kept small because a chunk's fp32 logits share the GPU with the optimizer
# and the activations.
_CHUNK_ROWS = 256


def _chunk_log_probs(chunk_logits: torch.Tensor, chunk_labels: torch.Tensor, temperature: float) -> torch.Tensor:
    """The scorer kernel on one chunk of rows: fp32 ``gather - logsumexp``, the temperature divided in fp32."""
    chunk = chunk_logits.float()
    if temperature != 1.0:
        chunk = chunk / temperature
    return chunk.gather(dim=-1, index=chunk_labels) - torch.logsumexp(chunk, dim=-1, keepdim=True)


def log_probs_from_logits(logits: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Log-probs of ``labels`` under ``logits``: one target per position (returns ``logits.shape[:-1]``)
    or several (``labels`` with a trailing ``k`` dim, e.g. the sampler's top-k ids; returns
    ``logits.shape[:-1] + (k,)``)."""
    batch_dim = logits.shape[:-1]
    last_dim = logits.shape[-1]
    flat_logits = logits.reshape(-1, last_dim)
    flat_labels = labels.reshape(flat_logits.shape[0], -1)
    several = labels.numel() != flat_logits.shape[0]  # a trailing k dim; labels may be 1-D under CP

    # Both paths below scale at fp32, never on a bf16 input: rounding the quotient back to bf16
    # costs ~1 ULP per logit on top of the logits' own quantization. Non-inplace — callers keep
    # the tensor in `output["logits"]` for the entropy path.
    #
    # Fast path: fused triton CE kernel only supports fp32/fp64.
    # https://github.com/OpenRLHF/OpenRLHF/pull/718#issuecomment-2641081881
    if logits.dtype in [torch.float32, torch.float64] and not several:
        try:
            from flash_attn.ops.triton.cross_entropy import cross_entropy_loss

            scaled = flat_logits / temperature if temperature != 1.0 else flat_logits
            output = cross_entropy_loss(scaled, flat_labels.squeeze(-1))
            return (-output[0]).view(*batch_dim)
        except ImportError:
            pass

    # Chunked fp32 logsumexp+gather: peak memory is _CHUNK_ROWS * vocab * 4 bytes instead of the
    # [B*S, V] fp32 copy that runs out of memory on long sequences with a large vocabulary.
    # Each chunk is recomputed in backward: autograd would otherwise keep every fp32 chunk alive.
    out = []
    for start in range(0, flat_logits.shape[0], _CHUNK_ROWS):
        chunk_logits = flat_logits[start : start + _CHUNK_ROWS]
        chunk_labels = flat_labels[start : start + _CHUNK_ROWS]
        out.append(
            torch.utils.checkpoint.checkpoint(
                _chunk_log_probs, chunk_logits, chunk_labels, temperature, use_reentrant=False
            )
        )
    out = torch.cat(out)
    return out.view(*batch_dim, -1) if several else out.view(*batch_dim)


class _HeadLogProbs(torch.autograd.Function):
    """``_chunk_log_probs`` of the output head's logits, the head run on one chunk of rows at a time."""

    @staticmethod
    def forward(ctx, hidden, weight, labels, project, temperature):
        ctx.save_for_backward(hidden, weight, labels)
        ctx.project, ctx.temperature = project, temperature
        chunks = zip(hidden.split(_CHUNK_ROWS), labels.split(_CHUNK_ROWS))
        return torch.cat([_chunk_log_probs(project(rows, weight), ids, temperature) for rows, ids in chunks])

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_out):
        hidden, weight, labels = ctx.saved_tensors
        grad_hidden = torch.empty_like(hidden)
        # The chunks' weight gradients are summed in fp32: a bf16 running sum would round once per chunk.
        grad_weight = torch.zeros_like(weight, dtype=torch.float32)
        with torch.enable_grad():
            leaf_weight = weight.detach().requires_grad_()
            for start in range(0, hidden.shape[0], _CHUNK_ROWS):
                rows = slice(start, start + _CHUNK_ROWS)
                chunk = hidden[rows].detach().requires_grad_()
                log_probs = _chunk_log_probs(ctx.project(chunk, leaf_weight), labels[rows], ctx.temperature)
                grad_hidden[rows], grad_chunk = torch.autograd.grad(log_probs, (chunk, leaf_weight), grad_out[rows])
                grad_weight += grad_chunk
        return grad_hidden, grad_weight.to(weight.dtype), None, None, None


def log_probs_from_hidden_states(
    hidden: torch.Tensor, labels: torch.Tensor, project, weight: torch.Tensor, temperature: float = 1.0
) -> torch.Tensor:
    """``log_probs_from_logits(project(hidden, weight), labels, temperature)`` without the logits.

    ``project`` is the output head (hidden rows and the head's weight to logits rows). It runs on one chunk
    of rows at a time, in forward and again in backward, so one chunk of the [tokens, vocab] logits and of
    their gradient is alive at a time instead of all of both. Same scorer kernel on the same chunks, so the
    log-probs are the ones ``log_probs_from_logits`` returns."""
    flat_hidden = hidden.reshape(-1, hidden.shape[-1])
    flat_labels = labels.reshape(flat_hidden.shape[0], -1)
    out = _HeadLogProbs.apply(flat_hidden, weight, flat_labels, project, temperature)
    several = labels.numel() != flat_hidden.shape[0]
    return out.view(*hidden.shape[:-1], -1) if several else out.view(hidden.shape[:-1])


def masked_mean(tensor: torch.Tensor, mask: Optional[torch.Tensor], dim: int = None) -> torch.Tensor:
    if mask is None:
        return tensor.mean(dim=dim)
    valid = torch.where(mask.bool(), tensor, torch.zeros_like(tensor))
    denom = mask.sum(dim=dim).clamp_min(1)
    return valid.sum(dim=dim) / denom


def mismatch_metrics(rollout_log_probs: torch.Tensor, train_log_probs: torch.Tensor, mask: torch.Tensor) -> dict:
    """Train-inference consistency of the sampled-token logprobs over the valid tokens.

    ``bitwise_frac`` is the fraction of valid tokens whose fp32 logprob bytes differ between the
    rollout engine and this forward; 0 with valid tokens is the bitwise pass. The others are
    diagnostics on d = train - rollout: mean |d| and the k3 KL estimate exp(d) - 1 - d. All three
    are masked means, so the token-weighted reduction over microbatches and ranks stays exact
    (a max would not survive that reduction; replay comparisons report it).

    ``is_weight_mean`` and ``is_weight_sq_mean`` are masked means too: the first two moments of the
    importance weight exp(d), under the loss's clamp on d. mean^2 / sq_mean is the effective sample
    size as a fraction of the tokens: how concentrated the weights are when no token is filtered.
    """
    valid = mask.bool()
    rollout = rollout_log_probs.float().contiguous()
    train = train_log_probs.detach().float().contiguous()
    d = torch.where(valid, train - rollout, torch.zeros_like(train))
    differs = (rollout.view(torch.int32) != train.view(torch.int32)).float()
    weight = torch.nan_to_num(d, nan=0.0).clamp(min=-LOG_RATIO_LIMIT, max=LOG_RATIO_LIMIT).exp()  # clamp bounds +-inf
    return {
        "mismatch/bitwise_frac": masked_mean(differs, valid),
        "mismatch/abs_diff_mean": masked_mean(d.abs(), valid),
        "mismatch/k3_kl": masked_mean(d.exp() - 1 - d, valid),
        "mismatch/is_weight_mean": masked_mean(weight, valid),
        "mismatch/is_weight_sq_mean": masked_mean(weight.square(), valid),
    }


@torch.compile
def compute_entropy(logits: torch.Tensor):
    pd = torch.nn.functional.softmax(logits, dim=-1)
    return torch.logsumexp(logits, dim=-1) - torch.sum(pd * logits, dim=-1)


def split_moe_aux_loss(output, enabled: bool):
    """Return ``(aux_loss_for_optimization, aux_loss_for_logging)``.

    HF MoE models return an unscaled ``output.aux_loss`` that Molt adds to
    the trainer loss. NeMo AutoModel custom MoE injects aux-loss gradients via
    ``MoEAuxLossAutoScaler`` during backward, so those outputs are marked and the
    first element is zeroed (already in the gradient) while logging still sees it.
    """
    if not enabled:
        return 0.0, 0.0

    if isinstance(output, dict):
        aux_loss = output.get("aux_loss", 0.0)
        in_backward = bool(output.get("_molt_aux_loss_in_backward", False))
    else:
        aux_loss = getattr(output, "aux_loss", 0.0)
        in_backward = bool(getattr(output, "_molt_aux_loss_in_backward", False))

    if aux_loss is None:
        aux_loss = 0.0
    return (0.0 if in_backward else aux_loss), aux_loss


def move_model_to_cpu_for_offload(model: nn.Module, distributed_config):
    """Move params + buffers to CPU when FSDP offload is on (else a no-op)."""
    if getattr(distributed_config, "offload_policy", None) is None:
        return model
    for buffer in model.buffers():
        buffer.data = buffer.data.to("cpu")
    return model.to("cpu")


def _iter_nemo_moe_gates(model: nn.Module):
    for module in model.modules():
        cls = type(module)
        if (
            cls.__name__ == "Gate"
            and cls.__module__.startswith("nemo_automodel.components.moe")
            and hasattr(module, "aux_loss_coeff")
        ):
            yield module


def configure_nemo_moe_aux_loss(model: nn.Module, aux_loss_coef: float) -> bool:
    """Use NeMo's MoE aux-loss autograd path with Molt's CLI coefficient."""
    coef = float(aux_loss_coef or 0.0)
    gates = list(_iter_nemo_moe_gates(model))
    if not gates:
        return False

    for gate in gates:
        gate.aux_loss_coeff = coef
        if coef > 0:
            gate._track_load_balance = True

    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "router_aux_loss_coef"):
        config.router_aux_loss_coef = coef
    for module in model.modules():
        moe_config = getattr(module, "moe_config", None)
        if moe_config is not None and hasattr(moe_config, "aux_loss_coeff"):
            moe_config.aux_loss_coeff = coef

    active = coef > 0
    model._molt_aux_loss_in_backward = active
    return active


def attach_nemo_moe_aux_loss(output, model: nn.Module):
    if not model.training or not getattr(model, "_molt_aux_loss_in_backward", False):
        return output

    aux_losses = []
    for gate in _iter_nemo_moe_gates(model):
        aux_loss = getattr(gate, "_last_aux_loss", None)
        if aux_loss is None:
            continue
        if isinstance(aux_loss, DTensor):
            aux_loss = aux_loss.to_local()
        aux_losses.append(aux_loss.detach().float())
    if not aux_losses:
        return output

    aux_loss = torch.stack(aux_losses).sum()
    if isinstance(output, dict):
        output["aux_loss"] = aux_loss
        output["_molt_aux_loss_in_backward"] = True
    else:
        output.aux_loss = aux_loss
        output._molt_aux_loss_in_backward = True
    return output
