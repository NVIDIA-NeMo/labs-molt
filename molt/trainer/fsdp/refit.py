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

"""The trainer's half of a vLLM weight sync: which tensors go to the engines, and under which names.

``ActorWeights`` is the ``WeightSource`` molt hands to vLLM's weight-transfer engine (vLLM docs:
training/weight_updates). It walks the actor's state dict, gathers each FSDP2/TP/EP-sharded entry to
its full tensor and names it as in the checkpoint. vLLM's ``load_weights`` matches by name and ignores
what it does not have, so which weights to accept is decided on the vLLM side.
"""

from functools import cached_property
from typing import Iterator, List, Tuple

import torch
from nemo_automodel.components.models.qwen3_8_flash_next.engram import (
    Qwen3_8_FlashNextOwnerShardedEmbedding as NGramTable,  # the n-gram table of every AutoModel model that has one
)
from torch.distributed.tensor import DTensor
from vllm.distributed.weight_transfer import ParamMeta, WeightSource


def gather_full_param(param: torch.Tensor) -> torch.Tensor:
    """The full tensor of an FSDP2/TP/EP-sharded parameter, gathered across every mesh dim in one call.

    A collective: every rank calls it in the same order and ends up holding the full tensor. A tensor
    that is not sharded is returned as is.
    """
    return param.full_tensor() if isinstance(param, DTensor) else param


def _skip_tied_lm_head(config, name: str) -> bool:
    """Whether to skip broadcasting this weight to vLLM as a redundant tied lm_head.

    Tied-embedding models share lm_head with embed_tokens; vLLM receives the shared
    weight through embed_tokens, so a separate lm_head.weight update is redundant and
    would form an empty "loaded 0 of N" refit batch. Exact-match only (``lm_head.weight``)
    so nested/auxiliary heads like ``mtp.lm_head.weight`` are still sent.
    """
    return bool(getattr(config, "tie_word_embeddings", False)) and name == "lm_head.weight"


def _lora_merge_map(model: torch.nn.Module, sd: dict) -> dict:
    """Map each LoRA base weight to ``(A key, B key, scale)`` for the vLLM refit merge.

    Keyed by state-dict names: activation checkpointing wraps layers in ``CheckpointWrapper``,
    which appears in ``named_modules()`` but is stripped from ``state_dict()`` keys, so a
    module-name map would never match and the adapters would never reach vLLM.
    """
    from nemo_automodel.shared.parameter_names import canonical_parameter_fqn

    # scale comes from the patched module itself (LinearLoRA.scale = alpha / dim).
    scales = {
        canonical_parameter_fqn(name): float(mod.scale)
        for name, mod in model.named_modules()
        if getattr(mod, "lora_A", None) is not None and getattr(mod, "lora_B", None) is not None
    }
    merge = {}
    for name in sd:
        if not name.endswith(".lora_A.weight"):
            continue
        base = name[: -len(".lora_A.weight")]
        b_name, w_name = f"{base}.lora_B.weight", f"{base}.weight"
        if base not in scales or b_name not in sd or w_name not in sd:
            raise RuntimeError(
                f"Refit: LoRA adapter {name!r} has no matching module or base/B weight; its delta "
                "would be dropped and vLLM would keep the frozen base. Refusing to diverge silently."
            )
        merge[w_name] = (name, b_name, scales[base])
    return merge


# State-dict entries that are not weights of their own: TE's fp8 bookkeeping, and LoRA adapters,
# which reach vLLM merged into their base weight.
_NOT_WEIGHTS = ("_extra_state", ".lora_A.weight", ".lora_B.weight")


class ActorWeights(WeightSource):
    """The actor's weights as a weight sync sends them: full tensors under checkpoint names.

    Every state-dict entry is sent, frozen or not: vLLM packs several weights into one tensor (q, k, v
    and, in Qwen4, an indexer projection that AutoModel freezes) and reloads it whole, so a frozen
    weight left out would be lost on the engine. The one exception is the n-gram table frozen by
    ``--actor.freeze_ngram_embedding``, a tensor of its own that does not fit on one rank: the engines
    keep the checkpoint's.

    Without ``engine_dtype`` every tensor travels in the dtype the trainer holds it in. With it, the
    dtype the engines run in (--vllm.dtype), an fp32 master travels rounded to it: an engine rounds
    the master on load anyway, and half the bytes cross the gather and the transfer. The weights the
    model keeps in fp32 (``_keep_in_fp32_modules`` and ``_keep_in_fp32_modules_strict``: a gated-delta
    or Mamba ``A_log``, a router's correction bias) stay fp32, as an engine may read them in fp32 too.
    Whether the engines end up with the same bytes is measured once per run
    (PolicyTrainer.verify_weight_sync).

    ``shift`` is added to every weight sent, before any rounding. That measurement and the weight
    check sync with it set, to see what the rounding changes and which engine tensors a sync writes.

    ``mtp`` sends the model's MTP head instead of the policy. vLLM holds a trained head
    (--actor.mtp_loss_coef) as a draft model of its own and updates it in a session of its own; the
    policy's session never carries it.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        ep_size: int = 1,
        freeze_ngram_embedding: bool = False,
        mtp: bool = False,
        engine_dtype: torch.dtype | None = None,
    ):
        self.model = model
        self.ep_size = ep_size
        self.mtp = mtp
        self.engine_dtype = engine_dtype
        self.shift = 0.0
        # The only weights not sent. The weight check expects exactly these to stay unwritten.
        self.unsent_tables = (
            [module for module in model.modules() if isinstance(module, NGramTable)] if freeze_ngram_embedding else []
        )

    @cached_property
    def metadata(self) -> List[ParamMeta]:
        # Read off one pass over the weights, so it cannot disagree with what iter_full sends: vLLM
        # sizes its receive buffers from this list, and a disagreement hangs the transfer.
        return [ParamMeta(name, weight.dtype, tuple(weight.shape)) for name, weight in self.iter_full()]

    def iter_full(self) -> Iterator[Tuple[str, torch.Tensor]]:
        """Yield ``(checkpoint name, full tensor)``. Gathering a sharded weight is a collective, so every
        trainer rank iterates this in step."""
        state = self.model.state_dict()
        # The parameters under the state dict's own names, to find the tables by identity: a module
        # path need not be a state-dict key (see _lora_merge_map).
        params = self.model.state_dict(keep_vars=True)
        unsent = {id(table.weight) for table in self.unsent_tables}
        # The head by identity too: a model may hold it under an inner module, away from the name "mtp.".
        mtp = getattr(self.model, "mtp", None)
        head = {id(tensor) for tensor in (*mtp.parameters(), *mtp.buffers())} if mtp is not None else set()
        lora = _lora_merge_map(self.model, state)
        adapter = getattr(self.model, "state_dict_adapter", None)
        config = getattr(self.model, "config", None)
        # Name fragments of the weights the model keeps in fp32, matched as AutoModel matches them.
        fp32 = [
            *(getattr(self.model, "_keep_in_fp32_modules", None) or ()),
            *(getattr(self.model, "_keep_in_fp32_modules_strict", None) or ()),
        ]
        for name, tensor in state.items():
            if not torch.is_tensor(tensor) or not tensor.dtype.is_floating_point or name.endswith(_NOT_WEIGHTS):
                continue
            if id(params[name]) in unsent or (id(params[name]) in head) != self.mtp:
                continue
            # An expert that is not a DTensor holds this rank's experts only (BackendConfig
            # experts="te"): gathering it would silently send rank 0's slice.
            if self.ep_size > 1 and "expert" in name and not isinstance(tensor, DTensor):
                raise RuntimeError(
                    f"Refit: expert weight {name!r} is not a DTensor under ep_size={self.ep_size}; only "
                    "rank 0's experts would reach vLLM. Build the MoE with BackendConfig "
                    "experts='torch_mm' (the default)."
                )
            if self.shift:
                tensor = tensor + self.shift
            # Rounded on each rank's shard, so that the gather moves the narrow bytes as well. A LoRA
            # base weight is left as held: it takes its adapter first.
            if (
                self.engine_dtype is not None
                and tensor.dtype == torch.float32
                and name not in lora
                and not any(fragment in name for fragment in fp32)
            ):
                tensor = tensor.to(self.engine_dtype)
            weight = gather_full_param(tensor)
            if name in lora:
                a_name, b_name, scale = lora[name]
                # W + scale·B@A: one rounding away from the trainer's W·x + scale·B(A·x).
                delta = gather_full_param(state[b_name]).float() @ gather_full_param(state[a_name]).float()
                weight = weight + scale * delta.to(weight.dtype)
            # AutoModel's adapter owns the checkpoint naming and may return a grouped weight as several
            # tensors. No options: some adapters (Inkling 2, Mistral Large 4) reject those they do not know.
            if adapter is None:
                named = [(name, weight)]
            elif hasattr(adapter, "convert_single_tensor_to_hf"):
                named = adapter.convert_single_tensor_to_hf(name, weight)
            else:  # an adapter with the whole-dict API only (KimiVL)
                named = adapter.to_hf({name: weight}).items()
            for hf_name, hf_weight in named:
                # A tied lm_head reaches vLLM through embed_tokens.
                if not _skip_tied_lm_head(config, hf_name):
                    yield hf_name, hf_weight
