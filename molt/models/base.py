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

import inspect
import os
from contextlib import nullcontext
from importlib.util import find_spec
from pathlib import Path
from typing import Optional, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from molt.trainer.fsdp.packing import (
    is_automodel_custom_model,
    pack_padded_batch,
    unpack_to_padded,
)

from .utils import (
    attach_nemo_moe_aux_loss,
    configure_nemo_moe_aux_loss,
    move_model_to_cpu_for_offload,
    resolve_ac_mode,
)


def _detect_moe_arch(pretrain_or_model) -> bool:
    """Lightweight MoE detection from HF config (no model load)."""
    if not isinstance(pretrain_or_model, str):
        return False
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
        archs = getattr(cfg, "architectures", None) or []
        if any("Moe" in a or "MoE" in a for a in archs):
            return True
        for k in ("num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"):
            n = getattr(cfg, k, None)
            if isinstance(n, int) and n > 1:
                return True
    except Exception:
        return False
    return False


def _has_hf_flash_attn_2() -> bool:
    try:
        from transformers.utils import is_flash_attn_2_available

        return bool(is_flash_attn_2_available())
    except Exception:
        return find_spec("flash_attn") is not None


# "tilelang" drives AutoModel's DSA (DeepSeek-style sparse attention) TileLang
# kernels — the indexer + sparse MLA path for glm_moe_dsa / deepseek_v3.2.
_CUSTOM_ATTN_IMPLEMENTATIONS = {"te", "sdpa", "flex", "tilelang"}
_ALL_ATTN_IMPLEMENTATIONS = _CUSTOM_ATTN_IMPLEMENTATIONS | {"eager", "flash_attention_2", "flash_attention_3"}


def _validate_attn_implementation(attn_implementation: str) -> None:
    if attn_implementation not in _ALL_ATTN_IMPLEMENTATIONS:
        choices = ", ".join(sorted(_ALL_ATTN_IMPLEMENTATIONS))
        raise ValueError(f"Unsupported attention implementation {attn_implementation!r}; choose one of: {choices}")
    if attn_implementation == "te" and find_spec("transformer_engine") is None:
        raise ValueError("--fsdp.attn_implementation te requires transformer-engine to be installed.")


def _resolve_custom_backend_attn(attn_implementation: str, packing_samples: bool) -> str:
    if packing_samples:
        # Both are THD-native: DSA's sparse indexer (glm_moe_dsa / deepseek_v3.2) even
        # *requires* qkv_format='thd', which is exactly the packed layout.
        if attn_implementation in {"te", "tilelang"}:
            return attn_implementation
        raise ValueError(
            "--fsdp.packing_samples with an AutoModel custom model requires --fsdp.attn_implementation te "
            f"or tilelang, got {attn_implementation!r}."
        )

    if attn_implementation in _CUSTOM_ATTN_IMPLEMENTATIONS:
        return attn_implementation

    print(f"[Attn] AutoModel custom models do not use {attn_implementation}; using sdpa backend.")
    return "sdpa"


def _will_use_hf_model(pretrain_or_model, default: bool = True) -> bool:
    """True if this model would load through the plain HF transformers path.

    The AutoModel (NVIDIA-NeMo/Automodel) backend is the preferred path (native
    CP/EP/TP, custom MoE+EP parallelizer, TE fused attention). HF is the fallback for
    models with no registered native class; ``BaseModel.__init__`` rejects EP on it
    and allows packing only with flash_attention_2.
    """
    if not isinstance(pretrain_or_model, str):
        return False
    try:
        from nemo_automodel._transformers.model_init import get_is_hf_model
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
        return get_is_hf_model(cfg, force_hf=False)
    except Exception:
        return default


def _class_source_supports_thd_packing(model_cls) -> bool:
    """Heuristic, not a capability flag: True when the source *file* that defines ``model_cls``
    mentions both THD packing kwargs (``qkv_format`` and per-sequence ``cu_seqlens``). It is a text
    search of the whole file, comments included."""
    try:
        source_path = inspect.getsourcefile(model_cls)
    except (TypeError, OSError):
        return False
    if not source_path:
        return False
    try:
        source = Path(source_path).read_text(errors="ignore")
    except OSError:
        return False
    return "qkv_format" in source and "cu_seqlens" in source


def _automodel_arch_supports_thd_packing(pretrain_or_model) -> bool:
    """Return whether AutoModel's custom class consumes THD packing kwargs."""
    # Only reached with a model-path string (the pre-instantiated branch returns earlier).
    try:
        from nemo_automodel._transformers.registry import ModelRegistry
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
        archs = getattr(cfg, "architectures", None) or []
        if not archs:
            return False
        # model_arch_name_to_cls is a _LazyArchMapping (no .get()) — use contains/getitem.
        _arch_map = ModelRegistry.model_arch_name_to_cls
        model_cls = _arch_map[archs[0]] if archs[0] in _arch_map else None
        return bool(model_cls) and _class_source_supports_thd_packing(model_cls)
    except Exception:
        return False


def _automodel_custom_supports_thd_packing(model: nn.Module) -> bool:
    if not is_automodel_custom_model(model):
        return False
    return any(_class_source_supports_thd_packing(cls) for cls in type(model).__mro__)


class _AttrDict(dict):
    """Dict output that also supports ``output.foo`` trainer access."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def _normalize_output(output):
    if isinstance(output, torch.Tensor):
        return _AttrDict(logits=output)
    if isinstance(output, dict) and not isinstance(output, _AttrDict):
        return _AttrDict(output)
    return output


def _first_token_id(config, *attr_names):
    """First integer token id among ``attr_names`` on the VLM config, else None.

    VLM families name the media placeholder id differently (image_token_id /
    image_token_index / img_context_token_id). Uses ``isinstance(int)`` (not
    truthiness) so a valid id of 0 is not skipped.
    """
    for name in attr_names:
        tid = getattr(config, name, None)
        if isinstance(tid, int):
            return tid
    return None


def _detach_mtp_inputs(mtp, args, kwargs):
    """Forward pre-hook of AutoModel's MTP module (--actor.mtp_loss_coef): cut its inputs off the policy.

    The module reads the policy's last hidden states and the embeddings of the tokens that follow, as
    tensors or through the policy's embedding function. A model passes them by position or by keyword,
    so every tensor is detached wherever it sits: the MTP loss then trains the MTP block alone.
    """

    def cut(value):
        if torch.is_tensor(value):
            return value.detach()
        if isinstance(value, (tuple, list)):
            return type(value)(cut(item) for item in value)
        return value

    kwargs = {name: cut(value) for name, value in kwargs.items()}
    embed_fn = kwargs.get("embed_fn")
    if embed_fn is not None:
        kwargs["embed_fn"] = lambda ids: embed_fn(ids).detach()
    return cut(args), kwargs


def _mtp_kwargs(pretrain_or_model, build_head: bool) -> dict:
    """Return the ``from_pretrained`` kwargs that build the MTP head, or the config override that disables it.

    Unless it trains it (--actor.mtp_loss_coef, ``build_head``), the training actor does not use the
    multi-token-prediction head (rollout spec-decode loads its own copy in vLLM).
    AutoModel deep-merges nested config dicts, so
    ``text_config={...}`` patches just that field (same mechanism as the recipe yaml's
    ``text_config.mtp_num_hidden_layers: 0``). Returns ``{}`` when MTP is absent or the
    path can't be introspected."""
    if not isinstance(pretrain_or_model, str):
        return {}
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(pretrain_or_model, trust_remote_code=True)
    except Exception:
        return {}
    text_config = getattr(cfg, "text_config", None)
    target = text_config if text_config is not None else cfg
    # MoE families name the MTP-depth config key differently (all keys tried below);
    # disable whichever the config enables. Needed even when a checkpoint declares MTP
    # modules but ships no MTP weights (building them would fail the weight load).
    depths = {
        k: getattr(target, k)
        for k in ("mtp_num_hidden_layers", "num_nextn_predict_layers", "num_mtp_modules")
        if getattr(target, k, 0)
    }
    if not depths:
        return {}
    if build_head:
        # AutoModel takes the head's depth as this argument: its Qwen4 builds no head without it, and
        # the Qwen3.5 family, which defaults to the config's depth, gets the same value back.
        return {"num_nextn_predict_layers": max(depths.values())}
    disabled = dict.fromkeys(depths, 0)
    return {"text_config": disabled} if text_config is not None else disabled


class BaseModel(nn.Module):
    """Shared base for the RL model wrappers (``Actor`` and ``Critic``).

    Owns what they share: building the model via AutoModel's ``from_pretrained``
    (HF weights + per-arch TP plan + FSDP2 wrap + optional CP hooks / activation
    checkpointing), the input prep + model call (``_forward_backbone``), and the
    full-sequence restore. Subclasses add only their head's ``forward``: ``Actor``
    returns log-probs/entropy, ``Critic`` per-token values.
    """

    def __init__(
        self,
        pretrain_or_model,
        attn_implementation: str = "flash_attention_2",
        param_dtype: str = "bf16",
        device_mesh=None,
        moe_mesh=None,
        distributed_config=None,
        moe_config=None,
        activation_checkpointing: Union[bool, str] = False,
        packing_samples: bool = False,
        temperature: float = 1.0,
        freeze_visual_encoder: bool = False,
        freeze_moe_router: bool = False,
        freeze_ngram_embedding: bool = False,
        use_fp32_master_weights: bool = True,
        moe_aux_loss_coef: float = 0.0,
        routing_replay: bool = False,
        lora_dim: int = 0,
        lora_alpha: int = 32,
        lora_target_modules: list[str] | None = None,
        train_mtp_head: bool = False,
        mtp_detach_heads: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected {type(self).__name__} keyword argument(s): {unexpected}")
        self.temperature = temperature
        self.packing_samples = packing_samples
        self.device_mesh = device_mesh
        # HybridEP all-gathers a [tokens, experts] routing map, so every rank in an EP
        # group must pack the same token count. Other dispatchers don't shape-collect.
        ep_dims = getattr(moe_mesh, "mesh_dim_names", ()) or ()
        self._ep_pad_group = (
            moe_mesh.get_group("ep")
            if "ep" in ep_dims
            and moe_mesh["ep"].size() > 1
            and os.environ.get("MOLT_MOE_DISPATCHER", "hybridep").lower() == "hybridep"
            else None
        )
        mesh_dims = getattr(device_mesh, "mesh_dim_names", ()) or ()
        cp_mesh = device_mesh["cp"] if device_mesh is not None and "cp" in mesh_dims else None
        self.cp_size = cp_mesh.size() if cp_mesh is not None else 1
        # LoRA rides AutoModel's native PEFT path: from_pretrained patches the adapters in and
        # freezes the base weights (the optimizer already selects requires_grad params). The
        # config is kept for the HF export, which writes an is_peft adapter directory.
        self.peft_config = None
        if lora_dim > 0:
            from nemo_automodel.components._peft.lora import PeftConfig

            self.peft_config = PeftConfig(
                dim=lora_dim,
                alpha=lora_alpha,
                target_modules=list(lora_target_modules or []),
                match_all_linear=not lora_target_modules,
            )

        if not isinstance(pretrain_or_model, str):
            if self.peft_config is not None:
                raise ValueError("LoRA needs a checkpoint path: from_pretrained injects the adapters.")
            self.model = pretrain_or_model
            self.is_vlm = False
            self._packing_style = "automodel" if is_automodel_custom_model(self.model) else "hf"
            configure_nemo_moe_aux_loss(self.model, moe_aux_loss_coef)
            if self.packing_samples and self._packing_style == "automodel":
                if not _automodel_custom_supports_thd_packing(self.model):
                    raise ValueError(
                        "This pre-instantiated AutoModel custom model does not consume THD packing kwargs. "
                        "Use an AutoModel custom TE model or disable --fsdp.packing_samples."
                    )
            if self.packing_samples and self._packing_style == "hf":
                cfg = getattr(self.model, "config", None)
                if getattr(cfg, "_attn_implementation", None) != "flash_attention_2" or not _has_hf_flash_attn_2():
                    raise ValueError(
                        "HF packed sequence requires flash_attention_2 and flash-attn. "
                        "Use an AutoModel custom TE model or load the HF model with flash_attention_2."
                    )
            return

        from molt.utils.utils import convert_to_torch_dtype, is_vlm_model

        # Trainable actors keep fp32 master weights unless the architecture
        # requires compute-dtype parameters. FSDP2 handles bf16 fwd/bwd via
        # MixedPrecisionPolicy.
        compute_dtype = convert_to_torch_dtype(param_dtype)
        is_moe = _detect_moe_arch(pretrain_or_model)
        ep_active = moe_mesh is not None
        if is_moe and not ep_active:
            raise ValueError("MoE models require --fsdp.ep_size > 1.")
        use_hf_model = _will_use_hf_model(pretrain_or_model)
        # EP dispatch is a nemo_automodel custom-path feature; HF has no equivalent. An
        # HF-fallback model under active EP would silently mis-shard experts / train on
        # wrong grads, so forbid it loudly. (TP/CP run on HF, so they aren't gated here.)
        if use_hf_model and ep_active:
            raise RuntimeError(
                f"{pretrain_or_model!r}: architecture not in nemo_automodel's ModelRegistry, so molt "
                "would fall back to HF transformers — which has no expert-parallel (EP) dispatch, but "
                "EP is active here (ep_size>1). The HF fallback is forbidden under EP. Use a checkpoint "
                "whose `architectures` is natively registered, or run with ep_size=1."
            )
        if packing_samples:
            if not use_hf_model and not _automodel_arch_supports_thd_packing(pretrain_or_model):
                raise ValueError(
                    "AutoModel custom implementation for this architecture does not consume THD packing kwargs; "
                    "use --fsdp.attn_implementation te with a THD-capable custom model or disable packing."
                )
            # HF packing works only with FA2's varlen kernel: sdpa ignores the
            # cu_seq_lens kwargs and would silently fuse packed-row boundaries.
            if use_hf_model and (attn_implementation != "flash_attention_2" or not _has_hf_flash_attn_2()):
                raise ValueError(
                    "HF model packing requires --fsdp.attn_implementation flash_attention_2 with flash-attn installed. "
                    "Disable --fsdp.packing_samples or use FA2 (sdpa would silently fuse packed-batch boundaries)."
                )

        _validate_attn_implementation(attn_implementation)
        # fp32 master weights (including MoE): matches AutoModel's master-weight
        # contract (NVIDIA-NeMo/Automodel PR #2379) — load in fp32, let FSDP2's
        # MixedPrecisionPolicy(param_dtype=bf16) do bf16 fwd/bwd. A bf16 master
        # rounds away AdamW updates (~LR < bf16 ULP) at small LR, so the MoE never learns.
        # LoRA is the exception: AutoModel's PEFT path loads compute-dtype weights, and fp32
        # masters gave sdpa fp32 q/k against bf16 v; LoRA's high LR does not need fp32 masters.
        if self.peft_config is not None:
            use_fp32_master_weights = False
        torch_dtype = compute_dtype if not use_fp32_master_weights else torch.float32
        self.is_vlm = is_vlm_model(pretrain_or_model)

        if self.is_vlm:
            from nemo_automodel import NeMoAutoModelForImageTextToText as ModelCls
        else:
            from nemo_automodel import NeMoAutoModelForCausalLM as ModelCls

        # AutoModel owns attention selection (forces sdpa under CP, falls back
        # FA2->sdpa when a model lacks FA2). When no custom path matches (e.g. dense
        # Qwen3-8B) it uses HF transformers directly — fine for dense models, which
        # lack the MoE/EP/CP features anyway. Log once so MoE users notice a silent degrade.
        if use_hf_model and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
            print(
                f"[AutoModel] WARNING: no native AutoModel implementation matched {pretrain_or_model!r} "
                "(architecture not in nemo_automodel ModelRegistry) — falling back to HuggingFace "
                "transformers. The native path (custom MoE/EP parallelizer, selective activation "
                "checkpointing, TE attention) is OFF. For MoE / hybrid-SSM (Mamba) checkpoints this can "
                "silently degrade throughput AND break activation-checkpoint recompute determinism. "
                "Verify this checkpoint's `architectures` is registered if you expected the native path."
            )
        # AutoModel custom drives attention/MoE through a BackendConfig and hands
        # from_pretrained "sdpa": passing "te" would also fire AutoModel's own post-init
        # TE injection (auto_model.py) on top of the backend's. HF rejects the `backend`
        # kwarg, so we omit it there and pass attn_implementation through unchanged.
        attn_for_from_pretrained = attn_implementation
        backend_kwarg: dict = {}
        if not use_hf_model:
            from nemo_automodel.components.models.common.utils import BackendConfig

            backend_attn = _resolve_custom_backend_attn(attn_implementation, packing_samples)
            using_te = backend_attn == "te"
            # Disable TE fused RoPE everywhere: VLM mRoPE position tensors don't match
            # the simpler 4D rotary layout the fused kernel expects.
            backend_cfg = {"attn": backend_attn, "rope_fusion": False}
            # Pin the MoE dispatcher (BackendConfig otherwise auto-selects on deep_ep
            # importability, silently changing the training path). Default hybridep to
            # match AutoModel; == deepep on intra-node NVLink. Override: MOLT_MOE_DISPATCHER.
            backend_cfg["dispatcher"] = os.environ.get("MOLT_MOE_DISPATCHER", "hybridep")
            # Linear (GEMM) + experts backend follow the attention choice by default
            # (TE attn -> TE linear/experts, else torch). Some models decouple them
            # (e.g. sparse-attn arch needs sdpa but wants TE linear + gmm experts), so
            # MOLT_LINEAR_BACKEND / MOLT_MOE_EXPERTS override the attn-coupled default.
            linear_backend = os.environ.get("MOLT_LINEAR_BACKEND")
            experts_backend = os.environ.get("MOLT_MOE_EXPERTS")
            if linear_backend:
                backend_cfg["linear"] = linear_backend
            elif not using_te:
                backend_cfg["linear"] = "torch"
            if experts_backend:
                backend_cfg["experts"] = experts_backend
            elif not using_te:
                backend_cfg["experts"] = "torch_mm"
            # RMS-norm precision. bf16 RMSNorm recomputes non-deterministically under
            # activation checkpointing (-> CheckpointError) and destabilizes the MoE grad
            # norm. Default fp32 (matches AutoModel reference recipes). Override: MOLT_RMS_NORM.
            backend_cfg["rms_norm"] = os.environ.get("MOLT_RMS_NORM", "torch_fp32")
            # Force the MoE router to fp32 (BackendConfig defaults the gate linear to
            # the bf16 bulk dtype). A bf16 router drifts from vLLM's fp32 router ->
            # rollout-vs-train logprobs diverge and vllm_kl climbs. Matches slime/verl.
            # Override: MOLT_GATE_PRECISION.
            backend_cfg["gate_precision"] = os.environ.get("MOLT_GATE_PRECISION", "float32")
            attn_for_from_pretrained = "sdpa"
            backend_kwarg = {"backend": BackendConfig(**backend_cfg)}
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"[Attn] AutoModel custom backend={backend_attn}; config attn_implementation=sdpa.")

        # AutoModel bundles device_mesh/moe_mesh/distributed_config/moe_config/AC into
        # a single DistributedSetup; wrap our pre-built meshes via MeshContext.from_meshes.
        from nemo_automodel.components.distributed.config import DistributedSetup
        from nemo_automodel.components.distributed.mesh import MeshContext

        # `activation_checkpointing` is the gradient_checkpoint CLI value (str | bool).
        # Default "full" matches AutoModel's MoE/deepep recipes; pass "selective" for
        # TorchTitan per-op AC.
        ac_setting = resolve_ac_mode(activation_checkpointing)
        dist_setup = DistributedSetup(
            mesh_context=MeshContext.from_meshes(device_mesh, moe_mesh),
            strategy_config=distributed_config,
            moe_parallel_config=moe_config,
            activation_checkpointing=ac_setting,
        )
        self.model = ModelCls.from_pretrained(
            pretrain_or_model,
            trust_remote_code=True,
            torch_dtype=torch_dtype,
            attn_implementation=attn_for_from_pretrained,
            distributed_setup=dist_setup,
            use_liger_kernel=False,
            has_packed_sequence=packing_samples,
            force_hf=False,
            freeze_config={"freeze_vision_tower": True} if freeze_visual_encoder else None,
            peft_config=self.peft_config,
            # Build the MTP head to train it, otherwise disable it via AutoModel's config-override
            # deep-merge (see _mtp_kwargs); no-op without MTP. A Hugging Face model has no head to build.
            **_mtp_kwargs(pretrain_or_model, build_head=train_mtp_head and not use_hf_model),
            **backend_kwarg,
        )
        if train_mtp_head:
            if getattr(self.model, "mtp", None) is None:
                raise ValueError("--actor.mtp_loss_coef: this checkpoint has no MTP head that AutoModel builds.")
            if mtp_detach_heads:
                self.model.mtp.register_forward_pre_hook(_detach_mtp_inputs, with_kwargs=True)
            # Under LoRA the head trains through its own adapters, like every other layer.
            if not any(p.requires_grad for p in self.model.mtp.parameters()):
                raise ValueError("--actor.mtp_loss_coef: no LoRA target module lies in the MTP head.")
        # An unmatched --*.lora_target_modules leaves every parameter frozen (AutoModel freezes
        # the base before patching); fail instead of training nothing.
        if self.peft_config is not None and not any(p.requires_grad for p in self.model.parameters()):
            raise ValueError(
                "LoRA matched no modules: every parameter is frozen. Patterns match full module "
                "names (e.g. '*.q_proj'); a bare leaf name like 'q_proj' matches nothing."
            )
        self.model = move_model_to_cpu_for_offload(self.model, distributed_config)
        # from_pretrained may downgrade to HF even when custom was requested;
        # re-derive from the loaded class so the forward picks the right pack style.
        self._packing_style = "automodel" if is_automodel_custom_model(self.model) else "hf"
        configure_nemo_moe_aux_loss(self.model, moe_aux_loss_coef)
        if routing_replay:
            # R3: give every MoE gate a RouterReplay handle so the training forward
            # replays the rollout's expert selection. Done post from_pretrained (not via
            # MoEConfig) to stay model-agnostic. vLLM keeps one routing row per visit of a
            # decoder layer, so each gate replays the rows of its own layer (the global id
            # read from the module path). Without a loop that is row = global id.
            import re

            from nemo_automodel.components.moe.router_replay import RouterReplay

            # _build_routing_targets marks positions with no captured routing with a -1
            # sentinel ("keep the live selection"). Stock RouterReplay returns the target
            # verbatim, so -1 reaches the expert gather (torch.gather forbids negative
            # indices) -> device-side assert. Keep the live selection at the sentinels;
            # outside REPLAY super() returns live indices (>=0), so the where is a no-op.
            # No-ops once AutoModel upstreams the same where-guard.
            class _SentinelRouterReplay(RouterReplay):
                def apply(self, indices: torch.Tensor) -> torch.Tensor:
                    result = super().apply(indices)
                    return torch.where(result >= 0, result, indices)

            RouterReplay.clear_registry()
            gate_layer_ids: list[int] = []
            # The gates of an MTP block route on their own: the engine records the policy's layers only.
            mtp = getattr(self.model, "mtp", None)
            mtp_modules = set(mtp.modules()) if mtp is not None else set()
            for name, module in self.model.named_modules():
                if hasattr(module, "router_replay") and module not in mtp_modules:  # an AutoModel MoE gate
                    module.router_replay = _SentinelRouterReplay()
                    m = re.search(r"layers\.(\d+)\b", name)
                    gate_layer_ids.append(int(m.group(1)) if m else len(gate_layer_ids))
            if not gate_layer_ids:
                raise RuntimeError("routing_replay is on but the model has no MoE router gates.")
            # vLLM keeps one routing row per layer visit, in execution order. A looped model (Inkling 2)
            # runs its core once per pass; a model without a loop is one pass over no core layers.
            no_loop = {"core_start": 0, "core_end": 0, "num_passes": 1}
            loop = getattr(self.model.config.get_text_config(), "loop_config", None) or no_loop
            core = range(loop["core_start"], loop["core_end"])
            visits = [*range(core.start), *list(core) * loop["num_passes"], *range(core.stop, max(gate_layer_ids) + 1)]
            self._routing_rows = [[row for row, layer in enumerate(visits) if layer == gid] for gid in gate_layer_ids]
            print(
                f"[R3] Routing replay enabled on {len(gate_layer_ids)} MoE gates at global layer ids {gate_layer_ids}."
            )
        if self.packing_samples and getattr(self.model, "requires_packed_sequence_metadata", False):
            # AutoModel's flag for the recurrent-state families (Qwen3.5, Qwen3.6): their layers read a
            # packed batch through gathered-token metadata, not as the token stream packed here, and the
            # forward fails on that stream. They run the padded batch, as their recipes do.
            print(
                f"[Warning] {self.model.config.model_type} models do not support --fsdp.packing_samples; "
                "disabling packing for this run."
            )
            self.packing_samples = False
        if self.packing_samples:
            print("[Packing] Using AutoModel THD/TE packed path.")

        # Optionally freeze the MoE router/gate (keeps vLLM-vs-actor routing identical,
        # stabilizes training). Match by isinstance(Gate), NOT by name: the path varies by
        # arch and a `gate` name match would also catch the gated-MLP `gate_proj.weight`,
        # which is not a router. requires_grad=False drops it from the optimizer; the weight sync
        # still sends it.
        if freeze_moe_router:
            try:
                from nemo_automodel.components.moe.layers import Gate
            except ImportError:
                Gate = None
            n_frozen = 0
            if Gate is not None:
                for module in self.model.modules():
                    if isinstance(module, Gate):
                        for param in module.parameters(recurse=False):
                            param.requires_grad = False
                            n_frozen += 1
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"[MoE] freeze_moe_router=True: froze {n_frozen} router param tensors")

        # Optionally freeze the n-gram embedding table (20.5B of Qwen4's 56B parameters), which the
        # switch also leaves out of the weight sync (ActorWeights, trainer/fsdp/refit.py). Matched by
        # module type: AutoModel builds the table of every model that has one (Qwen4, DeepSeek V4.1,
        # HY V4 Flash) with this class, under a different parameter name in each.
        if freeze_ngram_embedding:
            from nemo_automodel.components.models.qwen3_8_flash_next.engram import (
                Qwen3_8_FlashNextOwnerShardedEmbedding as NGramTable,
            )

            n_frozen = 0
            for module in self.model.modules():
                if isinstance(module, NGramTable):
                    for param in module.parameters(recurse=False):
                        param.requires_grad = False
                        n_frozen += 1
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                print(f"[NGram] freeze_ngram_embedding=True: froze {n_frozen} n-gram table param tensors")

        # Training never reads the key/value cache, and with it on HF FlashAttention-2 models have
        # rejected right-padded batches as batched generation:
        # https://github.com/huggingface/transformers/issues/26877
        self.model.config.use_cache = False

        if self.is_vlm:
            self._vlm_config = self.model.config
            # Resolve once at construction so forward() doesn't redo the attribute
            # fallback per microbatch (field names vary across VLM families).
            self._image_token_id = _first_token_id(
                self._vlm_config, "image_token_id", "image_token_index", "img_context_token_id"
            )
            self._video_token_id = _first_token_id(
                self._vlm_config, "video_token_id", "video_token_index", "video_context_token_id"
            )

    def _restore_full_sequence(self, t, *, cp_forward, batch, seqlen, indices):
        """Map a per-token tensor back onto the full ``[B, seqlen]`` axis.

        Inverts whichever seq-axis transform the forward applied (they are mutually
        exclusive): CP sharding under cp>1, or real-token packing under cp1. No-op
        when neither is active.
        """
        if cp_forward:
            # Differentiable all-gather of this rank's CP shard back to the caller's
            # [B, seqlen] coordinates via the sharder layout (narrow for round_robin,
            # reshape for THD input_row_shape). The trailing slice drops the
            # cp-multiple pad the forward added.
            return self._cp_sharder.gather_token_tensor(t, seq_dim=1, trim=True, fill=0.0)[:, :seqlen]
        if self.packing_samples:
            # cp1 packing: scatter the packed [1, total] rows back to padded [B, seqlen].
            return unpack_to_padded(t, indices, batch, seqlen)
        return t

    def _build_routing_targets(self, routed_experts, indices, cp_forward, pad_to_tokens=None):
        """Shard the R3 routing ids to this rank's forward token order (RouterReplay).

        ``routed_experts`` is ``(B, vllm_layers, topk, S)`` (rollout top-k expert ids per
        token, seq last). Returns one ``(num_tokens, topk)`` tensor per MoE gate, reordered
        to what the gate sees on this rank (CP-local under cp>1, pad-removed under packing,
        else plain ``B*S``); a looped layer gets ``(visits, num_tokens, topk)``. Positions
        with no captured routing carry a -1 sentinel that ``RouterReplay`` keeps at the live
        selection.

        vLLM's layer dim holds one row per visit of a decoder layer: row = GLOBAL layer id
        without a loop, one row per pass for a looped layer. Each gate takes its own rows
        (``_routing_rows``).
        """
        rows = self._routing_rows
        routing = routed_experts  # (B, vllm_layers, topk, S), seq last
        # The -1 fill keeps CP pad tokens out of expert 0, so RouterReplay leaves them at
        # the live selection.
        if cp_forward and self.packing_samples:
            # THD layouts shard the flattened [B*S] stream and take the token axes leading,
            # so hand the verb a token-major view; the shard returns one row per local token.
            per_token = self._cp_sharder.shard_token_tensor(routing.permute(0, 3, 1, 2), fill=-1).long()
        else:
            if cp_forward:
                routing = self._cp_sharder.shard_token_tensor(routing, seq_dim=3, fill=-1)
            b, n_layers, topk, s = routing.shape
            # (B, layers, topk, S) seq-last -> (B*S, layers, topk) token-major, one row per token
            per_token = routing.permute(0, 3, 1, 2).reshape(b * s, n_layers, topk).long()
            if self.packing_samples:
                per_token = per_token.index_select(0, indices)  # drop pad tokens for the packed order
                if pad_to_tokens is not None:
                    # Match the EP-equalized pack. Expert 0, not the -1 sentinel: Gate
                    # gathers routing weights before padding_mask drops these rows.
                    per_token = F.pad(per_token, (0, 0, 0, 0, 0, pad_to_tokens - per_token.shape[0]))
        if per_token.shape[1] <= max(map(max, rows)):
            raise ValueError(f"rollout routing has {per_token.shape[1]} layers but the MoE gates replay rows {rows}.")
        return [per_token[:, gate, :].transpose(0, 1).squeeze(0).contiguous() for gate in rows]

    def _forward_backbone(
        self,
        sequences: torch.LongTensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        cp_context_stack,
        mm_inputs: dict,
        output_hidden_states: bool = False,
        routed_experts: Optional[torch.Tensor] = None,
    ):
        """Input prep (packing / VLM token-type ids / CP sharding) + model call.

        Returns ``(output, rolled_sequences, cp_forward, indices, batch, seqlen)``:
        ``output`` is the normalized model output (``_AttrDict`` with ``logits`` and,
        for custom MoE, ``aux_loss``); the rest is the state ``_restore_full_sequence``
        needs to map a per-token tensor back onto the dense ``[B, seqlen]`` axis.
        ``Actor`` turns this into log-probs; ``Critic`` into per-token values.

        ``position_ids`` is normally recomputed internally; it stays an input for
        callers that precompute it (packed sequences / VLM mRoPE).
        """
        batch, seqlen = sequences.size()
        attn_kwargs: dict = {}
        indices = None
        pad_to_tokens = None  # set under EP-equalized packing; also pads the routing rows
        cp_forward = False
        cp_ctx_factory = nullcontext
        cp_batch = None  # built in the packed or padded branch below; None => no CP sharding
        self._cp_sharder = None  # set below under CP; read by _restore_full_sequence / _build_routing_targets
        # Read per forward, not in __init__: get_tokenizer() sets config.pad_token_id after the model is built.
        pad_id = getattr(getattr(self.model, "config", None), "pad_token_id", None) or 0
        if self.packing_samples and self.cp_size == 1:
            # cp1 real-token packing. CP is incompatible with packed sequences: cp>1
            # falls through to the padded branch, where the model-owned sharder
            # flattens the padded [B,S] batch to THD itself (from seq_lens).
            if self._ep_pad_group is not None:
                # Packed RL responses have rank-local token counts; grow them all to the
                # EP-group max so HybridEP's routing-map all-gather agrees on the shape.
                local_tokens = attention_mask.count_nonzero()
                dist.all_reduce(local_tokens, op=dist.ReduceOp.MAX, group=self._ep_pad_group)
                pad_to_tokens = int(local_tokens)
            sequences, position_ids, rolled_sequences, indices, attn_kwargs = pack_padded_batch(
                sequences, attention_mask, style=self._packing_style, pad_to_tokens=pad_to_tokens
            )
            forward_attention_mask = None
        else:
            # THD CP flattens the batch to one token stream and TE asserts it divides by
            # 2 * cp_size (each rank takes two chunks for load balance), so pad before anything
            # derives from it — labels, VLM token-type ids, positions and the R3 ids must
            # describe the same rows — with the pad id the sharder masks by; the restore trims
            # the tail back off. round_robin needs none of this: its sharder pads the stream itself.
            if self.packing_samples and self.cp_size > 1 and attention_mask is not None:
                pad = -seqlen % (2 * self.cp_size)
                if pad:
                    sequences = F.pad(sequences, (0, pad), value=pad_id)
                    attention_mask = F.pad(attention_mask, (0, pad))
                    if position_ids is not None:  # None for VLMs: the CP hook builds mRoPE
                        position_ids = F.pad(position_ids, (0, pad))
                    if routed_experts is not None:
                        # -1 = "no captured routing", so RouterReplay keeps the live choice
                        routed_experts = F.pad(routed_experts, (0, pad), value=-1)

            # https://github.com/OpenRLHF/OpenRLHF/issues/217
            rolled_sequences = torch.roll(sequences, shifts=-1, dims=1)
            forward_attention_mask = attention_mask

            if self.is_vlm:
                if mm_inputs:
                    image_token_id = self._image_token_id
                    video_token_id = self._video_token_id
                    if image_token_id is None:
                        raise AttributeError(
                            f"VLM config {type(self._vlm_config).__name__} missing image token id "
                            "(expected one of: image_token_id, image_token_index, img_context_token_id)"
                        )
                    token_type_ids = (sequences == image_token_id).to(torch.int32)
                    if video_token_id is not None:
                        token_type_ids[sequences == video_token_id] = 2
                    # Detect silent vision drop: pixel_values present but no image-context
                    # tokens -> text-only logits while the rollout used vision (policy mismatch).
                    if "pixel_values" in mm_inputs and not getattr(self, "_warned_no_image_tokens", False):
                        n_img = int(token_type_ids.eq(1).sum().item())
                        if n_img == 0:
                            import logging as _logging

                            _logging.getLogger(__name__).warning(
                                f"VLM forward: pixel_values present but no image-context tokens "
                                f"(id={image_token_id}) found in sequences; visual features will "
                                f"be dropped. Check that rollout sequences preserve the image "
                                f"placeholder (collapse / dedup may have removed them)."
                            )
                            self._warned_no_image_tokens = True
                    key = "mm_token_type_ids" if "image_grid_thw" in mm_inputs else "token_type_ids"
                    mm_inputs[key] = token_type_ids
            elif position_ids is None:
                if attention_mask is None:
                    position_ids = torch.arange(seqlen, device=sequences.device).unsqueeze(0).expand(batch, -1)
                else:
                    position_ids = attention_mask.long().cumsum(-1) - 1
                    position_ids.masked_fill_(attention_mask == 0, 1)

            if self.cp_size > 1 and attention_mask is not None:
                # VLM + CP is model-owned: the model's `prepare_model_inputs_for_cp` hook
                # embeds + scatters vision and round-robin-shards the primary inside its own
                # forward; the sharder shards only the aux streams (labels/position_ids).
                # A VLM without the hook can't shard a vision sequence -> fail fast.
                if self.is_vlm:
                    if not hasattr(self.model, "prepare_model_inputs_for_cp"):
                        raise RuntimeError(
                            "VLM + CP requires the model's AutoModel CP hook "
                            "(prepare_model_inputs_for_cp); this model lacks it — run with "
                            "cp_size=1 (use TP/EP for memory)."
                        )
                    # Fail fast when image-placeholder tokens are present but mm_inputs is empty
                    # (rollout dropped the image): get_rope_index would hit image_grid_thw=None
                    # and crash cryptically. Likely cause: a chat agent attaching images only at
                    # a literal <image> marker that a structured-content VLM already rendered away.
                    if not mm_inputs and self._image_token_id is not None:
                        n_img = int((sequences == self._image_token_id).sum().item())
                        if n_img:
                            raise RuntimeError(
                                f"VLM+CP: {n_img} image placeholder token(s) present but no "
                                "multimodal inputs — the rollout dropped the image. Structured-content "
                                "VLMs render <image> to a model placeholder, so agents that interleave "
                                "images at a literal <image> marker attach nothing. Fix the chat agent "
                                "(attach images marker-independently) or use the step runner (geo3k.py)."
                            )

                # One padded [B,S] batch for every CP model. round_robin (omni3/qwen3.6):
                # the sharder takes the aux streams and the model shards its own primary.
                # THD DSA (GLM): the sharder flattens [B,S] to [B*S] and contiguous-shards
                # from seq_lens, matching the recipe's fixed-length+padding CP.
                if self.packing_samples:
                    seq_lens = attention_mask.sum(-1, keepdim=True).to(torch.int32)
                    cp_batch = {
                        "input_ids": sequences,
                        "labels": rolled_sequences,
                        "position_ids": position_ids,
                        "seq_lens": seq_lens,
                        "seq_lens_padded": seq_lens.new_full(seq_lens.shape, sequences.size(1)),
                        "qkv_format": "thd",
                    }
                else:
                    cp_batch = {
                        "input_ids": sequences,
                        "attention_mask": attention_mask,
                        "labels": rolled_sequences,
                        **mm_inputs,
                    }

        # One model-owned sharder for every CP model: the padded [B,S] cp_batch built
        # above (round_robin attention_mask, or THD DSA seq_lens) is sharded here; the
        # gather in `_restore_full_sequence` inverts the layout back to [B,S].
        if cp_batch is not None:
            from nemo_automodel.components.distributed.context_parallel import ContextParallelSharder
            from nemo_automodel.components.utils.model_utils import filter_forward_kwargs

            self._cp_sharder = ContextParallelSharder(
                self.model,
                self.device_mesh,
                cp_batch,
                invoke_pre_embed=True,
                padding_token_id=pad_id,
            )
            # --actor.mtp_loss_coef: the MTP head reads the tokens ahead of each position. AutoModel
            # shifts them in global order before the shard cuts the sequence, as in its own recipes.
            train_mtp = self.training and getattr(self.model, "mtp", None) is not None
            mtp_inputs = self.model.prepare_mtp_inputs_for_cp(cp_batch) if train_mtp else None
            cp_ctx_factory, cp_batch = self._cp_sharder.shard(cp_batch)
            if mtp_inputs is not None:
                shard = self._cp_sharder.shard_token_tensor
                position_dim = mtp_inputs.position_ids_seq_dim
                cp_batch["mtp_per_depth_input_ids"] = tuple(shard(t, seq_dim=1, fill=0) for t in mtp_inputs.input_ids)
                cp_batch["mtp_per_depth_position_ids"] = tuple(
                    shard(t, seq_dim=position_dim, fill=0) for t in mtp_inputs.position_ids
                )
                cp_batch["mtp_per_depth_valid_masks"] = tuple(
                    shard(t, seq_dim=1, fill=False) for t in mtp_inputs.valid_masks
                )
            position_ids = cp_batch.pop("position_ids", None)
            # The sharder pads `labels` with -100, which trips the CUDA gather bounds-check
            # when molt reuses them as log_probs_from_logits targets; clamp to a valid id
            # (trimmed after the gather anyway). IN-PLACE: the CP context shards this tensor
            # at context entry, so a copy would stay full-length and silently misalign.
            rolled_sequences = cp_batch.pop("labels").clamp_min_(0)
            forward_attention_mask = cp_batch.pop("attention_mask", None)
            sequences = cp_batch.pop("input_ids")
            # Residual = THD/media kwargs the sharder/hook produced (cu_seqlens, qkv_format,
            # _glm_dsa_cp_group, a nulled mm_token_type_ids, ...); keep only real forward
            # kwargs, matching AutoModel's recipe (filter_forward_kwargs before model(**batch)).
            mm_inputs = filter_forward_kwargs(self.model, cp_batch)
            cp_forward = True

        # No forward-level torch.autocast: FSDP2's MixedPrecisionPolicy already
        # casts managed params to bf16 for the forward, and an extra autocast would
        # force the fp32-kept MoE gate (gate_precision float32) into bf16 — its
        # degraded scores flip top-k routing vs the engine's fp32 router and inflate
        # vllm_kl on routing-sensitive MoE checkpoints.
        forward_ctx = cp_ctx_factory()
        if cp_context_stack is not None and cp_forward:
            # AutoModel CP train context installs backward hooks, so training
            # code keeps it alive until loss.backward() completes.
            cp_context_stack.enter_context(forward_ctx)
            forward_ctx = nullcontext()

        # R3: replay the rollout's per-token expert selection so the training router
        # picks the same experts (kills routing drift). Ids sharded to this rank's order.
        replay_ctx = nullcontext()
        if routed_experts is not None:
            from nemo_automodel.components.moe.router_replay import RouterReplay

            targets = self._build_routing_targets(routed_experts, indices, cp_forward, pad_to_tokens)
            replay_ctx = RouterReplay.replay(targets)
            # Replay must stay active through the activation-checkpoint recompute in
            # backward, else the recompute reverts to the live router and disagrees with
            # the replayed forward (CheckpointError). Keep it on the caller's stack; the
            # no-grad old-logprob recompute passes no stack -> forward-only.
            if cp_context_stack is not None:
                cp_context_stack.enter_context(replay_ctx)
                replay_ctx = nullcontext()

        with forward_ctx:
            # Always pass sequences as keyword `input_ids`: some VLM forwards
            # declare `pixel_values` first positional, so a bare positional would
            # collide with it. Under CP the model embeds/scatters/shards input_ids
            # in its own forward (no caller-side pre-embed).
            forward_kwargs = dict(
                attention_mask=forward_attention_mask,
                position_ids=position_ids,
                input_ids=sequences,
                **attn_kwargs,
                **mm_inputs,
            )
            if output_hidden_states:
                forward_kwargs["output_hidden_states"] = True
            with replay_ctx:
                output = self.model(**forward_kwargs)
        # AutoModel's custom MoE/LLM models (e.g. Qwen3MoeForCausalLM) return a
        # raw logits Tensor; HF returns a ModelOutput with `.logits`. Normalize.
        output = _normalize_output(output)
        output = attach_nemo_moe_aux_loss(output, self.model)
        return output, rolled_sequences, cp_forward, indices, batch, seqlen
