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

import asyncio
import ctypes
import dataclasses
import inspect
import json
import os
from typing import Any, List, Optional

import ray
import vllm
from packaging import version
from ray.util.placement_group import placement_group
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from molt.trainer.placement import COLOCATED_GPU_SHARE, get_bundle_indices, ray_noset_visible_devices

_MIN_VLLM_VERSION = version.parse("0.21.0")


def _assert_supported_vllm():
    if version.parse(vllm.__version__) < _MIN_VLLM_VERSION:
        raise RuntimeError(f"vLLM >= 0.21.0 is required, got {vllm.__version__}.")


def _format_ray_gpu_ids(gpu_ids) -> str:
    formatted = []
    for gpu_id in gpu_ids:
        try:
            value = float(gpu_id)
        except (TypeError, ValueError):
            formatted.append(str(gpu_id))
            continue
        formatted.append(str(int(value)) if value.is_integer() else str(gpu_id))
    return ",".join(formatted)


def _vllm_worker_num_gpus(backend: Optional[str], actor_num_gpus: int) -> int:
    # With vLLM's ray executor the top-level Ray actor is CPU-only for TP>1,
    # while each child worker still needs one GPU from its placement-group
    # bundle. Keep those resource concepts separate.
    return 1 if backend == "ray" else actor_num_gpus


def _async_engine_arg_names():
    async_engine_args = vllm.AsyncEngineArgs
    if dataclasses.is_dataclass(async_engine_args):
        return {field.name for field in dataclasses.fields(async_engine_args) if field.init}

    try:
        signature = inspect.signature(async_engine_args)
    except (TypeError, ValueError):
        return None

    parameters = signature.parameters.values()
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters):
        return None
    return {
        name
        for name, param in signature.parameters.items()
        if name != "self"
        and param.kind
        in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    }


def _filter_vllm_engine_kwargs(kwargs: dict) -> dict:
    supported_args = _async_engine_arg_names()
    if supported_args is None:
        return dict(kwargs)

    filtered = {key: value for key, value in kwargs.items() if key in supported_args}
    dropped = sorted(set(kwargs) - set(filtered))
    if dropped:
        print(
            "[vLLM] Skipping unsupported AsyncEngineArgs option(s): " + ", ".join(dropped),
            flush=True,
        )
    return filtered


@ray.remote
class RolloutRayActor:
    """Async vLLM-backed actor that exposes generation utilities."""

    def __init__(self, *args, bundle_indices: list = None, **kwargs):
        backend = kwargs.get("distributed_executor_backend")
        num_gpus = kwargs.pop("num_gpus")
        self._configure_device_env(
            backend=backend,
            bundle_indices=bundle_indices,
            worker_num_gpus=kwargs.pop("worker_num_gpus", _vllm_worker_num_gpus(backend, num_gpus)),
        )
        self._configure_vllm_env(kwargs.pop("full_determinism", False), kwargs.pop("reload_mode", "layerwise"))
        # This engine's first weight-transfer rank, counted from the first vLLM worker of all engines.
        self._transfer_rank_offset = kwargs.pop("transfer_rank_offset", 0)

        # Asleep, an engine has freed its weights and KV cache but still holds CUDA contexts, kernels
        # and communication buffers on the GPU. Where the NVIDIA driver can checkpoint a process,
        # sleep() moves those to host memory too.
        self._cuda_checkpoint = None
        if kwargs.pop("cuda_checkpoint", False):
            if hasattr(ctypes.CDLL("libcuda.so.1"), "cuCheckpointProcessLock"):
                from vllm.utils.cuda_process_checkpoint import CudaProcessCheckpoint

                self._cuda_checkpoint = CudaProcessCheckpoint(lambda **event: None)  # its progress events: unused
            else:
                print(
                    "This NVIDIA driver cannot checkpoint a process: asleep, the engine keeps its CUDA state.",
                    flush=True,
                )
        if self._cuda_checkpoint and bundle_indices:  # an engine of several workers (tensor parallel)
            # The NVIDIA driver cannot checkpoint GPU memory that processes share, and that is how the
            # workers all-reduce by default. These are the settings of vLLM's sleep-mode docs for a
            # checkpointed tensor-parallel engine; vLLM's Ray executor copies them to the workers.
            if not kwargs.get("disable_custom_all_reduce"):
                print("Colocated tensor-parallel engine: turning vLLM's custom all-reduce off.", flush=True)
            kwargs["disable_custom_all_reduce"] = True
            # NCCL on one node, with GPU buffers that the engine's sleep suspends.
            os.environ.update(
                NCCL_IB_DISABLE="1", NCCL_CUMEM_ENABLE="1", NCCL_CUMEM_HOST_ENABLE="0", NCCL_NVLS_ENABLE="0"
            )
            # All-reduce through FlashInfer's trtllm backend, without symmetric memory or PCIe IPC.
            os.environ.update(
                VLLM_ALLREDUCE_USE_SYMM_MEM="0",
                VLLM_USE_NCCL_SYMM_MEM="0",
                VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC="0",
                VLLM_FLASHINFER_ALLREDUCE_BACKEND="trtllm",
            )

        self.kwargs = kwargs

        engine_args = vllm.AsyncEngineArgs(*args, **_filter_vllm_engine_kwargs(self.kwargs))
        self.llm = vllm.AsyncLLMEngine.from_engine_args(engine_args)
        print("vLLM AsyncLLMEngine constructed", flush=True)

    async def ready(self) -> bool:
        """Confirm Ray actor construction has completed."""
        return True

    async def serve_openai(self, host: str = "0.0.0.0", port: int = 0) -> str:
        """Mount vLLM's OpenAI API server on THIS engine and return its URL.

        The router (vllm-router) fronts these per-engine servers for generation; we keep
        ``self.llm`` in the actor so weight sync (the methods below) is untouched and bypasses
        the router. Uvicorn runs on the actor's OWN event loop (shared with the AsyncLLM engine —
        no extra process), same pattern as the chat server. The client sends token ids and
        sampling parameters with each request; the server just serves ``self.llm``.
        """
        import uvicorn
        from vllm.entrypoints.openai import api_server as _api

        try:  # the serve CLI moved: entrypoints.common since vLLM 0.33, entrypoints.launchers in 0.29-0.32
            from vllm.entrypoints.common.cli_args import make_arg_parser
        except ImportError:
            try:
                from vllm.entrypoints.launchers.cli_args import make_arg_parser
            except ImportError:
                from vllm.entrypoints.openai.cli_args import make_arg_parser
        try:  # location moved across vLLM versions (utils.argparse_utils -> entrypoints.utils)
            from vllm.utils.argparse_utils import FlexibleArgumentParser
        except ImportError:
            from vllm.entrypoints.utils import FlexibleArgumentParser

        args = make_arg_parser(FlexibleArgumentParser()).parse_args([])
        args.model = self.kwargs.get("model")
        args.served_model_name = ["policy"]  # clients request model="policy"
        # vLLM 0.30 registers the token-in/out routes the router uses (/inference/v1/generate,
        # /v1/chat/completions/render) only behind this flag; older versions have no such attribute.
        if hasattr(args, "enable_scale_out"):
            args.enable_scale_out = True
        args.host, args.port = host, port

        supported_tasks = await self.llm.get_supported_tasks()
        model_config = self.llm.model_config
        # build_app / init_app_state signatures vary across vLLM versions; try the
        # newer (args, supported_tasks, model_config) form, fall back to (args).
        try:
            app = _api.build_app(args, supported_tasks, model_config)
        except TypeError:
            app = _api.build_app(args)
        try:  # supported_tasks arg was added in a later vLLM; fall back to the 3-arg form
            await _api.init_app_state(self.llm, app.state, args, supported_tasks)
        except TypeError:
            await _api.init_app_state(self.llm, app.state, args)

        config = uvicorn.Config(app, host=host, port=port, log_level="warning")
        server = uvicorn.Server(config)
        # vLLM's error handlers (e.g. the disagg /inference/v1/generate path) reach for
        # ``app.state.server`` to terminate on a fatal engine error; the standard run_server
        # launcher sets it, but we mount uvicorn ourselves, so set it here too (else a real
        # GenerationError gets masked by "'State' object has no attribute 'server'").
        app.state.server = server
        self._server_task = asyncio.create_task(server.serve())
        while not server.started:  # wait for the OS-assigned port to bind
            await asyncio.sleep(0.1)
        actual_port = server.servers[0].sockets[0].getsockname()[1]
        self._server_url = f"http://{ray.util.get_node_ip_address()}:{actual_port}"
        print(f"vLLM OpenAI server up at {self._server_url}", flush=True)
        return self._server_url

    def _configure_device_env(self, backend, bundle_indices, worker_num_gpus):
        if backend == "ray":
            # vLLM's Ray executor launches child workers from the placement
            # group bundles, so the parent rollout actor must not inherit a
            # narrowed device list from Ray.
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        elif ray_noset_visible_devices():
            # We need to set CUDA_VISIBLE_DEVICES to the ray assigned GPU
            # when the distributed_executor_backend is not ray and Ray's
            # CUDA visible-device management is disabled.
            visible_devices = _format_ray_gpu_ids(ray.get_gpu_ids())
            if visible_devices:
                os.environ["CUDA_VISIBLE_DEVICES"] = visible_devices

        if bundle_indices is not None:
            os.environ["VLLM_RAY_PER_WORKER_GPUS"] = str(worker_num_gpus)
            os.environ["VLLM_RAY_BUNDLE_INDICES"] = ",".join(map(str, bundle_indices))
            print(f"creating LLM with bundle_indices={bundle_indices}")

    def _configure_vllm_env(self, full_determinism: bool, reload_mode: str):
        _assert_supported_vllm()
        # Without this switch vLLM refuses to pickle what it sends to the engine process, such as the
        # function sleep() runs on the workers.
        os.environ["VLLM_ALLOW_INSECURE_SERIALIZATION"] = "1"
        os.environ["VLLM_RELOAD_MODE"] = reload_mode  # --vllm.reload_mode

        if full_determinism:
            # https://github.com/vllm-project/vllm/blob/effc5d24fae10b29996256eb7a88668ff7941aed/examples/offline_inference/reproduciblity.py#L11
            os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

        # The engine process vLLM spawns finds this Ray cluster through RAY_ADDRESS (its Ray executor
        # places the workers on it).
        if not os.environ.get("RAY_ADDRESS"):
            from ray._private.worker import global_worker

            os.environ["RAY_ADDRESS"] = global_worker.gcs_client.address

    # vLLM's weight-update control plane (vLLM docs: training/weight_updates), with AsyncLLM's own
    # signatures: the trainer's transfer engine drives these through a RayVLLMWeightSyncClient, and
    # pauses the engines around its handshake and around every update unless they already are.
    async def init_weight_transfer_engine(self, request):
        # molt's engines are separate vLLM instances, each numbering its workers from zero: this
        # one's workers take the transfer ranks after those of the engines before it. The IPC
        # backend has no ranks: each worker reads the handle of its own GPU.
        if "rank_offset" in request.init_info:
            request.init_info["rank_offset"] += self._transfer_rank_offset
        await self.llm.init_weight_transfer_engine(request)

    async def start_weight_update(self):
        # The reload rewrites the weights in place, so a step during the update would be a bug.
        assert await self.llm.is_paused(), "start_weight_update needs pause_generation first"
        await self.llm.start_weight_update()

    async def start_draft_weight_update(self):
        # The same update, written into the draft model: the MTP head of --actor.mtp_loss_coef or the
        # DFlash 2 drafter of --actor.dflash_lr.
        assert await self.llm.is_paused(), "start_draft_weight_update needs pause_generation first"
        await self.llm.start_draft_weight_update()

    async def update_weights(self, request):
        await self.llm.update_weights(request)

    async def finish_weight_update(self):
        await self.llm.finish_weight_update()

    async def update_weight_version(self, version: str):
        # vLLM returns it with every token sampled from here on (the reply's weight_versions).
        await self.llm.update_weight_version(version)

    # vLLM's weight checker, for --train.check_weight_update_equal.
    async def weight_checksums(self) -> dict:
        """SHA-256 of every parameter on every worker of this engine, keyed by worker and name."""
        return {key: digest for worker in await self.llm.compute_weight_checksums() for key, digest in worker.items()}

    async def pause_generation(self, mode: str = "keep", clear_cache: bool = True):
        await self.llm.pause_generation(mode=mode, clear_cache=clear_cache)

    async def resume_generation(self):
        await self.llm.resume_generation()

    async def is_paused(self) -> bool:
        return await self.llm.is_paused()

    # --train.colocate_all_models: the engine shares its GPUs with the FSDP models and sleeps in their turn.
    async def sleep(self, drop_weights: bool = False):
        """Pause like ``pause_generation`` and give up the GPU memory. Requests in flight are kept and
        continue after the wake-up, from a KV cache that is computed again.

        The weights wait in CPU memory (vLLM's sleep level 1). With ``drop_weights`` they are
        discarded (level 2): for a sleep that ends with a weight sync that rewrites all of them.
        After either, where it can, the NVIDIA driver checkpoints the worker processes, which takes
        their CUDA contexts, kernels and communication buffers off the GPU as well.
        """
        await self.llm.sleep(level=2 if drop_weights else 1, mode="keep")
        if self._cuda_checkpoint:
            pids = await self.llm.collective_rpc(lambda worker: os.getpid())
            await asyncio.to_thread(self._cuda_checkpoint.suspend, pids)

    async def wake_up(self, tags=None):
        """Bring ``tags`` ("weights", "kv_cache") back to the GPU, or with None whatever is still
        asleep. Generation resumes once nothing is."""
        if self._cuda_checkpoint:
            await asyncio.to_thread(self._cuda_checkpoint.resume)  # a no-op unless checkpointed
        await self.llm.wake_up(tags)

    async def reset_prefix_cache(self):
        """Invalidate the prefix KV cache after a weight sync, for the running requests and any
        external KV connector too: a cached prefix would replay the previous policy and silently
        corrupt the rollout log-probs. A keep-mode pause is no substitute: vLLM versions differ on
        whether it clears anything. vLLM returns False when it refuses, which is reported here."""
        import inspect

        supported = inspect.signature(self.llm.reset_prefix_cache).parameters
        kwargs = {name: True for name in ("reset_running_requests", "reset_connector") if name in supported}
        if await self.llm.reset_prefix_cache(**kwargs) is False:
            print("[refit] WARNING: vLLM refused to reset the prefix cache; rollout may reuse stale KV", flush=True)


def create_vllm_engines(
    num_engines: int,
    tensor_parallel_size: int,
    pretrain: str,
    seed: int,
    full_determinism: bool,
    enforce_eager: bool,
    max_model_len: int,
    gpu_memory_utilization=0.95,
    logprobs_mode="processed_logprobs",  # None: vLLM's default, the raw log-probs
    max_images_per_prompt: int = 0,
    mm_encoder_attn_backend: Optional[str] = None,
    gdn_prefill_backend: Optional[str] = None,
    attention_backend: Optional[str] = None,
    moe_backend: Optional[str] = None,
    mamba_ssm_cache_dtype: Optional[str] = None,
    distributed_executor_backend: Optional[str] = None,
    enable_expert_parallel: bool = False,
    disable_custom_all_reduce: bool = False,
    enable_prefix_caching: bool = False,
    enable_chunked_prefill: Optional[bool] = None,
    max_num_batched_tokens: Optional[int] = None,
    async_scheduling: Optional[bool] = None,
    decode_context_parallel_size: int = 1,
    dtype: str = "bfloat16",
    block_size: Optional[int] = None,
    mtp_num_speculative_tokens: int = 0,
    dflash_model: Optional[str] = None,
    enable_return_routed_experts: bool = False,
    pipeline_parallel_size: int = 1,
    data_parallel_size: int = 1,
    max_logprobs: int = 0,
    reload_mode: str = "layerwise",
    shared_pg=None,
):
    """Spin up a set of vLLM Ray actors on a placement group.

    By default the engines get GPUs of their own, on a fresh placement group. Under
    --train.colocate_all_models ``shared_pg`` is the FSDP actor's group of one-GPU bundles: each
    engine worker takes a slice of one of its GPUs, sleeps in the FSDP models' turn (sleep mode),
    and receives the weights over CUDA IPC, vLLM's transfer backend for a trainer on the same GPU.
    Where the NVIDIA driver can checkpoint a process, the sleeping workers hold no GPU memory at all.

    With the ``ray`` executor an engine can span nodes (for example TP=16 with
    ``--vllm.enable_expert_parallel`` over two 8-GPU nodes): each of its TP*PP workers takes a
    one-GPU bundle, and vLLM gets a node-grouped slice of them (``VLLM_RAY_BUNDLE_INDICES``, see
    ``get_bundle_indices``). ``mp`` and ``uni`` engines stay on one node: a Ray bundle cannot span
    nodes.

    vLLM has no expert-parallel size of its own: ``EP = TP * DP``. ``data_parallel_size`` > 1 needs
    the ``mp`` executor, whose one actor owns the engine's TP*DP GPUs while vLLM starts the DP
    replicas as local processes; vLLM's ray DP backend would allocate placement groups of its own.
    """
    _assert_supported_vllm()

    gpus_per_engine = tensor_parallel_size * pipeline_parallel_size * data_parallel_size
    # Default executor: uni for a one-GPU engine, mp for data parallelism, ray for the rest.
    distributed_executor_backend = distributed_executor_backend or (
        "uni" if gpus_per_engine == 1 else "mp" if data_parallel_size > 1 else "ray"
    )
    if distributed_executor_backend not in {"uni", "ray", "mp"}:
        raise ValueError(
            "vllm.distributed_executor_backend must be one of {'uni', 'ray', 'mp'}, "
            f"got {distributed_executor_backend!r}."
        )
    if distributed_executor_backend == "uni" and tensor_parallel_size != 1:
        raise ValueError("vLLM backend 'uni' only supports tensor_parallel_size=1; use 'ray' or 'mp' for TP > 1.")
    # Pipeline stages sit on separate one-GPU bundles, which only the ray executor lays out.
    if pipeline_parallel_size > 1 and distributed_executor_backend != "ray":
        raise ValueError("vLLM pipeline_parallel_size > 1 requires the 'ray' executor backend.")
    if data_parallel_size > 1 and distributed_executor_backend != "mp":
        raise ValueError(
            "vLLM data_parallel_size > 1 requires the 'mp' executor (single-node); the ray "
            "DP backend allocates its own placement groups and collides with molt's."
        )
    if data_parallel_size > 1 and pipeline_parallel_size > 1:
        raise ValueError(
            "vLLM data_parallel_size > 1 (single-node mp) cannot combine with pipeline_parallel_size > 1."
        )
    colocated = shared_pg is not None
    if colocated and distributed_executor_backend == "mp":
        # An mp engine is one Ray actor holding all its GPUs, and no one-GPU bundle can place it.
        raise ValueError(
            "--train.colocate_all_models needs the 'uni' or 'ray' vLLM executor: one worker per actor GPU. "
            "The 'mp' executor (and with it --vllm.data_parallel_size > 1) is not supported."
        )
    num_gpus = gpus_per_engine if distributed_executor_backend == "mp" else int(gpus_per_engine == 1)
    worker_num_gpus = _vllm_worker_num_gpus(distributed_executor_backend, num_gpus)
    if colocated:
        # What the FSDP actors in the same GPU bundles ask Ray for. A single-GPU engine is its own
        # worker; a larger one holds no GPU itself, its workers do.
        num_gpus = COLOCATED_GPU_SHARE if gpus_per_engine == 1 else 0
        worker_num_gpus = COLOCATED_GPU_SHARE

    # What every engine is started with; the loop below adds what differs from engine to engine.
    actor_kwargs = {
        "model": pretrain,
        "enforce_eager": enforce_eager,
        "weight_transfer_config": {"backend": "ipc" if colocated else "nccl"},
        # Colocated engines sleep through every training step, and what a sleeping engine keeps on
        # the GPU is taken from the trainer: its CUDA graphs and NCCL buffers leave as well.
        "enable_sleep_mode": colocated,
        "sleep_mode_offload_cudagraph": colocated,
        "enable_nccl_comm_suspend": colocated,
        "tensor_parallel_size": tensor_parallel_size,
        "pipeline_parallel_size": pipeline_parallel_size,
        "distributed_executor_backend": distributed_executor_backend,
        "max_model_len": max_model_len,
        "enable_prefix_caching": enable_prefix_caching,
        "decode_context_parallel_size": decode_context_parallel_size,
        "dtype": dtype,
        "trust_remote_code": True,
        "full_determinism": full_determinism,
        "reload_mode": reload_mode,
        "gpu_memory_utilization": gpu_memory_utilization,
        "num_gpus": num_gpus,
        "worker_num_gpus": worker_num_gpus,
    }

    if max_images_per_prompt > 0:
        actor_kwargs["limit_mm_per_prompt"] = {"image": max_images_per_prompt}
        # Disable vLLM's mm preprocessor cache for VLM rollouts. The cache
        # keys image features by content hash; after each weight broadcast
        # cached entries become stale and the engine asserts on cache-miss
        # (`mm_receiver_cache.get_and_update_item -> Expected a cached item`).
        # Cost is recomputing image features per request — fine since the
        # vision encoder is frozen and cheap relative to LM forward.
        actor_kwargs["mm_processor_cache_gb"] = 0

    # Pass-through only when the caller (or CLI) chose an explicit value, so
    # vLLM's own None→auto resolution (see config/vllm.py:844 for async,
    # config/scheduler.py:84 for chunked_prefill) stays the source of truth
    # for the unset case.
    if enable_chunked_prefill is not None:
        actor_kwargs["enable_chunked_prefill"] = enable_chunked_prefill
    if max_num_batched_tokens is not None:
        actor_kwargs["max_num_batched_tokens"] = max_num_batched_tokens
    if async_scheduling is not None:
        actor_kwargs["async_scheduling"] = async_scheduling

    if mm_encoder_attn_backend:
        actor_kwargs["mm_encoder_attn_backend"] = mm_encoder_attn_backend

    if gdn_prefill_backend:
        actor_kwargs["gdn_prefill_backend"] = gdn_prefill_backend

    if attention_backend:
        actor_kwargs["attention_backend"] = attention_backend

    if moe_backend:
        actor_kwargs["moe_backend"] = moe_backend

    if block_size:
        actor_kwargs["block_size"] = block_size

    if mamba_ssm_cache_dtype:
        actor_kwargs["mamba_ssm_cache_dtype"] = mamba_ssm_cache_dtype

    if enable_expert_parallel:
        actor_kwargs["enable_expert_parallel"] = True

    if disable_custom_all_reduce:
        actor_kwargs["disable_custom_all_reduce"] = True

    if data_parallel_size > 1:
        actor_kwargs["data_parallel_size"] = data_parallel_size
        actor_kwargs["data_parallel_backend"] = "mp"

    if enable_return_routed_experts:
        # R3: make vLLM return the router's per-token top-k expert ids so the
        # training forward can replay the exact rollout routing (RouterReplay).
        actor_kwargs["enable_return_routed_experts"] = True

    if logprobs_mode:
        # vLLM's default "raw_logprobs" are taken before temperature scaling. The trainer recomputes
        # the log-probs at the rollout temperature, so what it compares them with (IS correction,
        # KL to the rollout policy, score centering) needs "processed_logprobs".
        actor_kwargs["logprobs_mode"] = logprobs_mode
    if max_logprobs > 20:  # score centering records top-k per token; raise vLLM's default cap of 20
        actor_kwargs["max_logprobs"] = max_logprobs

    # method="mtp" makes vLLM build the draft from the checkpoint's own MTP head; a bare token count
    # would mean a separate draft model. The head shares the embeddings and the LM head with the
    # policy, so it follows it. Its own block stays at the checkpoint's weights unless
    # --actor.mtp_loss_coef trains it, in which case every weight sync sends it too.
    if mtp_num_speculative_tokens and mtp_num_speculative_tokens > 0:
        actor_kwargs["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": mtp_num_speculative_tokens,
        }
    elif dflash_model:
        # A DFlash 2 drafter is a model of its own that drafts one block per step. The block's first
        # position holds the last accepted token, so vLLM takes one speculative token less than the
        # block. The drafter reads text only, hence the language-model-only engine.
        with open(os.path.join(dflash_model, "config.json")) as f:
            draft_block = json.load(f)["block_size"]
        actor_kwargs["speculative_config"] = {
            "method": "dflash",
            "model": dflash_model,
            "num_speculative_tokens": draft_block - 1,
        }
        actor_kwargs["language_model_only"] = True
    if "speculative_config" in actor_kwargs and colocated:
        # The engines discard their weights when they sleep through a training step. The sync rewrites
        # the policy's, and the draft's only when it is trained: keep the draft's own weights.
        actor_kwargs["sleep_preserve_parameter_names"] = ["draft.*"]

    # mp: one bundle holding all the GPUs of an engine. Otherwise one-GPU bundles, one per worker, so
    # that a ray engine can span nodes. Neither the bundles nor the actors (num_cpus=0) reserve CPU:
    # with many small bundles a CPU request can leave the group infeasible while GPUs are free.
    engine_pg = shared_pg
    if not colocated:
        if distributed_executor_backend == "mp":
            bundles = [{"GPU": gpus_per_engine} for _ in range(num_engines)]
        else:
            bundles = [{"GPU": 1} for _ in range(num_engines * gpus_per_engine)]
        engine_pg = placement_group(bundles, strategy="PACK")
        ray.get(engine_pg.ready())

    bundle_nodes = ray.util.placement_group_table(engine_pg)["bundles_to_node_id"] if colocated else {}
    vllm_engines = []
    for i in range(num_engines):
        bundle_indices = None
        if gpus_per_engine > 1 and distributed_executor_backend == "ray":
            # Node-grouped slice for engine i (TP*PP GPUs). PACK fills node-by-node,
            # so vLLM keeps each PP stage's TP group on one node (intra-node NVLink
            # all-reduce) and pipelines stages across nodes.
            bundle_indices = get_bundle_indices(engine_pg, i, gpus_per_engine)
        # The NVIDIA driver checkpoints processes of its own node only, so an engine's workers are
        # checkpointed in their sleep when they are all on one node.
        cuda_checkpoint = colocated and len({bundle_nodes[bundle] for bundle in bundle_indices or [i]}) == 1

        scheduling_strategy = PlacementGroupSchedulingStrategy(
            placement_group=engine_pg,
            placement_group_capture_child_tasks=True,
            placement_group_bundle_index=bundle_indices[0] if bundle_indices else i,
        )
        vllm_engines.append(
            RolloutRayActor.options(num_cpus=0, num_gpus=num_gpus, scheduling_strategy=scheduling_strategy).remote(
                **actor_kwargs,
                seed=seed + i,
                bundle_indices=bundle_indices,
                cuda_checkpoint=cuda_checkpoint,
                transfer_rank_offset=i * gpus_per_engine,
            )
        )

    # Ray returns actor handles before async actor initialization completes.
    # Block here so FSDP rank 0 does not open the trainer<->vLLM weight-sync
    # TCPStore while vLLM worker collectives are still queued behind startup.
    ray.get([engine.ready.remote() for engine in vllm_engines])

    return vllm_engines


def batch_vllm_engine_call(engines: List[Any], method_name: str, *args, rank_0_only: bool = True, **kwargs):
    """Call ``method_name`` on every engine and return their results.

    With ``rank_0_only`` (the default), among the ranks of a distributed trainer only rank 0 makes
    the call; the others return None.
    """
    import torch

    if torch.distributed.is_initialized() and rank_0_only and torch.distributed.get_rank() != 0:
        return None

    refs = []
    for engine in engines:
        method = getattr(engine, method_name)
        refs.append(method.remote(*args, **kwargs))
    return ray.get(refs)
