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

import asyncio
import inspect
import os
import sys
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest


def _install_vllm_test_stub():
    vllm = ModuleType("vllm")
    vllm.__version__ = "0.21.0"

    @dataclass
    class AsyncEngineArgs:
        model: str
        dtype: str = "auto"
        enforce_eager: bool = False

    vllm.AsyncEngineArgs = AsyncEngineArgs
    vllm.AsyncLLMEngine = object

    inputs = ModuleType("vllm.inputs")

    class TokensPrompt(dict):
        pass

    inputs.TokensPrompt = TokensPrompt

    utils = ModuleType("vllm.utils")
    utils.random_uuid = lambda: "test-request-id"

    sys.modules["vllm"] = vllm
    sys.modules["vllm.inputs"] = inputs
    sys.modules["vllm.utils"] = utils


try:
    import vllm.inputs  # noqa: F401
except Exception:
    _install_vllm_test_stub()

import molt.trainer.vllm.vllm_engine as vllm_engine  # noqa: E402


def test_vllm_ray_executor_uses_worker_gpu_even_when_actor_is_cpu_only():
    assert vllm_engine._vllm_worker_num_gpus("ray", 0) == 1
    assert vllm_engine._vllm_worker_num_gpus("mp", 8) == 8
    assert vllm_engine._vllm_worker_num_gpus("uni", 1) == 1


def test_format_ray_gpu_ids_keeps_all_visible_devices():
    assert vllm_engine._format_ray_gpu_ids([0.0, 2.0]) == "0,2"
    assert vllm_engine._format_ray_gpu_ids(["GPU-abc"]) == "GPU-abc"


def test_filter_vllm_engine_kwargs_drops_unsupported_optional_args(monkeypatch):
    @dataclass
    class FakeAsyncEngineArgs:
        model: str
        dtype: str = "auto"
        enforce_eager: bool = False

    monkeypatch.setattr(vllm_engine.vllm, "AsyncEngineArgs", FakeAsyncEngineArgs)

    filtered = vllm_engine._filter_vllm_engine_kwargs(
        {
            "model": "model-path",
            "dtype": "bfloat16",
            "gdn_prefill_backend": "triton",
        }
    )

    assert filtered == {"model": "model-path", "dtype": "bfloat16"}


def test_filter_vllm_engine_kwargs_keeps_speculative_config(monkeypatch):
    # MTP rollout passes speculative_config; it is a real AsyncEngineArgs field,
    # so it must survive the whitelist filter (not be dropped like unknown kwargs).
    @dataclass
    class FakeAsyncEngineArgs:
        model: str
        dtype: str = "auto"
        speculative_config: object = None

    monkeypatch.setattr(vllm_engine.vllm, "AsyncEngineArgs", FakeAsyncEngineArgs)

    filtered = vllm_engine._filter_vllm_engine_kwargs(
        {"model": "m", "speculative_config": {"num_speculative_tokens": 1}}
    )

    assert filtered == {"model": "m", "speculative_config": {"num_speculative_tokens": 1}}


def test_filter_vllm_engine_kwargs_keeps_disable_custom_all_reduce(monkeypatch):
    # --vllm.disable_custom_all_reduce threads through as this kwarg; it is a real
    # AsyncEngineArgs field, so it must survive the whitelist filter (a rename/typo
    # would otherwise let it be silently dropped -> flag becomes a no-op).
    @dataclass
    class FakeAsyncEngineArgs:
        model: str
        disable_custom_all_reduce: bool = False

    monkeypatch.setattr(vllm_engine.vllm, "AsyncEngineArgs", FakeAsyncEngineArgs)

    filtered = vllm_engine._filter_vllm_engine_kwargs({"model": "m", "disable_custom_all_reduce": True})

    assert filtered == {"model": "m", "disable_custom_all_reduce": True}


def test_ray_visible_device_flag_is_cuda_only():
    assert vllm_engine.ray_noset_visible_devices({"RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1"})
    assert not vllm_engine.ray_noset_visible_devices({"RAY_EXPERIMENTAL_NOSET_OTHER_VISIBLE_DEVICES": "1"})


def test_rollout_ray_actor_init_is_synchronous():
    """Ray actor constructors are synchronous; an async __init__ would not be awaited."""
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    assert not inspect.iscoroutinefunction(actor_cls.__init__)


def test_engine_takes_the_transfer_ranks_after_the_engines_before_it():
    """Each engine is its own vLLM instance and numbers its workers from zero; in the shared
    weight-transfer group engine i's workers follow those of engines 0..i-1."""
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    received = []

    class Llm:
        async def init_weight_transfer_engine(self, request):
            received.append(request.init_info)

    actor = actor_cls.__new__(actor_cls)
    actor.llm, actor._transfer_rank_offset = Llm(), 8  # the third engine of TP=4 engines
    asyncio.run(actor.init_weight_transfer_engine(SimpleNamespace(init_info={"rank_offset": 1, "world_size": 13})))
    assert received == [{"rank_offset": 9, "world_size": 13}]


def test_engine_leaves_a_rankless_transfer_handshake_alone():
    """CUDA IPC (--train.colocate_all_models) has no transfer ranks: each worker reads the handle of its GPU."""
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    received = []

    class Llm:
        async def init_weight_transfer_engine(self, request):
            received.append(request.init_info)

    actor = actor_cls.__new__(actor_cls)
    actor.llm, actor._transfer_rank_offset = Llm(), 8
    asyncio.run(actor.init_weight_transfer_engine(SimpleNamespace(init_info={"packed": True})))
    assert received == [{"packed": True}]


def test_engine_takes_the_pause_calls_of_vllms_weight_transfer_engine():
    """vLLM's trainer-side transfer engine pauses the engines itself, around its handshake and around
    every update, unless they already are: it calls these on the actor with AsyncLLM's own arguments."""
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    paused = []

    class Llm:
        async def is_paused(self):
            return bool(paused)

        async def pause_generation(self, **kwargs):
            paused.append(kwargs)

    actor = actor_cls.__new__(actor_cls)
    actor.llm = Llm()
    assert asyncio.run(actor.is_paused()) is False
    asyncio.run(actor.pause_generation(mode="keep", clear_cache=True))
    asyncio.run(actor.pause_generation())  # molt's own pause, around the weight-update check
    assert paused == [{"mode": "keep", "clear_cache": True}] * 2
    assert asyncio.run(actor.is_paused()) is True


def test_colocated_engine_sleeps_with_its_requests_kept_and_wakes_by_tag():
    """Every sleep keeps the requests in flight (partial rollout). It keeps a CPU copy of the weights
    unless told that a weight sync follows; the wake-up brings back what it is asked for."""
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    calls = []

    class Llm:
        async def sleep(self, **kwargs):
            calls.append(("sleep", kwargs))

        async def wake_up(self, tags):
            calls.append(("wake_up", tags))

    actor = actor_cls.__new__(actor_cls)
    actor.llm, actor._cuda_checkpoint = Llm(), None
    asyncio.run(actor.sleep())
    asyncio.run(actor.sleep(drop_weights=True))
    asyncio.run(actor.wake_up(["weights"]))
    asyncio.run(actor.wake_up())
    assert calls == [
        ("sleep", {"level": 1, "mode": "keep"}),
        ("sleep", {"level": 2, "mode": "keep"}),
        ("wake_up", ["weights"]),
        ("wake_up", None),
    ]


def test_sleeping_engine_workers_are_checkpointed_and_restored_before_any_wake_up():
    """Once asleep, the worker processes leave the GPU through the NVIDIA driver's process checkpoint. They
    return before anything is woken, since a checkpointed process cannot run a CUDA call."""
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    calls = []

    class Llm:
        async def sleep(self, **kwargs):
            calls.append("sleep")

        async def wake_up(self, tags):
            calls.append(("wake_up", tags))

        async def collective_rpc(self, method):
            return [method(None), 4242]  # one pid per worker

    class Checkpoint:
        def suspend(self, pids):
            calls.append(("checkpoint", pids))

        def resume(self):
            calls.append("restore")

    actor = actor_cls.__new__(actor_cls)
    actor.llm, actor._cuda_checkpoint = Llm(), Checkpoint()
    asyncio.run(actor.sleep(drop_weights=True))
    asyncio.run(actor.wake_up(["weights"]))
    assert calls == ["sleep", ("checkpoint", [os.getpid(), 4242]), "restore", ("wake_up", ["weights"])]


def test_only_colocated_engines_on_one_node_checkpoint_their_workers(monkeypatch):
    """The NVIDIA driver's checkpoint call reaches the processes of its own node, so an engine whose workers
    span nodes sleeps without it. Engines on GPUs of their own never sleep."""
    created = []

    class Actor:
        @staticmethod
        def options(**_):
            ready = SimpleNamespace(remote=lambda: None)
            return SimpleNamespace(remote=lambda **kwargs: created.append(kwargs) or SimpleNamespace(ready=ready))

    monkeypatch.setattr(vllm_engine, "_assert_supported_vllm", lambda: None)
    monkeypatch.setattr(vllm_engine, "RolloutRayActor", Actor)
    monkeypatch.setattr(vllm_engine, "PlacementGroupSchedulingStrategy", lambda **_: None)
    monkeypatch.setattr(vllm_engine, "placement_group", lambda *_, **__: SimpleNamespace(ready=lambda: None))
    monkeypatch.setattr(vllm_engine, "get_bundle_indices", lambda pg, i, n: list(range(i * n, (i + 1) * n)))
    monkeypatch.setattr(vllm_engine.ray, "get", lambda refs: refs)
    nodes = {"bundles_to_node_id": {0: "a", 1: "a", 2: "a", 3: "b"}}
    monkeypatch.setattr(vllm_engine.ray.util, "placement_group_table", lambda pg: nodes)

    def engines(**kwargs):
        created.clear()
        vllm_engine.create_vllm_engines(
            2, 2, "model", 0, False, False, 4096, distributed_executor_backend="ray", **kwargs
        )
        return [actor_kwargs["cuda_checkpoint"] for actor_kwargs in created]

    assert engines(shared_pg=object()) == [True, False]
    assert engines() == [False, False]


def test_colocated_engines_refuse_the_mp_executor(monkeypatch):
    """An mp engine is one Ray actor over several GPUs, which the actor's one-GPU bundles cannot place."""
    monkeypatch.setattr(vllm_engine, "_assert_supported_vllm", lambda: None)
    with pytest.raises(ValueError, match="colocate_all_models needs the 'uni' or 'ray' vLLM executor"):
        vllm_engine.create_vllm_engines(
            1, 4, "model", 0, False, False, 4096, distributed_executor_backend="mp", shared_pg=object()
        )


def test_reload_mode_reaches_vllm_through_its_environment_variable(monkeypatch):
    """--vllm.reload_mode is vLLM's VLLM_RELOAD_MODE, set in the engine actor's own process."""
    for name in ("VLLM_RELOAD_MODE", "VLLM_ALLOW_INSECURE_SERIALIZATION", "RAY_ADDRESS"):
        monkeypatch.setenv(name, "set by the test")  # restored afterwards; RAY_ADDRESS skips the Ray lookup
    monkeypatch.setattr(vllm_engine, "_assert_supported_vllm", lambda: None)
    actor_cls = getattr(vllm_engine.RolloutRayActor, "__ray_actor_class__", vllm_engine.RolloutRayActor)
    actor_cls.__new__(actor_cls)._configure_vllm_env(full_determinism=False, reload_mode="auto")
    assert os.environ["VLLM_RELOAD_MODE"] == "auto"
