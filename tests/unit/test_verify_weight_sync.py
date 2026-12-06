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

"""`--train.check_weight_update_equal`: the digests vLLM reports before and after a sync must agree."""

from types import SimpleNamespace

import pytest

from molt.trainer.workers import policy_actor
from molt.trainer.workers.policy_actor import PolicyTrainer

LOADED = {"dp0:pp0:pcp0:tp0:model.w": "aa", "dp0:pp0:pcp0:tp0:model.b": "bb"}


def _verify(monkeypatch, loaded: dict, synced: dict, colocate: bool = False) -> list:
    """Run the check on one engine that reports `loaded` before the sync and `synced` after it.
    Returns what the check asked of the engine, in order."""
    checksums = iter([[loaded], [synced]])
    calls = []

    def engine_call(engines, method, *args):
        calls.append((method, *args))
        return next(checksums) if method == "weight_checksums" else None

    monkeypatch.setattr(policy_actor, "batch_vllm_engine_call", engine_call)
    trainer = PolicyTrainer.__new__(PolicyTrainer)
    trainer.args = SimpleNamespace(train=SimpleNamespace(colocate_all_models=colocate))
    trainer.vllm_engines = [object()]
    trainer.broadcast_to_vllm = lambda: calls.append(("sync",))
    trainer.verify_weight_sync()
    return calls


def test_passes_when_the_sync_reproduces_every_digest(monkeypatch):
    calls = _verify(monkeypatch, LOADED, dict(LOADED))
    assert [c[0] for c in calls] == [
        "pause_generation",
        "weight_checksums",
        "zero_weights",
        "sync",
        "weight_checksums",
        "resume_generation",
    ]


def test_colocated_engines_are_checked_asleep_with_only_their_weights_back(monkeypatch):
    """The actor is on the GPUs, so the engines sleep: the check wakes their weights and leaves the rest
    to the handover that follows it. The sync it proves is the one a colocated step makes."""
    calls = _verify(monkeypatch, LOADED, dict(LOADED), colocate=True)
    assert calls == [
        ("wake_up", ["weights"]),
        ("weight_checksums",),
        ("zero_weights",),
        ("sync",),
        ("weight_checksums",),
    ]


def test_fails_on_a_tensor_with_another_digest(monkeypatch):
    with pytest.raises(RuntimeError, match="1 of 2 .*engine 0 dp0:pp0:pcp0:tp0:model.w"):
        _verify(monkeypatch, LOADED, {**LOADED, "dp0:pp0:pcp0:tp0:model.w": "00"})


def test_fails_on_a_tensor_missing_after_the_sync(monkeypatch):
    with pytest.raises(RuntimeError, match="engine 0 dp0:pp0:pcp0:tp0:model.b"):
        _verify(monkeypatch, LOADED, {"dp0:pp0:pcp0:tp0:model.w": "aa"})


def test_fails_when_vllm_reports_no_digests(monkeypatch):
    with pytest.raises(RuntimeError, match="no weight checksums"):
        _verify(monkeypatch, {}, {})
