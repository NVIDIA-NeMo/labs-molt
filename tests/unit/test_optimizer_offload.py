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

import pytest
import torch

from molt.trainer.fsdp.optimizer_offload import CpuOptimizerOffloader, local_shard


def _make_params():
    p0 = torch.nn.Parameter(torch.tensor([1.0, -2.0], dtype=torch.bfloat16))
    p0.grad = torch.tensor([0.5, -0.25], dtype=torch.bfloat16)
    p1 = torch.nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float32))
    p1.grad = torch.tensor([-1.0, 2.0], dtype=torch.float32)
    return [p0, p1]


def _storage_ptr(t: torch.Tensor) -> int:
    return local_shard(t).untyped_storage().data_ptr()


def test_step_updates_params_and_restores_param_and_grad_shards():
    p0, p1 = _make_params()
    ref_p0 = torch.nn.Parameter(p0.detach().float().clone())
    ref_p0.grad = p0.grad.detach().float().clone()
    ref_p1 = torch.nn.Parameter(p1.detach().clone())
    ref_p1.grad = p1.grad.detach().clone()
    torch.optim.AdamW([ref_p0, ref_p1], lr=0.1).step()

    orig_ptrs = [
        (_storage_ptr(p0), _storage_ptr(p0.grad)),
        (_storage_ptr(p1), _storage_ptr(p1.grad)),
    ]
    optimizer = torch.optim.AdamW([p0, p1], lr=0.1)
    offloader = CpuOptimizerOffloader()

    offloader.step(optimizer, [p0, p1])

    assert _storage_ptr(p0) == orig_ptrs[0][0]
    assert _storage_ptr(p0.grad) == orig_ptrs[0][1]
    assert _storage_ptr(p0.grad) != offloader._cpu_grad[id(p0)].data_ptr()
    assert _storage_ptr(p1) == orig_ptrs[1][0]
    assert _storage_ptr(p1.grad) == orig_ptrs[1][1]
    assert _storage_ptr(p1.grad) != offloader._cpu_grad[id(p1)].data_ptr()
    torch.testing.assert_close(p1, ref_p1, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(p0, ref_p0.bfloat16(), atol=1e-2, rtol=1e-2)
    assert p0.dtype == torch.bfloat16


def test_step_restores_shards_and_preserves_weights_when_optimizer_step_raises():
    p0, p1 = _make_params()
    orig_p0_ptr, orig_g0_ptr = _storage_ptr(p0), _storage_ptr(p0.grad)
    orig_p1_ptr, orig_g1_ptr = _storage_ptr(p1), _storage_ptr(p1.grad)
    orig_p0_val = local_shard(p0).clone()
    orig_p1_val = local_shard(p1).clone()

    class PartiallyMutatingFailingOptimizer:
        def step(self):
            # Simulate a partial mutation on the CPU master before failing mid-step.
            local_shard(p0).add_(100.0)
            raise RuntimeError("optimizer step failed")

    offloader = CpuOptimizerOffloader()
    with pytest.raises(RuntimeError, match="optimizer step failed"):
        offloader.step(PartiallyMutatingFailingOptimizer(), [p0, p1])

    assert _storage_ptr(p0) == orig_p0_ptr
    assert _storage_ptr(p0.grad) == orig_g0_ptr
    assert _storage_ptr(p1) == orig_p1_ptr
    assert _storage_ptr(p1.grad) == orig_g1_ptr
    torch.testing.assert_close(local_shard(p0), orig_p0_val)
    torch.testing.assert_close(local_shard(p1), orig_p1_val)

    # A subsequent healthy step must not write back the aborted step's mutated CPU master.
    p0.grad = torch.zeros_like(p0)
    p1.grad = torch.zeros_like(p1)
    offloader.step(torch.optim.SGD([p0, p1], lr=0.1), [p0, p1])
    torch.testing.assert_close(local_shard(p0), orig_p0_val)
    torch.testing.assert_close(local_shard(p1), orig_p1_val)


def test_step_restores_earlier_params_when_staging_fails():
    p0, p1 = _make_params()
    p1.grad = None
    orig_p0_ptr, orig_g0_ptr = _storage_ptr(p0), _storage_ptr(p0.grad)
    orig_p0_val = local_shard(p0).clone()

    optimizer = torch.optim.AdamW([p0, p1], lr=0.1)
    offloader = CpuOptimizerOffloader()

    with pytest.raises(AttributeError):
        offloader.step(optimizer, [p0, p1])

    assert _storage_ptr(p0) == orig_p0_ptr
    assert _storage_ptr(p0.grad) == orig_g0_ptr
    torch.testing.assert_close(local_shard(p0), orig_p0_val)
