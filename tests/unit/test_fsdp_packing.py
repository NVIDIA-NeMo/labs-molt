# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.tensor import Shard, distribute_tensor, init_device_mesh
from torch.profiler import ProfilerActivity, profile

from molt.trainer.fsdp.packing import is_automodel_custom_model, log_probs_from_vocab_parallel_logits


def test_hf_checkpointing_mixin_does_not_mark_hf_model_as_custom():
    hf_mixin = type("HFCheckpointingMixin", (), {"__module__": "nemo_automodel.components.models.common"})
    hf_model = type("Qwen3ForCausalLM", (nn.Module,), {"__module__": "transformers.models.qwen3"})
    wrapped_model = type("Qwen3ForCausalLM", (hf_mixin, hf_model), {"__module__": hf_model.__module__})

    assert not is_automodel_custom_model(wrapped_model())


def _check_vocab_parallel_log_probs(rank, backend, init_method):
    device = torch.device("cuda", rank) if backend == "nccl" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group(backend, init_method=init_method, rank=rank, world_size=2)
    try:
        mesh = init_device_mesh(device.type, (2,), mesh_dim_names=("tp",))
        # Five vocabulary entries give shards of three and two. Both ranks
        # own some of the targets and must get the others from the selected SUM.
        logits = torch.tensor(
            [
                [[1.0, -2.0, 0.5, 2.0, -0.25], [-0.5, 2.0, 0.0, -1.0, 1.5]],
                [[-1.0, 1.0, 2.5, 0.25, 0.5], [0.5, -0.5, 1.5, -0.75, 3.0]],
            ],
            dtype=torch.bfloat16,
            device=device,
        )
        targets = torch.tensor([[0, 3], [4, 1]], device=device)
        weights = torch.tensor([[0.5, -1.0], [2.0, 0.25]], device=device)
        temperature = 0.7
        sharded = distribute_tensor(logits, mesh, [Shard(-1)]).requires_grad_()

        with torch.no_grad(), profile(activities=[ProfilerActivity.CPU]) as prof:
            inference = log_probs_from_vocab_parallel_logits(sharded, targets, temperature=temperature)
        training = log_probs_from_vocab_parallel_logits(sharded, targets, temperature=temperature)
        training.backward(weights)

        reference_logits = logits.double().requires_grad_()
        reference = (reference_logits / temperature).log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        reference.backward(weights.double())

        torch.testing.assert_close(inference, training.detach(), rtol=0, atol=0)
        torch.testing.assert_close(inference, reference.detach().float())
        expected_grad = reference_logits.grad.chunk(2, dim=-1)[rank].to(logits.dtype)
        torch.testing.assert_close(sharded.grad.to_local(), expected_grad)

        # Only the exponentiation that feeds the normalization SUM is needed.
        exp_calls = sum(event.count for event in prof.key_averages() if event.key == "aten::exp")
        assert exp_calls == 1, f"expected one inference exp, got {exp_calls}"
    finally:
        dist.destroy_process_group()


def test_vocab_parallel_log_probs(tmp_path):
    mp.spawn(_check_vocab_parallel_log_probs, args=("gloo", f"file://{tmp_path / 'tp'}"), nprocs=2, join=True)


if __name__ == "__main__":
    _check_vocab_parallel_log_probs(int(os.environ["LOCAL_RANK"]), "nccl", "env://")
