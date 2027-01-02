# Scaling

The same entry point runs a 4B model on one node and a 753B MoE on 256 GPUs. What changes is the
checkpoint, the cluster size, and the parallelism flags on this page.

> Source: [`molt/cli/common_args.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/molt/cli/common_args.py) · [`examples/scripts/slurm/rl_glm5_2_753b.sh`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/examples/scripts/slurm/rl_glm5_2_753b.sh)

## Trainer

FSDP2 shards the storage of every parameter. Three forms of parallelism divide the computation.

| Parallelism | Flag | What it splits | Reach for it when |
|---|---|---|---|
| Tensor | `--fsdp.tp_size 2` | Each weight matrix | A dense layer is too large for one GPU |
| Expert | `--fsdp.ep_size 8` | MoE experts across GPUs, with each token routed to its expert | The model is MoE. The largest ones use `256`. |
| Context | `--fsdp.cp_size 8` | One long sequence | Sequences reach 32K tokens and beyond |
| Optimizer offload | `--fsdp.offload optimizer` | Moves the Adam state to CPU memory | GPU memory is the limit |

Context parallelism is delegated to AutoModel, so each model gets the sharding its attention needs:
round-robin for hybrid SSM and linear-attention models such as Nemotron-Omni and Qwen3.5-MoE, and
flat THD streams for sparse-attention models such as GLM-5.2. Vision towers and routing replay
shard with the sequence, so `--fsdp.cp_size` composes with `--data.image_key` and
`--train.routing_replay`. Sample packing, `--fsdp.packing_samples`, is text-only and off by
default. Under context parallelism it takes the THD path.

The actor and the reference model score the sampled tokens without building the `[tokens, vocab]`
logits. An AutoModel model returns its final hidden state, and the output head runs on 256 token
rows at a time, each chunk recomputed in backward. At 16K tokens per micro-batch and a 248K
vocabulary the logits and their gradient would take 7.5 GiB each in bf16. Each chunk is scored by
the kernel that scores the model's own logits, so the log-probs are the same. The model's logits
are still read where the head cannot run this way: with `--actor.entropy_coef`, with
`--fsdp.tp_size` above 1, with a LoRA adapter on the output head, and on a model that is loaded
through HF transformers or whose forward does not take `logits_to_keep`.

## Model backend and optimizer

NeMo AutoModel is the primary path: native TP, EP, and CP, a custom MoE and EP parallelizer, and
TransformerEngine fused attention. The Hugging Face `transformers` path is a fallback that
AutoModel drops to only when a model has no native class. It supports text, `flash_attention_2`,
and packing, without TP, EP, or CP.

`--actor.optim adam` is the default and the recommendation. `muon` is experimental: it runs
distributed, but has shown no consistent win over `adam`.

## Rollout engines

| Setting | Flag | Notes |
|---|---|---|
| Engines | `--vllm.num_engines 2` | Required |
| Tensor parallel | `--vllm.tensor_parallel_size 2` | GPUs per engine |
| Expert parallel | `--vllm.enable_expert_parallel` | EP = TP × DP |
| Data parallel | `--vllm.data_parallel_size 4` | Raises EP past TP on a single node |
| Scheduler token budget | `--vllm.max_num_batched_tokens 32768` | |
| Speculative decoding | `--vllm.mtp_num_speculative_tokens 1` | See [MTP rollout](mtp-rollout.md) |
| MoE kernel backend | `--vllm.moe_backend triton` | The default lets vLLM choose |

## Colocated rollout

By default the engines and the trainer hold different GPUs, so generation can overlap the update.
`--train.colocate_all_models` runs every model on the actor's GPUs: the FSDP models, as
`--train.colocate_fsdp_models` does, and the vLLM engines. A run then needs half the GPUs.
Rollout and training take turns on them, and whoever is not working leaves:

1. The engines generate a batch. The FSDP models wait in CPU memory.
2. The engines sleep: generation pauses and their GPU memory is freed. The FSDP models move to
   the GPUs.
3. The trainer takes its step.
4. The engines' weights are overwritten with the new ones through CUDA IPC handles, vLLM's weight
   transfer for a trainer on the same GPU.
5. The FSDP models move back to CPU memory. The engines' KV cache returns and generation resumes.

![Two states of one GPU. Rollout: the vLLM engines are on the GPU with their weights, KV cache and CUDA runtime, and the FSDP models wait in host memory. Training step: the FSDP models are on the GPU, and the sleeping engines hold no GPU memory, because their weights are dropped, their KV cache is freed, and their CUDA runtime is checkpointed to the host. The engines sleep to hand the GPU over, and get the new weights back over CUDA IPC.](colocated-rollout.svg)

With a driver that can checkpoint a CUDA process, the sleeping engines cost a training step
nothing. They hold no GPU memory, and they keep no copy of their weights in host memory either,
because the step ends by writing the new ones into them. Three vLLM features make that possible:
sleep mode, the checkpoint of a CUDA process, and weight transfer over CUDA IPC.

Each side has the whole GPU in its turn, or nearly:

- **The engines leave nothing behind.** Sleep frees their weights and KV cache, and then the NVIDIA
  driver checkpoints the engine's worker processes, so that their CUDA contexts, kernels and
  communication buffers (1 to 3 GiB per GPU) wait in host memory as well. It costs one checkpoint
  and one restore per training step: about a second for a 1.5B model on one GPU, a few seconds
  each for a 30B model on eight. This happens where the driver has the CUDA checkpoint API
  (`cuCheckpointProcess*`) and the engine's workers are on one node; elsewhere a sleeping engine
  keeps that state on the GPU. Tensor-parallel engines then run without vLLM's custom all-reduce,
  on the FlashInfer and NCCL all-reduce that sleep can release; the first run builds FlashInfer's
  module for it, once, which takes minutes.
- **The idle FSDP processes keep their CUDA and NCCL state**: from 1.5 GiB (one rank) to 5 GiB
  (eight expert-parallel ranks) per GPU. `--vllm.gpu_memory_utilization` therefore defaults to
  `0.85` here; lower it if they need more.

What else the flag changes:

- `--vllm.num_engines` defaults to as many engines of `--vllm.tensor_parallel_size` GPUs as the
  actor's GPUs hold. Every engine worker shares one GPU with one trainer rank, so the engines are
  single-GPU ones or tensor-parallel ones on vLLM's Ray executor. The `mp` executor and
  `--vllm.data_parallel_size` are rejected.
- The engines keep no copy of their weights through a training step, since its weight sync
  rewrites all of them. `--train.check_weight_update_equal` is turned on to prove that before
  the first step. With `--actor.freeze_ngram_embedding`, which leaves the table out of the sync,
  the engines keep a CPU copy instead.
- Without `--train.partial_rollout_enable` the run is synchronous: `--train.force_sync_mode` is
  turned on, and every batch is generated with the weights of the update before it.
- With `--train.partial_rollout_enable`, the requests in flight when a step begins sleep with the
  engine and continue under the new weights. See [Asynchronous training](async-training.md).
- The model load, a checkpoint save and the final export are turns of the FSDP models as well.
- `timing/gpus_to_fsdp` and `timing/gpus_to_vllm` are what the two handovers of a step cost. They
  grow with the model: the FSDP models' weights and optimizer state cross between GPU and CPU
  memory every step, less the part `--fsdp.offload` already keeps on the CPU. The step's wait for
  a batch still in generation is `timing/step_lock_wait`.

## Two recipes, one command

| | Qwen3-4B | GLM-5.2 (753B) |
|---|---|---|
| Script | `examples/scripts/quick_start/rl_qwen3_4b.sh` | `examples/scripts/slurm/rl_glm5_2_753b.sh` |
| Trainer GPUs | 1 node | 32 nodes × 8 |
| `--fsdp.ep_size` | `1` | `256` |
| `--fsdp.cp_size` | `1` | `16` |
| `--train.routing_replay` | off | on |

The entry point, the agent, and the estimator are the same in both.

## MoE stability

Rollout and trainer must route each token to the same experts. See
[MoE routing](moe-routing.md) for routing replay and router freeze.
