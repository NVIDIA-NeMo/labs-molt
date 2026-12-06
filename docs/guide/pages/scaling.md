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
`--train.colocate_vllm` runs the engines on the actor's GPUs instead. A run then needs half the
GPUs, and rollout and training take turns on them:

1. The engines generate a batch.
2. The engines sleep: generation pauses, the KV cache is freed, and the weights move to CPU memory.
3. The trainer takes its step with the GPUs to itself.
4. The engines' weights return to the GPU, and the trainer overwrites them with the new ones
   through CUDA IPC handles, vLLM's weight transfer for a trainer on the same GPU.
5. The KV cache returns and generation resumes.

| Memory | Sized by |
|---|---|
| Engines' share of each GPU while they generate | `--vllm.gpu_memory_utilization`, for example `0.5` |
| Trainer's share while the engines generate | The trainer's state stays on the GPU and must fit in the rest: 12 bytes per parameter, divided over the trainer's GPUs (fp32 weights and two Adam moments). `--fsdp.offload optimizer` leaves the 4 bytes of the weights. |
| CPU memory | One copy of the engines' weights while they sleep |

- Every engine worker shares one GPU with one trainer rank, so the engines are single-GPU ones or
  tensor-parallel ones on vLLM's Ray executor, on at most the actor's GPUs. The `mp` executor and
  `--vllm.data_parallel_size` are rejected.
- Without `--train.partial_rollout_enable` the run is synchronous: `--train.force_sync_mode` is
  turned on, and every batch is generated with the weights of the update before it.
- With `--train.partial_rollout_enable`, the requests in flight when a step begins sleep with the
  engine and continue under the new weights. See [Asynchronous training](async-training.md).
- The engines also sleep while a checkpoint is saved and during the final export, which gather
  weights on the same GPUs.
- `timing/vllm_sleep` and `timing/vllm_wake` are what the two handovers of a step cost.
- `--train.colocate_fsdp_models` is a separate switch: it puts the reference model and the critic
  on the actor's GPUs.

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
