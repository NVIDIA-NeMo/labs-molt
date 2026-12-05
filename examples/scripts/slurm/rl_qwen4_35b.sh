#!/bin/bash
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

#SBATCH --account=your_slurm_account
#SBATCH --partition=batch
#SBATCH --time=04:00:00
#SBATCH --nodes=4
#SBATCH --gpus-per-node=4
#SBATCH --ntasks-per-node=4
#SBATCH --job-name=molt-vrl-qwen4-35b
#SBATCH --mem=0
#SBATCH --overcommit
#SBATCH --exclusive

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../../.." && pwd)}}"
export MOLT_PATH="$REPO_ROOT"

# Qwen4-35B-A3B full fine-tuning on geo3k, on four GB200 nodes (four 185 GiB GPUs each): two actor
# nodes (EP8) and two nodes hosting eight TP1 vLLM engines. Needs AutoModel's Qwen4 support
# (https://github.com/NVIDIA-NeMo/Automodel/pull/5064) and a vLLM with the Qwen4 MoE model
# (https://github.com/vllm-project/vllm/pull/71659).
export MODEL_PATH="${MODEL_PATH:-/path/to/models/Qwen4-35B-A3B}"
export GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
# The 20B-parameter n-gram table makes the fp32 masters and Adam moments peak near 131 GiB per actor
# GPU, so 80 GB GPUs do not fit. The table is row-sharded over the actor ranks, whose count must
# divide its 128 checkpoint shards; a weight sync streams it shard by shard in the compute dtype.
export ACTOR_NODES="${ACTOR_NODES:-2}"
export ACTOR_GPUS_PER_NODE="${ACTOR_GPUS_PER_NODE:-4}"
export TP_SIZE=1
export EP_SIZE="${EP_SIZE:-8}"
# Of molt's attention backends the sparse attention layers accept only flex, and AutoModel runs this
# model's image inputs without context parallelism.
export CP_SIZE=1
export FSDP_ATTN_IMPLEMENTATION=flex
# molt's default beta2; the shared launcher's 0.98 has not been run on this model.
export ADAM_BETA2="${ADAM_BETA2:-0.95}"

export MAX_LENGTH="${MAX_LENGTH:-4096}"
export MAX_AGENT_TURNS="${MAX_AGENT_TURNS:-2}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-4}"

export VLLM_NUM_ENGINES="${VLLM_NUM_ENGINES:-8}"
export VLLM_TP_SIZE=1
export VLLM_ENABLE_EXPERT_PARALLEL=0
# CUDA graphs stay on (eager decodes about ten times slower here), and the GDN prefill kernel and
# vision-encoder attention are vLLM's own choices.
export VLLM_ENFORCE_EAGER=0
export VLLM_GDN_PREFILL_BACKEND="${VLLM_GDN_PREFILL_BACKEND-}"
export VLLM_MM_ENCODER_ATTN_BACKEND="${VLLM_MM_ENCODER_ATTN_BACKEND-}"
# A weight sync sends fp32 masters and the engine lends its KV cache to the reload: leave headroom.
export VLLM_GPU_MEMORY_UTILIZATION="${VLLM_GPU_MEMORY_UTILIZATION:-0.6}"

# A resumable checkpoint holds the fp32 weights and Adam moments, about 620 GB: keep two and skip the
# best-checkpoint copy (the forwarded flag below). Resubmit with LOAD_ENABLE=1 to continue from the newest.
export SAVE_STEPS="${SAVE_STEPS:-10}"
export CKPT_MAX_NUM="${CKPT_MAX_NUM:-2}"
export DISABLE_FINAL_SAVE="${DISABLE_FINAL_SAVE:-1}"
export EVAL_STEPS="${EVAL_STEPS:-20}"

export SAVE_ROOT="${SAVE_ROOT:-$REPO_ROOT/outputs/async-visual-rl-qwen4/run}"
export WANDB_PROJECT="${WANDB_PROJECT:-molt_visual_rl_qwen4}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen4_visual_$SLURM_JOB_ID}"

# vLLM resumes this model's prefix cache only every 1088 tokens (the recurrent-state page), so a later
# turn re-processes the earlier ones with other experts. Until vLLM can resume at a turn boundary,
# replay every turn under its own routing.
# Slurm executes a spool copy of this wrapper, so resolve the shared launcher from the repository.
exec bash "$REPO_ROOT/examples/scripts/slurm/rl_qwen3_6_35b.sh" \
  --train.routing_replay_per_turn --train.force_sync_mode --ckpt.best_metric_key none --eval.batch_size 64 "$@"
