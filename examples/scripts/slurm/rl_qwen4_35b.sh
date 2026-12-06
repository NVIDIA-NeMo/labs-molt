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
#SBATCH --partition=interactive
#SBATCH --time=04:00:00
#SBATCH --nodes=2
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=4
#SBATCH --job-name=molt-vrl-qwen4-35b
#SBATCH --mem=0
#SBATCH --overcommit
#SBATCH --exclusive

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${MOLT_PATH:-${SLURM_SUBMIT_DIR:-$(cd "$SCRIPT_DIR/../../.." && pwd)}}"
export MOLT_PATH="$REPO_ROOT"

# Qwen4-35B-A3B VLM RL on two nodes of eight 80 GB GPUs. This wraps the Qwen3.6 launcher and keeps
# its defaults for the rest: geo3k, one actor node, one node of four TP2 vLLM engines. The model's
# 20.5B-parameter n-gram table is frozen (--actor.freeze_ngram_embedding below), so the actor trains
# the other 35B parameters and the engines keep their copy of the table.
export MODEL_PATH="${MODEL_PATH:-/path/to/models/Qwen4-35B-A3B}"
export EP_SIZE="${EP_SIZE:-8}"
# Adam's step runs on the CPU: the fp32 weights, gradients and Adam moments of 35B parameters do not
# fit on eight 80 GB GPUs. A second actor node (ACTOR_NODES=2 EP_SIZE=16, three nodes) can set it to 0.
export OFFLOAD_OPTIMIZER="${OFFLOAD_OPTIMIZER:-1}"
# AutoModel runs this model's image inputs without context parallelism.
export CP_SIZE=1
export FSDP_ATTN_IMPLEMENTATION="${FSDP_ATTN_IMPLEMENTATION:-flex}"
export MAX_LENGTH="${MAX_LENGTH:-4096}"
export MAX_AGENT_TURNS="${MAX_AGENT_TURNS:-1}"
# The engines run with CUDA graphs. Capturing them, a tensor-parallel worker fails in vLLM's custom
# all-reduce ("custom_all_reduce.cuh: invalid argument"), hence --vllm.disable_custom_all_reduce below.
export VLLM_ENFORCE_EAGER="${VLLM_ENFORCE_EAGER:-0}"

# FlashREINFORCE: one rollout per prompt with the reward minus the batch mean as its advantage, the
# exact importance ratio on every token, and a response dropped when its rollout / trainer mismatch
# (the mean binary KL) exceeds the gate.
export ESTIMATOR="${ESTIMATOR:-flash_reinforce}"
export N_SAMPLES_PER_PROMPT="${N_SAMPLES_PER_PROMPT:-1}"
export ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"
export TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-32}"

export SAVE_ROOT="${SAVE_ROOT:-$REPO_ROOT/outputs/async-visual-rl-qwen4/run}"
export WANDB_PROJECT="${WANDB_PROJECT:-molt_visual_rl_qwen4}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen4_visual_$SLURM_JOB_ID}"

# Slurm executes a spool copy of this wrapper, so resolve the shared launcher from the repository.
# The launcher appends these arguments to its own, and the last value of a flag wins: the gate
# replaces its band on the importance ratio (a single threshold is an upper bound).
exec bash "$REPO_ROOT/examples/scripts/slurm/rl_qwen3_6_35b.sh" \
  --actor.freeze_ngram_embedding \
  --vllm.disable_custom_all_reduce \
  --algo.advantage.is_correction_level seq \
  --algo.advantage.is_correction_gating binary_kl \
  --algo.advantage.is_correction_threshold "${IS_GATE:-0.05}" \
  --actor.loss_agg_mode seq-mean-token-mean \
  "$@"
