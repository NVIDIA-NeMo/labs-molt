# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Sourced inside the molt container by run_rl.sh. Needs RL_ROOT (work directory), MOLT and AMTREE (molt and AutoModel
# checkouts); RL_VLLM is the directory of a vLLM package that replaces the image's (optional).
export PYTHONPATH=${RL_VLLM:+$RL_VLLM:}$AMTREE:$MOLT
export HOME=$RL_ROOT/home HF_HOME=$RL_ROOT/cache/hf HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=true RAY_USAGE_STATS_ENABLED=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
N=$(hostname -s)
export TRITON_CACHE_DIR=$RL_ROOT/cache/$N/triton TORCHINDUCTOR_CACHE_DIR=$RL_ROOT/cache/$N/inductor CUDA_CACHE_PATH=$RL_ROOT/cache/$N/cuda
mkdir -p $HOME $RL_ROOT/cache/$N
cd $RL_ROOT
