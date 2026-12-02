#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# usage: run_rl.sh <run-name> [extra train_rl_ray args...]     inside a Slurm job, or with RL_JOB=<job id>
# molt RL on Inkling 2 Mini with two 4-GPU nodes: the first node hosts four vLLM rollout engines, the next one trains
# (4 ranks, EP4). The log is appended to <RL_ROOT>/runs/<run-name>/molt.log, so a restart continues it.
# needs (env): RL_ROOT (work directory: runs/, cache/, home/) MODEL_PATH RL_TREE (AutoModel checkout) RL_DATA
#   RL_EVAL_DATA CONTAINER_IMAGE CONTAINER_MOUNTS (must cover RL_ROOT, both checkouts, the model and the data)
# knobs (env): RL_MOLT (molt checkout, default: the one this script is in) RL_VLLM (directory of a vLLM package used
#   instead of the image's) RL_LR RL_STEPS RL_PROMPTS RL_SAMPLES RL_NEW_TOKENS RL_MICRO RL_ESTIMATOR RL_ENGINES
#   RL_EVAL_STEPS RL_EVAL_SAMPLES RL_EVAL_TEMP RL_EVAL_TOP_P RL_EPISODES (passes over the data)
#   RL_ENV (further environment of every step)
#   RL_ENGINE_NODES (first nodes of the job, 4 engines each) RL_TRAIN_NODES (the nodes after them) RL_OFFSET
#   RL_SKIP_EVAL_START=1 (no evaluation before the first step)
#   RL_ASYNC_QUEUE=<n> (n rollout batches generated ahead of the trainer, so a batch is n updates old when it is trained; unset = on-policy)
S=$(cd $(dirname $0) && pwd); RUN=$1; shift
D=${RL_ROOT:?set RL_ROOT to the work directory}; R=$D/runs/$RUN
MOLT=${RL_MOLT:-$(cd $S/../../../.. && pwd)}; AMTREE=${RL_TREE:?set RL_TREE to the AutoModel checkout}
MODEL=${MODEL_PATH:?set MODEL_PATH to the model directory}
DATA=${RL_DATA:?set RL_DATA to the training dataset directory}
EVAL_DATA=${RL_EVAL_DATA:?set RL_EVAL_DATA to the evaluation dataset directory}
IMAGE=${CONTAINER_IMAGE:?set CONTAINER_IMAGE to the molt image}; MOUNTS=${CONTAINER_MOUNTS:?set CONTAINER_MOUNTS}
LR=${RL_LR:-3e-6}; STEPS=${RL_STEPS:-50}; PROMPTS=${RL_PROMPTS:-16}; SAMPLES=${RL_SAMPLES:-8}
NEW_TOKENS=${RL_NEW_TOKENS:-4096}; ESTIMATOR=${RL_ESTIMATOR:-grpo}
EVAL_STEPS=${RL_EVAL_STEPS:--1}; EVAL_SAMPLES=${RL_EVAL_SAMPLES:-2}; MICRO=${RL_MICRO:-8}
JOB=${RL_JOB:-$SLURM_JOB_ID}
NODES=($(scontrol show hostnames $(squeue -h -j $JOB -o %N))); NODES=("${NODES[@]:${RL_OFFSET:-0}}")
ENGINE_NODES=${RL_ENGINE_NODES:-1}; ENGINES=${RL_ENGINES:-$((4 * ENGINE_NODES))}
ENGS=("${NODES[@]:0:$ENGINE_NODES}"); TRN=${NODES[$ENGINE_NODES]}
PORT=${RL_PORT:-6379}
EVAL_START=--eval.eval_at_start; [ -n "$RL_SKIP_EVAL_START" ] && EVAL_START=
SYNC="--train.async_queue_size 1 --train.force_sync_mode"; [ -n "$RL_ASYNC_QUEUE" ] && SYNC="--train.async_queue_size $RL_ASYNC_QUEUE"
TRAIN_NODES=${RL_TRAIN_NODES:-1}  # trainer nodes after the engine nodes; the first one is the Ray head
MORE=("${NODES[@]:$((ENGINE_NODES + 1)):$((TRAIN_NODES - 1))}")
mkdir -p $R
# Code state of the run: commit and uncommitted diff of both checkouts.
[ -e $MOLT/.git ] && { git -C $MOLT rev-parse HEAD > $R/molt_head.txt; git -C $MOLT diff HEAD > $R/molt_uncommitted.diff; }
[ -e $AMTREE/.git ] && { git -C $AMTREE rev-parse HEAD > $R/automodel_head.txt; git -C $AMTREE diff HEAD > $R/automodel_uncommitted.diff; }
step() { srun --overlap --jobid=$JOB -N1 -w $1 --ntasks=1 --cpu-bind=none --container-name=molt \
  --container-image=$IMAGE --container-mounts=$MOUNTS --no-container-mount-home \
  bash -c "export RL_ROOT=$D MOLT=$MOLT AMTREE=$AMTREE RL_VLLM=${RL_VLLM:-}; source $S/env.sh; export MAX_AGENT_TURNS=1 MOLT_RMS_NORM=torch ${RL_ENV:-}; $2" < /dev/null; }
echo "[rl] run $RUN lr=$LR steps=$STEPS prompts=$PROMPTS samples=$SAMPLES new_tokens=$NEW_TOKENS estimator=$ESTIMATOR trainer=$TRN +${#MORE[@]} engines=${ENGS[*]} x$ENGINES start $(date -u +%FT%TZ)" >> $R/molt.log
step $TRN "ray stop --force >/dev/null 2>&1; ray start --head --num-gpus=4 --port=$PORT --temp-dir=/tmp/ray_molt_rl --disable-usage-stats --include-dashboard=false --block" > $R/ray_head.log 2>&1 &
sleep 25
for WORKER in "${ENGS[@]}" "${MORE[@]}"; do
  step $WORKER "ray stop --force >/dev/null 2>&1; ray start --address=$TRN:$PORT --num-gpus=4 --temp-dir=/tmp/ray_molt_rl --disable-usage-stats --block" > $R/ray_$WORKER.log 2>&1 &
done
sleep 25
step $TRN "export RAY_ADDRESS=$TRN:$PORT
ray status 2>&1 | grep -E 'GPU|node_' | head -6
python -u -m molt.cli.train_rl_ray \
  --actor.model_name_or_path $MODEL \
  --data.prompt_dataset $DATA --data.input_key prompt --data.label_key reward_model --data.apply_chat_template \
  --data.max_samples $((PROMPTS * STEPS)) --data.max_len $((NEW_TOKENS + 1024)) \
  --rollout.batch_size $PROMPTS --rollout.n_samples_per_prompt $SAMPLES --rollout.micro_batch_size 1 --rollout.max_new_tokens $NEW_TOKENS \
  --rollout.temperature 1.0 --rollout.top_p 1.0 \
  --train.batch_size $((PROMPTS * SAMPLES)) --train.micro_batch_size $MICRO --train.max_epochs 1 --train.num_episodes ${RL_EPISODES:-1} \
  $SYNC --train.force_on_policy \
  --train.agent_path $MOLT/examples/python/agents/math.py \
  --actor.num_nodes $TRAIN_NODES --actor.num_gpus_per_node 4 \
  --fsdp.tp_size 1 --fsdp.ep_size 4 --fsdp.cp_size 1 --fsdp.param_dtype bf16 --fsdp.attn_implementation flex \
  --actor.gradient_checkpoint full --actor.freeze_visual_encoder \
  --actor.adam.lr $LR --actor.adam.weight_decay 0.1 --actor.lr_scheduler constant --actor.lr_warmup_ratio 0 \
  --algo.advantage.estimator $ESTIMATOR --algo.kl.init_coef 0 --reward.clip_range -10 10 \
  --vllm.num_engines $ENGINES --vllm.tensor_parallel_size 1 --vllm.sync_backend nccl --vllm.gpu_memory_utilization 0.85 \
  --eval.dataset $EVAL_DATA $EVAL_START --eval.steps $EVAL_STEPS --eval.n_samples_per_prompt $EVAL_SAMPLES --eval.temperature ${RL_EVAL_TEMP:-1.0} --eval.top_p ${RL_EVAL_TOP_P:-1.0} \
  --ckpt.disable_final_save --ckpt.best_metric_key none --ckpt.output_dir $R/hf --ckpt.path $R/state \
  --logger.logging_steps 1 --logger.tensorboard_dir $R/tb $*
echo \"[rl] train_rl_ray exit \$? \$(date -u +%FT%TZ)\"
ray stop --force >/dev/null 2>&1" >> $R/molt.log 2>&1
for WORKER in "${ENGS[@]}" "${MORE[@]}"; do step $WORKER "ray stop --force >/dev/null 2>&1" >> $R/molt.log 2>&1; done
echo "RL_DONE" >> $R/molt.log
