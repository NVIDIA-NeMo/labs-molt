#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# usage: reinforce_k.sh <run name>     inside a Slurm job of two 4-GPU nodes, or with RL_JOB=<job id>
# RL on Inkling 2 Mini with the setup of the REINFORCE-K paper: its training set (1,460 MATH problems), up to 8,192
# new tokens, reward = correct or not, unclipped importance ratio against the engine's log-probs, penalty
# beta/2 * (log ratio)^2 on every sampled token, advantage = reward - mean reward of the prompt, per-response token
# mean, AdamW with cosine decay to 1/10 of the peak, weight decay 0.01. Added here: on-policy rollouts with routing
# replay, vLLM engines with packed 4-bit experts refitted in place every step, 4-bit experts in the trainer.
# RKP_PERF=1 (default): Inkling 2's Triton attention in the trainer (needs an AutoModel that has it), and responses of
# similar length share a micro-batch (count x longest <= 4 x 8,448 tokens); the loss is normalized over the whole
# step, so the grouping does not change the gradient.
# The training set is repeated to exactly steps x prompts rows, so one pass ends the cosine schedule on the last step.
# Each attempt resumes from the newest checkpoint under <RL_ROOT>/runs/<run>/state.
# needs (env): RL_ROOT MODEL_PATH (a copy whose chat template defaults to thinking effort 0.1, see README.md)
#   RKP_TREE (AutoModel checkout) RKP_SRC (training problems, a dataset directory) RKP_EVAL_DATA CONTAINER_IMAGE
#   CONTAINER_MOUNTS
# knobs (env): RKP_STEPS RKP_PROMPTS RKP_LR RKP_BETA RKP_NEW_TOKENS RKP_MICRO RKP_EVAL_STEPS RKP_EVAL_SAMPLES
#   RKP_EVAL_TEMP RKP_EVAL_TOP_P RKP_SAVE_STEPS RKP_TRIES RKP_VLLM (directory of a vLLM package used instead of the
#   image's) RKP_MOLT (molt checkout, default: the one this script is in)
#   RKP_DUMP=1 (keep every rollout) or spikes (keep only steps with gradient norm > RKP_SPIKE, default 0.3)
#   RKP_PERF=0 (flex attention, RKP_MICRO responses per micro-batch) RKP_EXTRA (further train_rl_ray args)
#   RKP_ENV (further environment)
#   RKP_WANDB_PROJECT (set = log to wandb; needs WANDB_API_KEY in the environment and RKP_WANDB_ENTITY)
#   RKP_WANDB_GROUP; all attempts of a run log to one wandb run (id = run name)
#   RL_ENGINE_NODES RL_TRAIN_NODES RL_OFFSET (node layout, see run_rl.sh)
S=$(cd $(dirname $0) && pwd); D=${RL_ROOT:?set RL_ROOT to the work directory}; cd $D; RUN=$1; R=$D/runs/$RUN
export RL_JOB=${RL_JOB:-$SLURM_JOB_ID}
STEPS=${RKP_STEPS:-1000}; PROMPTS=${RKP_PROMPTS:-24}; ROWS=$((STEPS * PROMPTS))
SRC=${RKP_SRC:?set RKP_SRC to the dataset directory of the training problems}; DATA=${SRC}_x$ROWS
export RL_DATA=$DATA RL_EVAL_DATA=${RKP_EVAL_DATA:?set RKP_EVAL_DATA to the evaluation dataset directory}
export RL_EVAL_SAMPLES=${RKP_EVAL_SAMPLES:-4} RL_SAMPLES=8 RL_NEW_TOKENS=${RKP_NEW_TOKENS:-8192} RL_MICRO=${RKP_MICRO:-4}
export RL_STEPS=$STEPS RL_PROMPTS=$PROMPTS RL_LR=${RKP_LR:-1e-6} RL_EVAL_STEPS=${RKP_EVAL_STEPS:-50} RL_ESTIMATOR=dr_grpo
export RL_EVAL_TEMP=${RKP_EVAL_TEMP:-0.6} RL_EVAL_TOP_P=${RKP_EVAL_TOP_P:-0.95}  # evaluation sampling of the paper
PERF_ENV=
[ "${RKP_PERF:-1}" = 1 ] && PERF_ENV="MOLT_PADDED_TOKEN_BUDGET=33792 MOLT_BACKEND_OVERRIDES=$S/perf_backend.json"
export RL_MOLT=${RKP_MOLT:-$(cd $S/../../../.. && pwd)} RL_VLLM=${RKP_VLLM:-}
export RL_TREE=${RKP_TREE:?set RKP_TREE to the AutoModel checkout}; U=$RL_MOLT/examples/python/utils/inkling2_nvfp4
export RL_ENV="MOLT_MOE_EXPERTS=te MOLT_TE_NVFP4=$U/te_release_layout.json MOLT_DITHER_EXPERT_MASTERS=1 MOLT_PACK_EXPERTS_DIR=$U MOLT_MXFP8_FIRST_LAYER=20 MOLT_INKLING2_ROUNDING=te $PERF_ENV ${RKP_ENV:-}"
mkdir -p $R
last_step() { grep -a -o "Global step [0-9]*" $R/molt.log 2>/dev/null | tail -1 | grep -o "[0-9]*$"; }
if [ ! -s $DATA/build_info.json ]; then
  srun --overlap --jobid=$RL_JOB -N1 --ntasks=1 --cpu-bind=none --container-name=molt \
    --container-image=${CONTAINER_IMAGE:?set CONTAINER_IMAGE to the molt image} \
    --container-mounts=${CONTAINER_MOUNTS:?set CONTAINER_MOUNTS} --no-container-mount-home \
    bash -c "export RL_ROOT=$D MOLT=$RL_MOLT AMTREE=$RL_TREE RL_VLLM=$RL_VLLM; source $S/env.sh; python3 $S/build_repeated_dataset.py $SRC $DATA.tmp $ROWS 0 && mv $DATA.tmp $DATA" < /dev/null >> $R/molt.log 2>&1
  [ -s $DATA/build_info.json ] || { echo "[rkp] data build failed" >> $R/molt.log; exit 1; }
fi
DUMP=; [ -n "$RKP_DUMP" ] && DUMP="--train.rollout_dump_dir $R/dump"
if [ "$RKP_DUMP" = spikes ]; then
  command -v python3 > /dev/null || { echo "[rkp] RKP_DUMP=spikes needs python3 on the batch node" >> $R/molt.log; exit 1; }
  ( while sleep 120; do python3 $S/keep_spike_dumps.py $R ${RKP_SPIKE:-0.3}; done ) > /dev/null 2>&1 &
  trap "kill $! 2>/dev/null" EXIT
fi
WANDB=
if [ -n "$RKP_WANDB_PROJECT" ]; then
  [ -n "$WANDB_API_KEY" ] || { echo "[rkp] RKP_WANDB_PROJECT is set but WANDB_API_KEY is not in the environment" >> $R/molt.log; exit 1; }
  ENTITY=${RKP_WANDB_ENTITY:?set RKP_WANDB_ENTITY to the wandb entity}
  mkdir -p $R/wandb
  # The key stays in the environment; "env" only switches molt's wandb logger on. Fixed run id + resume: one wandb run.
  export RL_ENV="$RL_ENV WANDB_MODE=online WANDB_ENTITY=$ENTITY WANDB_RUN_ID=$RUN WANDB_RESUME=allow WANDB_DIR=$R/wandb"
  WANDB="--logger.wandb.key env --logger.wandb.org $ENTITY --logger.wandb.project $RKP_WANDB_PROJECT --logger.wandb.group ${RKP_WANDB_GROUP:-$RUN} --logger.wandb.run_name $RUN"
fi
for TRY in $(seq 1 ${RKP_TRIES:-6}); do
  [ "$(last_step)" = "$STEPS" ] && { echo "RKP_DONE $(date -u +%FT%TZ)" >> $R/molt.log; exit 0; }
  echo "[rkp] attempt $TRY job $RL_JOB last step $(last_step) data $DATA $(date -u +%FT%TZ)" >> $R/molt.log
  # A process that ended between the checkpoint of an evaluation step and the end of that evaluation left the
  # evaluation undone: it runs right after the resume, before the next step.
  SAVED=$(grep -o "[0-9]*$" $R/state/_actor/latest 2>/dev/null); REDO=
  if [ -n "$SAVED" ] && [ "$SAVED" -gt 0 ] && [ "$RL_EVAL_STEPS" -gt 0 ] && [ $((SAVED % RL_EVAL_STEPS)) -eq 0 ] \
      && ! grep -a -q "Eval at step $SAVED:" $R/molt.log; then
    REDO="MOLT_EVAL_AT_RESUME_STEP=$SAVED"
    echo "[rkp] the evaluation of step $SAVED was not finished: it runs right after the resume" >> $R/molt.log
  fi
  RL_ENV="$RL_ENV $REDO" $S/run_rl.sh $RUN --data.max_len $((RL_NEW_TOKENS + 256)) --train.routing_replay \
    --actor.adam.weight_decay 0.01 --actor.lr_scheduler cosine_with_min_lr --actor.min_lr_ratio 0.1 --actor.lr_warmup_ratio 0 \
    --actor.eps_clip_low_high 1 1e30 --actor.loss_agg_mode seq-mean-token-mean \
    --algo.advantage.is_correction_level token --algo.advantage.is_correction_mode trunc --algo.advantage.is_correction_threshold inf \
    --algo.kl.use_loss --algo.kl.estimator k2 --algo.kl.ref rollout --algo.kl.init_coef ${RKP_BETA:-1e-3} \
    --algo.kl.loss_agg_mode seq-mean-token-mean \
    --ckpt.save_steps ${RKP_SAVE_STEPS:-50} --ckpt.max_num 2 --ckpt.load_enable $DUMP $WANDB ${RKP_EXTRA:-}
  sleep 60
done
[ "$(last_step)" = "$STEPS" ] && { echo "RKP_DONE $(date -u +%FT%TZ)" >> $R/molt.log; exit 0; }
echo "RKP_GAVE_UP last step $(last_step) $(date -u +%FT%TZ)" >> $R/molt.log; exit 1
