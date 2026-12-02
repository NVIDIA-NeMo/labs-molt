#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#SBATCH --account=your_slurm_account
#SBATCH --partition=batch
#SBATCH --job-name=molt-rl-inkling2-mini-reinforce-k
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# usage: RKP_RUN=<run name> RKP_SCRIPTS=<directory of these scripts> [RKP_*=...] sbatch --export=ALL [--dependency=afterany:<previous link>] <this file>
# One link of a chain of jobs for reinforce_k.sh (engine node + trainer node); every link resumes from the newest
# checkpoint. A link ends itself right after a checkpoint when the time left is too short to reach the next one, so
# the following link starts at once and no trained step is lost. At an evaluation step it waits until the evaluation
# is logged. Links of a finished run, of a run that gave up, or of a stopped run (runs/<run>/STOP exists) exit
# immediately. Slurm runs a copy of this file, so the scripts are found through RKP_SCRIPTS; with a frozen copy of
# the scripts set RKP_MOLT too.
# knobs (env): RKP_SAVE_STEPS RKP_EVAL_STEPS (as for reinforce_k.sh) RKP_STEP_SECONDS (budget per step, default 150)
#   RKP_EVAL_SECONDS (one evaluation, default 900) RKP_SAVE_SECONDS (writing a checkpoint plus reserve, default 600)
#   RKP_LINK_SECONDS (time limit of the job, default 14400 as in --time above)
D=${RL_ROOT:?set RL_ROOT to the work directory}; R=$D/runs/$RKP_RUN; START=$(date +%s)
echo "JOBID $SLURM_JOB_ID NODES $SLURM_JOB_NODELIST RUN $RKP_RUN START $(date -u +%FT%TZ)"
[ -n "$RKP_RUN" ] && [ -x "$RKP_SCRIPTS/reinforce_k.sh" ] || { echo "RKP_RUN or RKP_SCRIPTS not set"; exit 2; }
mkdir -p $R
if [ -f $R/STOP ] || grep -a -q -E "^RKP_(DONE|GAVE_UP)" $R/molt.log 2>/dev/null; then echo "run finished or stopped: nothing to do"; exit 0; fi
echo "link $SLURM_JOB_ID start $(date -u +%FT%TZ) nodes $SLURM_JOB_NODELIST" >> $R/chain.log
SAVE_STEPS=${RKP_SAVE_STEPS:-50}; EVAL_STEPS=${RKP_EVAL_STEPS:-50}; LIMIT=$((${RKP_LINK_SECONDS:-14400} - 120))  # usable job time
(
  while sleep 20; do
    LAST=$(grep -a -o "Global step [0-9]*" $R/molt.log 2>/dev/null | tail -1 | grep -o "[0-9]*$")
    SAVED=$(cat $R/state/_actor/latest 2>/dev/null)
    [ -n "$LAST" ] && [ "$SAVED" = "global_step$LAST" ] || continue
    # The evaluation of an evaluation step starts with its checkpoint; the link stays until it is logged.
    if [ $((LAST % EVAL_STEPS)) -eq 0 ] && ! grep -a -q "Eval at step $LAST:" $R/molt.log; then continue; fi
    # Seconds until the next checkpoint is complete: its steps, writing it, and its evaluation if it has one.
    NEED=$((SAVE_STEPS * ${RKP_STEP_SECONDS:-150} + ${RKP_SAVE_SECONDS:-600}))
    [ $(((LAST + SAVE_STEPS) % EVAL_STEPS)) -eq 0 ] && NEED=$((NEED + ${RKP_EVAL_SECONDS:-900}))
    LEFT=$((START + LIMIT - $(date +%s)))
    if [ $LEFT -lt $NEED ]; then
      echo "link $SLURM_JOB_ID ends itself after the checkpoint of step $LAST, $((LEFT / 60)) min left $(date -u +%FT%TZ)" >> $R/chain.log
      sleep 90  # the wandb logger uploads its last records
      scancel $SLURM_JOB_ID; exit 0
    fi
  done
) &
$RKP_SCRIPTS/reinforce_k.sh $RKP_RUN
CODE=$?
echo "link $SLURM_JOB_ID launcher exit $CODE $(date -u +%FT%TZ)" >> $R/chain.log
echo "EXIT $CODE $(date -u +%FT%TZ)"
