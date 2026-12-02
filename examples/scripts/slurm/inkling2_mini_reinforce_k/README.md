# Inkling 2 Mini: REINFORCE-K with 4-bit experts in the sampler and the trainer

Launch scripts for RL on Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`) with the setup of the REINFORCE-K paper,
on two 4-GPU Blackwell nodes under Slurm with container support in `srun`. One node hosts four vLLM rollout engines,
the other trains with expert parallelism over its four GPUs.

## Setup

| | |
|---|---|
| Training data | the paper's 1,460 MATH problems (`sail/Sanity-Test-R1D-1.5B`), repeated to steps x prompts rows |
| Step | 24 prompts x 8 responses, up to 8,192 new tokens, temperature 1.0, top-p 1.0, thinking effort 0.1 |
| Loss | reward = correct or not; advantage = reward - mean reward of the prompt; unclipped importance ratio against the engine's log-probs; penalty beta/2 x (log ratio)^2 on every sampled token, beta = 1e-3; per-response token mean |
| Optimizer | AdamW, lr 1e-6 with cosine decay to 1e-7 on the last step, weight decay 0.01, 1,000 steps |
| Rollouts | on-policy; the trainer replays the routing of the rollout |
| Experts | sampler: packed NVFP4 (layers 0-19) and MXFP8 (layers 20-23), refitted in place after every step; trainer: Transformer Engine NVFP4 and MXFP8 with FP32 masters |
| Evaluation | every 50 steps, 4 samples per problem at temperature 0.6, top-p 0.95 |
| Checkpoints | every `RKP_SAVE_STEPS` steps (default 50), the newest two are kept; each attempt resumes from the newest |

## What it needs

- molt: this branch.
- AutoModel with Transformer Engine experts and the Triton attention for Inkling 2: branch
  `huiyingl/feat/inkling2-te-nvfp4` of `NVIDIA-NeMo/Automodel`, as a checkout (`RKP_TREE`).
- The molt container image (`CONTAINER_IMAGE`). If its vLLM does not serve Inkling 2 Mini
  ([vllm-project/vllm#69028](https://github.com/vllm-project/vllm/pull/69028)), copy the `vllm` package of a newer
  build for the same torch into a directory and pass that directory as `RKP_VLLM`.
- A copy of the model directory whose chat template defaults to thinking effort 0.1 (`MODEL_PATH`):

  ```bash
  mkdir -p $DST && ln -s $SRC/* $DST/ && rm $DST/chat_template.jinja
  sed 's/is not none else 0.9 -%}/is not none else 0.1 -%}/' $SRC/chat_template.jinja > $DST/chat_template.jinja
  ```

- GPUs with 284 GB (GB300) for the default micro-batches of up to 4 x 8,448 padded tokens.

## Data

```bash
# Training problems (RKP_SRC = <out-dir>/train) and the paper's AIME 2024 + 2025 evaluation set (<out-dir>/eval).
python examples/python/utils/prepare_dapo.py --train-source sail/Sanity-Test-R1D-1.5B \
  --eval-source sail/Sanity-Test-R1D-1.5B --eval-split test --out-dir $RL_ROOT/data/sanity_r1d
# Optional: an evaluation set of 256 held-out DAPO problems plus the same AIME problems, reported per source.
python examples/python/utils/prepare_dapo.py --out-dir $RL_ROOT/data/dapo
python examples/scripts/slurm/inkling2_mini_reinforce_k/prepare_eval_mix.py $RL_ROOT/data/dapo/train $RL_ROOT/data/eval_mix
```

`reinforce_k.sh` builds the repeated training set itself (`build_repeated_dataset.py`) on its first start.

## Run

```bash
export RL_ROOT=/path/to/work MODEL_PATH=/path/to/Inkling-2-Mini-effort0.1
export CONTAINER_IMAGE=/path/to/molt.sqsh CONTAINER_MOUNTS=/path:/path
export RKP_TREE=/path/to/Automodel RKP_VLLM=/path/to/vllm_package_dir
export RKP_SRC=$RL_ROOT/data/sanity_r1d/train RKP_EVAL_DATA=$RL_ROOT/data/eval_mix
export RKP_RUN=my_run RKP_SCRIPTS=$PWD/examples/scripts/slurm/inkling2_mini_reinforce_k
first=$(sbatch --parsable --export=ALL -A <account> -p <partition> $RKP_SCRIPTS/chain.sbatch)
next=$(sbatch --parsable --export=ALL -A <account> -p <partition> --dependency=afterany:$first $RKP_SCRIPTS/chain.sbatch)
```

Each link is one job of up to four hours; submit as many links as the run needs, each depending on the one before.
The log is `$RL_ROOT/runs/$RKP_RUN/molt.log`; `touch $RL_ROOT/runs/$RKP_RUN/STOP` makes the remaining links exit.
`RKP_WANDB_PROJECT` and `RKP_WANDB_ENTITY` (with `WANDB_API_KEY` in the environment) log to wandb.

## Files

| File | Role |
|---|---|
| `chain.sbatch` | one job of the chain; ends itself after a checkpoint when the next one would not fit |
| `reinforce_k.sh` | the settings of the run; retries and resumes |
| `run_rl.sh` | starts Ray on both nodes and `molt.cli.train_rl_ray` |
| `env.sh` | environment inside the container |
| `perf_backend.json` | AutoModel backend switches of `RKP_PERF=1` |
| `build_repeated_dataset.py` | repeats the training problems to steps x prompts rows |
| `prepare_eval_mix.py` | held-out DAPO problems + AIME in one evaluation set |
| `keep_spike_dumps.py` | with `RKP_DUMP=spikes`, keeps the rollouts of steps with a large gradient norm |
