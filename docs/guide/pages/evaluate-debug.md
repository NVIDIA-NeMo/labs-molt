# Evaluate and debug

Evaluation runs through the same vLLM engines as rollout. This page covers scoring during and
without training, and the tools for reproducing a training step.

> Source: [`molt/cli/train_rl_ray.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/molt/cli/train_rl_ray.py) · [`molt/trainer/rl_trainer.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/molt/trainer/rl_trainer.py)

## Evaluate during training

```bash
--eval.dataset /path/to/eval.jsonl --eval.steps 50
```

`--eval.steps` is the interval in training steps. The default `-1` disables evaluation.

Eval sampling falls back to the rollout settings. Override any of them:

| Flag | Falls back to |
|---|---|
| `--eval.temperature` | `--rollout.temperature` |
| `--eval.top_p` | `--rollout.top_p` |
| `--eval.max_new_tokens` | `--rollout.max_new_tokens` |
| `--eval.n_samples_per_prompt` | `--rollout.n_samples_per_prompt` |

Evaluation groups metrics by each row's `datasource`, yielding keys such as
`eval_geo3k_imgurl_processed_pass1` for the prepared Geo3K dataset.
`--ckpt.best_metric_key` names the eval metric that selects the best checkpoint. Left empty, the
first pass@1 metric is used. Set it to `none` to disable.
On resume, an explicit key takes precedence. If a saved automatic key was `eval_unknown_pass1`
and the first scored evaluation no longer reports it, the selector picks a reported pass@1 key
and starts a new best-score comparison.

If a checkpoint's best score came from the old prompt-based datasource lookup, pass
`--ckpt.reset_best_metric` on resume to start a new comparison with the selected metric key.
By default, resume keeps the saved score for the same key.

The best checkpoint holds the trainer's weights at the time the eval result arrives. Training goes
on while an eval runs, so they are usually ahead of the evaluated weights: by one update by
default, by up to `--train.async_queue_size` updates with a larger queue. The two are sure to be
the same only with `--train.force_sync_mode` and `--train.async_queue_size 1`.

## Evaluate a checkpoint only

```bash
--eval.eval_only --eval.dataset /path/to/eval.jsonl
```

The run scores the dataset once and exits. vLLM already holds the weights, so the trainer is
never built and its GPUs go to the evaluation. The training set is not loaded, so
`--data.prompt_dataset` can be left out.

## Replay a rollout batch

To debug the training side without regenerating, dump a batch and train on it again:

```bash
--train.rollout_dump_dir /path/to/dump
```

```bash
--train.rollout_replay_dir /path/to/dump
```

The first run saves each batch as `rollout_step{N}.pt`. The second loads those files instead of
generating.

## Check weight sync

`--train.check_weight_update_equal` proves the weight sync before the first update. It syncs the
actor's weights shifted by 1, which shows the vLLM tensors a sync writes, then the weights
themselves, and compares the SHA-256 of every parameter on every vLLM worker with the loaded
checkpoint. The run stops if any tensor differs, or if a sync leaves a vLLM tensor unwritten. Use
it when rollout and trainer log-probs drift apart for no clear reason, or for a new model. It is
skipped on a resumed run, where the actor no longer holds the checkpoint the engines loaded.

A sync sends every weight, frozen or not, with one exception: the n-gram table that
`--actor.freeze_ngram_embedding` freezes (Qwen4-35B-A3B). The engines keep the table they loaded,
and the check accepts that tensor, and no other, as left unwritten.

`--vllm.reload_mode` selects how vLLM applies a sync. The default, `layerwise`, leaves a weight the
trainer does not send (a module it never builds) at its checkpoint value. `auto` reloads directly,
which is faster and fails any sync that does not carry every weight the engine loaded
(`direct reload: the update did not load N parameters`).

## Metrics to watch

| Metric | Tells you |
|---|---|
| `vllm_kl` | How far rollout and trainer log-probs are apart |
| `is_filter_ratio` | How much falls outside the IS-correction band: sequences, or response tokens at `is_correction_level token` |
| `rollout/truncated_rate` | How often rollouts hit a length or turn limit |

[Asynchronous training](async-training.md) lists the mismatch metrics in detail.
