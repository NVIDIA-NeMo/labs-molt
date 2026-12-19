# Asynchronous training

Agent episodes differ widely in length. In a synchronous step the trainer waits for the slowest
episode, and the rollout GPUs idle during the update. Asynchronous training lets generation and
optimization overlap. This page covers the switches and how to keep stale samples usable.

> Source: [`molt/trainer/rl_trainer.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/molt/trainer/rl_trainer.py) · [`molt/trainer/rollout/samples_generator.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/molt/trainer/rollout/samples_generator.py) · [`molt/trainer/workers/policy_actor.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/molt/trainer/workers/policy_actor.py)

## Switches

| Flag | Default | Effect |
|---|---|---|
| `--train.async_queue_size` | `1` | Size of the queue between the sampler and the trainer. Raise it to `2` to decouple them. |
| `--train.partial_rollout_enable` | off | Pauses and resumes vLLM during weight sync, so generation overlaps with training. |
| `--train.force_sync_mode` | off | Frees the rollout slot only after the trainer has refit vLLM, so the next batch is generated with the weights the trainer recomputes it under. |
| `--train.force_on_policy` | off | Accumulates gradients over the whole rollout batch and takes a single optimizer step. |

The queue size bounds how many finished batches wait for the trainer. It does not bound how many
updates a sample trails the trainer by: under `--train.partial_rollout_enable` the sampler keeps
`--rollout.vllm_generate_batch_size` prompts in flight, and an unfinished one stays there across
weight syncs until it completes. A batch takes the finished prompts in the order they were
dispatched, so a finished one waits for at most as many batches as fit in that pool.

## How the modes combine

The sampler and the trainer meet at three points, and each mode is a setting of one of them, so
any combination works:

| Where they meet | Set by | Default | With the flag |
|---|---|---|---|
| Rollout slots: when the trainer lets the sampler start its next batch | `--train.force_sync_mode` | Before its step, so generation overlaps the update | After the step and its weight sync |
| Engine lock: whether a batch in generation makes the trainer wait | `--train.partial_rollout_enable` | The sampler holds the lock for a batch, and the trainer's pause waits for it | The sampler does not hold it, and the pause lands on the requests in flight |
| The trainer's pause of the engines | `--train.colocate_all_models` | Covers the weight sync; the engines only pause | Covers the whole step and a checkpoint save; the engines leave the GPUs to the FSDP models |

A synchronous run with the engines on GPUs of their own keeps one side idle at every moment. When
rollout and training need about as many GPUs, `--train.colocate_all_models` runs it on half of
them. Keep the engines apart when they need a different number of GPUs, or the `mp` executor.

## Partial rollout

With `--train.partial_rollout_enable`, a request that is in progress during a weight sync keeps
its generated prefix and continues under the new weights. One trajectory can then mix policy
versions. The tokens generated under the old weights are not masked: the rollout path cannot see
where in a request the weights changed. They are corrected like any other stale token, by
[IS correction](is-correction.md) on the log-probability each token was sampled with. The CLI
rejects partial rollout when neither IS correction nor score centering is on.

Under `--train.colocate_all_models` the engines sleep for the whole training step, not only for
the weight sync. The requests in flight sleep with them and continue in the same way. See
[Colocated rollout](scaling.md#colocated-rollout).

Partial rollout cannot be combined with `--train.routing_replay`. Every weight sync preempts the
requests still in flight, and vLLM frees the routing it captured for a preempted request.

## Stale samples

Every action token keeps the log-probability it was sampled with. That is what makes a sample
from an older policy usable: [IS correction](is-correction.md) reweights or filters tokens by the
ratio of the current to the recorded probability. That page also has the three asynchronous
recipes, FlashREINFORCE, REINFORCE Zero and REINFORCE-K.

## Measure the mismatch

| Metric | Meaning |
|---|---|
| `vllm_kl` | Signed mean gap between rollout and trainer log-probs |
| `mismatch/bitwise_frac` | Fraction of response tokens whose fp32 log-prob bytes differ |
| `mismatch/abs_diff_mean` | Mean absolute log-prob difference |
| `mismatch/k3_kl` | k3 estimate of the KL |
| `mismatch/is_weight_mean` | Mean importance weight, the ratio of trainer to rollout probability |
| `mismatch/is_weight_sq_mean` | Mean squared importance weight |
| `is_filter_ratio` | Fraction outside the IS-correction band: of sequences at `is_correction_level seq` and `geo`, of response tokens at `token` |

`bitwise_frac` is only meaningful in a strictly synchronous run with `--train.force_sync_mode`.
Under any lag the rollout came from older weights, and the fraction reads about 1.

The two importance-weight moments give the effective sample size as a fraction of the tokens,
`is_weight_mean² / is_weight_sq_mean`: 1 when every token weighs the same, near 0 when a few
tokens carry the update. It is the signal to watch when the IS threshold is open
(`--algo.advantage.is_correction_threshold inf`) and `is_filter_ratio` is 0 by construction.
