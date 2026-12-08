# MTP rollout

Checkpoints that ship a multi-token-prediction head, such as Qwen3.6-MoE, can use it to speed up
generation through vLLM speculative decoding.

> Source: [`molt/cli/train_rl_ray.py`](https://github.com/NVIDIA-NeMo/labs-molt/blob/main/molt/cli/train_rl_ray.py)

## Turn it on

```bash
--vllm.mtp_num_speculative_tokens 1
```

`0` is off and the default. `1` is a good starting point.

## How it works

vLLM detects the draft model from the served checkpoint, drafts N tokens, and the target model
verifies each one by rejection sampling. Accepted tokens follow the target policy's distribution.
The rollout log-probs therefore stay unbiased: the setting changes throughput, never the learned
policy.

## Train the head

```bash
--actor.train_mtp_head
```

Without the flag the MTP block stays at its checkpoint weights. The draft shares the embeddings and
the output head with the policy, which every weight sync refreshes, so it follows the policy for a
while; as RL moves the policy away, fewer drafts pass verification and the speed-up shrinks.

With the flag the head is trained during RL, on the rollouts themselves:

- **The loss** is the cross-entropy of the rollout's own tokens under the head, every rollout alike:
  it reads no reward. The head at position `t` has read the policy's hidden state there and token
  `t + 1`, and predicts token `t + 2`. A position counts where both tokens were generated, which is
  where the engine drafts.
- **Only the MTP block learns from it.** The hidden states and the embeddings that enter the head are
  detached, and the output head it shares with the policy is read without gradient. The head is also
  clipped apart from the policy, so its gradient cannot shrink the policy's update through a shared
  norm. The policy's update is the same with and without the flag.
- **Every weight sync sends the head too**, when the rollouts use it. To vLLM the draft is a model
  of its own, so the sync writes it in a second update session, after the policy.

The head's targets take the same sequence layout as the policy's, so the flag works with context
parallelism (AutoModel shifts the tokens ahead before it cuts the sequence) and with the other
trainer layouts. Without `--vllm.mtp_num_speculative_tokens` the head is still trained, for the
exported checkpoint, and nothing is sent to the engines.

It logs `mtp_loss` and `mtp_grad_norm`. Watch the engines' own `SpecDecoding metrics` lines for the
acceptance rate.

Joint training, where the MTP loss also updates the policy, is not offered: the head serves the
rollout engine, and its loss should not compete with the RL update.

## Limits

- **The losses use the main head.** The RL and SFT losses never read the MTP head; with
  `--actor.train_mtp_head` it has a loss of its own.
- **One MTP layer is trained for the token it predicts**, so `1` speculative token matches what
  the head has learned.
- **`--train.check_weight_update_equal` covers the policy's weights**, not the draft's.
- **Model support is on the vLLM side.** Qwen3.6-MoE works out of the box. vLLM raises an error at
  engine start if the setting is enabled on a checkpoint without a supported MTP head. The
  official Nemotron-Nano-Omni checkpoint ships none, so MTP rollout is unavailable for it until
  upstream adds support.
