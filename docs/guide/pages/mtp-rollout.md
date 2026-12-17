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
--actor.mtp_loss_coef 0.1
```

`0` is off and the default. Without it the MTP block stays at its checkpoint weights. The draft
shares the embeddings and the output head with the policy, which every weight sync refreshes, so it
follows the policy for a while; as RL moves the policy away, fewer drafts pass verification and the
speed-up shrinks.

With a coefficient the head is trained during RL, on the rollouts themselves:

- **The loss** is Megatron-Core's MTP loss, the one slime and verl train with: the cross-entropy of
  the rollout's own tokens under the head, every rollout alike, with no reward and no temperature.
  The head at position `t` has read the policy's hidden state there and token `t + 1`, and predicts
  token `t + 2`. A position counts where that token was generated. The loss is a mean over the
  tokens of the update, like the policy loss, times the coefficient over the number of MTP layers.
- **Only the MTP block learns from it.** The hidden states and the embeddings that enter the head are
  detached, however the model passes them, and the output head it shares with the policy is read
  without gradient.
- **The coefficient weighs the head in the clip norm**, which it shares with the policy, and nothing
  else: Adam rescales the head's own update. At `0.1` to `0.2` the head adds little to the norm, so a
  clipped policy update changes little, and an unclipped one not at all.
- **Every weight sync sends the head too**, when the rollouts use it. To vLLM the draft is a model
  of its own, so the sync writes it in a second update session, after the policy.
- **With LoRA the head trains through its own adapters**, like every other layer, and is scored under
  the merged output head. The adapters reach the draft merged into its weights.
- **Routing replay leaves the head's own router alone**: the engine records the routing of the
  policy's layers only.

The head's targets take the same sequence layout as the policy's, so the flag works with context
parallelism (AutoModel shifts the tokens ahead before it cuts the sequence) and with the other
trainer layouts. Without `--vllm.mtp_num_speculative_tokens` the head is still trained, for the
exported checkpoint, and nothing is sent to the engines.

It logs `mtp_loss`. Watch the engines' own `SpecDecoding metrics` lines for the acceptance rate.

Joint training, where the MTP loss also updates the policy, is off by default: the head serves the
rollout engine, and its loss should not compete with the RL update. `--no-actor.mtp_detach_heads`
turns it on: the hidden states and the embeddings then carry the MTP gradient into the policy. The
output head is read without gradient either way.

## A drafter of its own: DFlash 2

A DFlash 2 drafter is a small model apart from the checkpoint. It reads the policy's hidden states and
drafts a whole block of tokens in one pass. Point the engines at its directory:

```bash
--vllm.dflash_model /path/to/Qwen3.5-4B-DFlash2
```

It takes the place of the MTP head as the draft, so use one or the other. The target verifies its
tokens in the same way, and the rollout log-probs stay those of the policy. The drafter reads text
only, so the engines load the language model alone.

### Train the drafter

```bash
--actor.dflash_lr 1e-5
```

`0` is off and the default: the drafter keeps its checkpoint weights, and as RL moves the policy away
fewer of its tokens pass verification. With a learning rate, a DFlash 2 drafter is trained during RL
on the rollouts themselves:

- **The loss** is AutoModel's DFlash 2 loss, on every rollout alike, with no reward. From generated
  tokens drawn at random the drafter drafts the block that follows each, and is scored on the tokens
  the policy generated there, with the paper's decay over the positions of a block: a later position
  counts less, as the verifier reaches it only when every earlier one passed. A sequence gives at
  most 64 blocks, and no more than tile it once, so the drafter's logits take at most as many rows as
  the policy's.
- **It reads the policy and never trains it.** The hidden states after the decoder layers that the
  drafter's config names come from the training forward itself, in any trainer layout; the embeddings
  and the output head are the policy's. All three are read without gradient.
- **It has an optimizer of its own**: AdamW with the betas of AutoModel's DFlash 2 recipe, at this
  constant learning rate, with its own gradient clip at norm 1. The policy's update never sees the
  drafter.
  A drafter that is already trained takes a small rate, around `1e-5`; the recipe's `6e-4` is for
  training one from scratch.
- **Every rank holds a whole drafter**, which is small. Its weights stay in fp32, where a small update
  is not rounded away, and the forward runs in the dtype the policy computes in. The gradients are
  averaged over the ranks.
- **Every weight sync sends the drafter too**, in a second update session after the policy, like a
  trained MTP head.
- **Checkpoints carry it.** A resume restores the drafter and its Adam moments, and an exported model
  holds the trained drafter in a `dflash` directory, ready to serve.

It logs `dflash_loss` and `dflash_accept_len`, the acceptance length on the training blocks, counted
as the engines count it: the tokens at the start of a block that the drafter gets right, plus the one
the target adds. A drafter that gets nothing right reads 1. Watch the engines' `SpecDecoding metrics`
lines for the acceptance in the rollouts.

## Limits

- **The losses use the main head.** The RL and SFT losses never read the MTP head; with
  `--actor.mtp_loss_coef` it has a loss of its own.
- **One MTP layer is trained for the token it predicts**, so `1` speculative token matches what
  the head has learned.
- **`--train.check_weight_update_equal` covers the policy's weights**, not the draft's.
- **Model support is on the vLLM side.** Qwen3.6-MoE works out of the box. vLLM raises an error at
  engine start if the setting is enabled on a checkpoint without a supported MTP head. The
  official Nemotron-Nano-Omni checkpoint ships none, so MTP rollout is unavailable for it until
  upstream adds support.
- **Training the head also needs AutoModel to build it**, as a block that returns hidden states for
  the policy's output head, as it does for the Qwen3.5 family, dense and MoE. AutoModel builds no MTP
  block for Qwen4, whose rollouts can use the checkpoint's head but cannot train it; the flag stops
  such a run when the trainer loads the model.
