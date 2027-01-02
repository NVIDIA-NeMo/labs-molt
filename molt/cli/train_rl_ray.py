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
#
# Adapted from OpenRLHF (https://github.com/OpenRLHF/OpenRLHF),
# Copyright (c) OpenRLHF contributors, licensed under the Apache License, Version 2.0.

import argparse
import copy
import math
import os

from molt.trainer.algorithm.experience import get_model_parallel_size


def _ray_runtime_env_vars():
    """Build the environment inherited by Ray workers."""
    env_vars = {
        "TOKENIZERS_PARALLELISM": os.environ.get("TOKENIZERS_PARALLELISM", "true"),
        "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN"),
        "RAY_ENABLE_ZERO_COPY_TORCH_TENSORS": os.environ.get("RAY_ENABLE_ZERO_COPY_TORCH_TENSORS", "1"),
    }
    for name in (
        "FLASHINFER_WORKSPACE_BASE",
        "FLASHINFER_WORKSPACE_DIR",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
        "TORCH_COMPILE_DISABLE",
        "PYTORCH_CUDA_ALLOC_CONF",
        "VLLM_WORKER_MULTIPROC_METHOD",
        "WANDB_API_KEY",
        "WANDB_ENTITY",
        "WANDB_MODE",
    ):
        if os.environ.get(name):
            env_vars[name] = os.environ[name]
    return env_vars


def train(args):
    import ray
    from ray.util.placement_group import placement_group

    from molt.trainer.placement import (
        COLOCATED_GPU_SHARE,
        model_placement_strategy,
        offload_fsdp_reload_vllm,
        offload_vllm_reload_fsdp,
    )
    from molt.trainer.vllm import create_vllm_engines
    from molt.trainer.workers.actor_group import RayActorGroup, ReferenceModelActor
    from molt.trainer.workers.critic_actor import CriticModelActor
    from molt.trainer.workers.policy_actor import PolicyModelActor
    from molt.utils import get_strategy

    if not ray.is_initialized():
        # Defaults respect user overrides (e.g. NCCL_DEBUG=INFO via
        # `ray job submit --runtime-env-json`); the listed names are
        # cache/workspace knobs vLLM and HF read inside Ray actors.
        ray.init(runtime_env={"env_vars": _ray_runtime_env_vars()})

    strategy = get_strategy(args)
    printed_args = copy.deepcopy(args)
    printed_args.logger.wandb.key = None  # driver logs are often shared; never echo the W&B key
    strategy.print(printed_args)

    # Under --train.colocate_all_models the vLLM engines run on the actor's GPUs. Eval-only builds no
    # FSDP model, and the engines keep GPUs of their own.
    colocated = args.train.colocate_all_models and not args.eval.eval_only
    # --train.colocate_fsdp_models puts the reference and the critic on the actor's GPUs, where
    # they time-slice the actor's placement group. --train.colocate_all_models implies it.
    has_ref = args.algo.kl.init_coef > 0 and args.algo.kl.ref == "model"
    has_critic = args.algo.advantage.estimator == "gae"
    colocate_fsdp_models = args.train.colocate_fsdp_models and (has_ref or has_critic)

    actor_gpus = args.actor.num_nodes * args.actor.num_gpus_per_node

    # data.max_len is the shared total-context budget (prompt + generation),
    # so vLLM's max_model_len reads it directly. For VLM (image-tokenized
    # prompts) or multi-turn agents, set --data.max_len high enough to fit
    # the longest expanded prompt plus rollout.max_new_tokens.
    max_len = args.data.max_len
    # Models that share the actor's GPUs take slices of one placement group sized to the actor. Under
    # --train.colocate_all_models the engines are among them, so the group has to exist before they do.
    actor_bundles = [{"GPU": 1, "CPU": 1} for _ in range(actor_gpus)]
    pg = None
    if colocated:
        pg = placement_group(actor_bundles, strategy=model_placement_strategy())
        ray.get(pg.ready())
    # The IS correction, score centering and a KL to the rollout policy compare the rollout log-probs
    # with the trainer's, which are taken after temperature scaling: vLLM's "processed" log-probs.
    needs_rollout_logprobs = (
        args.algo.advantage.is_correction_level != "off"
        or args.algo.advantage.score_centering_top_k
        or (args.algo.kl.init_coef > 0 and args.algo.kl.ref == "rollout")
    )
    # Init vLLM before actor/ref placement. vLLM's mp backend asks Ray for
    # whole-node bundles (for example 8 GPUs); if actor/ref one-GPU bundles are
    # spread first, they fragment every node and the vLLM placement group can
    # remain pending forever.
    vllm_engines = create_vllm_engines(
        num_engines=args.vllm.num_engines,
        tensor_parallel_size=args.vllm.tensor_parallel_size,
        pretrain=args.actor.model_name_or_path,
        seed=args.train.seed,
        full_determinism=args.train.full_determinism_enable,
        enforce_eager=args.vllm.enforce_eager,
        max_model_len=max_len,
        gpu_memory_utilization=args.vllm.gpu_memory_utilization,
        logprobs_mode="processed_logprobs" if needs_rollout_logprobs else None,
        max_images_per_prompt=args.data.max_images_per_prompt,
        mm_encoder_attn_backend=args.vllm.mm_encoder_attn_backend,
        gdn_prefill_backend=args.vllm.gdn_prefill_backend,
        attention_backend=args.vllm.attention_backend,
        moe_backend=args.vllm.moe_backend,
        mamba_ssm_cache_dtype=args.vllm.mamba_ssm_cache_dtype,
        distributed_executor_backend=args.vllm.distributed_executor_backend,
        enable_expert_parallel=args.vllm.enable_expert_parallel,
        disable_custom_all_reduce=args.vllm.disable_custom_all_reduce,
        enable_prefix_caching=args.vllm.enable_prefix_caching,
        enable_chunked_prefill=args.vllm.enable_chunked_prefill,
        max_num_batched_tokens=args.vllm.max_num_batched_tokens,
        async_scheduling=args.vllm.async_scheduling,
        decode_context_parallel_size=args.vllm.decode_context_parallel_size,
        dtype=args.vllm.dtype,
        block_size=args.vllm.block_size,
        mtp_num_speculative_tokens=args.vllm.mtp_num_speculative_tokens,
        enable_return_routed_experts=args.train.routing_replay,
        pipeline_parallel_size=args.vllm.pipeline_parallel_size,
        data_parallel_size=args.vllm.data_parallel_size,
        max_logprobs=args.algo.advantage.score_centering_top_k,
        reload_mode=args.vllm.reload_mode,
        shared_pg=pg,
    )

    # Rollout gateway: serve each engine's OpenAI API + the vllm-router in front of them.
    # Rollouts run through a runner pool -> gateway (generation); weight sync still goes straight to
    # the engine workers (bypasses the gateway). Built before the FSDP models so --eval.eval_only can
    # score a checkpoint and return here without ever creating a policy actor.
    from molt.trainer.rollout.router import create_vllm_router

    # vllm_router MUST stay in scope for the whole run — the router actor dies if GC'd
    vllm_router, router_url = create_vllm_router(
        vllm_engines,
        policy=args.vllm.router_policy,
        balance=(args.vllm.router_balance_abs, args.vllm.router_balance_rel),
    )
    print(f"[rollout] gateway up at {router_url} fronting {len(vllm_engines)} engines", flush=True)

    from molt.trainer.rl_trainer import RLTrainer

    # Rollout sampling kwargs shared by the eval-only and training controllers.
    gen_kwargs = {
        "max_len": max_len,
        "max_new_tokens": args.rollout.max_new_tokens,
        "temperature": args.rollout.temperature,
        "top_p": args.rollout.top_p,
        # Score centering trains on the sampler's top-k per token; 0 = sampled-token log-prob only.
        "top_logprobs": args.algo.advantage.score_centering_top_k,
    }

    # Eval-only: score --eval.dataset once and exit, with NO training. vLLM already holds the HF
    # weights, so passing None actors keeps the whole training side unbuilt inside RLTrainer — the
    # policy/ref/critic FSDP models never load and their GPUs go to the eval.
    if args.eval.eval_only:
        eval_trainer = RLTrainer.remote(
            args.actor.model_name_or_path, strategy, None, None, vllm_engines, router_url=router_url, **gen_kwargs
        )
        print(f"[eval-only] {ray.get(eval_trainer.run_eval_only.remote())}", flush=True)
        return

    # Fail fast on GPU over-subscription: a placement that asks for more GPUs than the cluster has
    # never becomes ready, and the run would wait on it forever. FSDP models that share GPUs take
    # the actor's; otherwise the actor, the reference and the critic each take their own. The
    # engines hold num_engines x TP x PP x DP more, unless they are colocated.
    if colocate_fsdp_models:
        model_gpus = actor_gpus
    else:
        ref_gpus = args.ref.num_nodes * args.ref.num_gpus_per_node if has_ref else 0
        model_gpus = actor_gpus + ref_gpus + (actor_gpus if has_critic else 0)
    vllm_pp = args.vllm.pipeline_parallel_size
    vllm_dp = args.vllm.data_parallel_size
    vllm_gpus = 0 if colocated else args.vllm.num_engines * args.vllm.tensor_parallel_size * vllm_pp * vllm_dp
    total_gpus = int(ray.cluster_resources().get("GPU", 0))
    if total_gpus and model_gpus + vllm_gpus > total_gpus:
        raise RuntimeError(
            f"GPU over-subscription: FSDP models need {model_gpus} GPUs + vLLM "
            f"({args.vllm.num_engines} engines x TP{args.vllm.tensor_parallel_size} x PP{vllm_pp} x DP{vllm_dp}) = {vllm_gpus} GPUs = "
            f"{model_gpus + vllm_gpus} > {total_gpus} cluster GPUs. Lower --vllm.num_engines or add nodes. "
            f"(Otherwise placement deadlocks forever.)"
        )

    if colocate_fsdp_models:
        if has_ref:
            assert (
                args.actor.num_nodes == args.ref.num_nodes
                and args.actor.num_gpus_per_node == args.ref.num_gpus_per_node
            ), "num_nodes and num_gpus_per_node must match when colocating the actor and ref model."

        if pg is None:
            pg = placement_group(actor_bundles, strategy=model_placement_strategy())
            ray.get(pg.ready())

    model_kwargs = {
        "pg": pg,
        "num_gpus_per_actor": COLOCATED_GPU_SHARE if pg else 1,
        "duplicate_actors": get_model_parallel_size(args),
    }
    actor_model = RayActorGroup(args.actor.num_nodes, args.actor.num_gpus_per_node, PolicyModelActor, **model_kwargs)
    ref_model = None
    if has_ref:
        ref_model = RayActorGroup(args.ref.num_nodes, args.ref.num_gpus_per_node, ReferenceModelActor, **model_kwargs)
    # PPO critic: its own group with the actor's world size / mesh, on the actor's GPUs (shared
    # placement group) under --train.colocate_fsdp_models and on its own otherwise. Only for gae.
    critic_model = None
    if has_critic:
        critic_model = RayActorGroup(
            args.actor.num_nodes, args.actor.num_gpus_per_node, CriticModelActor, **model_kwargs
        )

    policy_trainer = RLTrainer.remote(
        args.actor.model_name_or_path,
        strategy,
        actor_model,
        ref_model,
        vllm_engines,
        critic_model_group=critic_model,
        router_url=router_url,
        **gen_kwargs,
    )

    max_steps = ray.get(policy_trainer.get_max_steps.remote())
    # The actor's LR scheduler must be sized to the optimizer steps it ACTUALLY takes.
    # With a PPO critic, the actor is frozen for the first `freezing_steps` (critic
    # warmup) and never advances its scheduler then, so sizing it to the full
    # `max_steps` would shift its warmup/decay and never reach min_lr.
    actor_max_steps = max(1, max_steps - (args.actor.freezing_steps if has_critic else 0))

    # Colocated, the engines are offloaded for everything the FSDP models do on the GPUs: their load
    # and the final export here, the training steps and checkpoint saves in the trainer. For the load
    # they keep a CPU copy of the checkpoint, which the weight check at the end of it compares against.
    fsdp_groups = [group for group in (actor_model, ref_model, critic_model) if group]
    if colocated:
        offload_vllm_reload_fsdp(vllm_engines, fsdp_groups)

    refs = []
    refs.extend(
        actor_model.async_init_model_from_pretrained(
            strategy, args.actor.model_name_or_path, actor_max_steps, vllm_engines
        )
    )
    if ref_model is not None:
        ref_path = args.ref.model_name_or_path or args.actor.model_name_or_path
        refs.extend(ref_model.async_init_model_from_pretrained(strategy, ref_path))
    if critic_model is not None:
        # The critic trains on every rollout batch, with --critic.max_epochs passes where the actor
        # makes --train.max_epochs, and max_steps counts the actor's passes: scale its schedule.
        critic_epochs = args.critic.max_epochs or args.train.max_epochs
        critic_max_steps = max_steps // args.train.max_epochs * critic_epochs
        # The critic's worker resolves its checkpoint: --critic.model_name_or_path, else this path.
        refs.extend(
            critic_model.async_init_model_from_pretrained(strategy, args.actor.model_name_or_path, critic_max_steps)
        )
    ray.get(refs)
    if colocated:
        offload_fsdp_reload_vllm(vllm_engines, fsdp_groups)

    ray.get(policy_trainer.fit.remote())

    if not args.ckpt.disable_final_save:
        if colocated:
            offload_vllm_reload_fsdp(vllm_engines, fsdp_groups)  # the export gathers the full weights; rollout is over
        ray.get(actor_model.async_export_hf_model())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    from molt.cli.common_args import (
        add_ckpt_args,
        add_fsdp_args,
        add_logger_args,
        add_optimizer_args,
        resolve_ckpt_retention,
    )

    # ====================== Shared blocks (same surface as train_sft) ======================
    add_fsdp_args(parser)
    add_optimizer_args(parser, prefix="actor.", default_adam_lr=1e-6)
    add_ckpt_args(parser, default_ckpt_path="./ckpt/checkpoints_rl_ray")
    parser.add_argument(
        "--ckpt.best_metric_key",
        type=str,
        default="",
        help="Eval metric key for best checkpoint saving (e.g., eval_default_pass1). "
        "Empty string auto-detects first pass1 metric. Set to 'none' to disable best checkpoint saving.",
    )
    parser.add_argument(
        "--ckpt.warm_resume_rollouts",
        action="store_true",
        help="At each train step, save the rollout groups that finished but were not trained yet, "
        "so a resumed async run trains them immediately instead of idling ~one generation while "
        "the pipeline refills. Opt-in/experimental; best-effort — a failed save or missing file "
        "falls back to a normal resume.",
    )
    add_logger_args(parser, default_wandb_project="molt_train_rl", run_name_prefix="rl")

    # ====================== RL-specific arguments ======================
    # Model
    parser.add_argument("--actor.model_name_or_path", type=str, default=None, help="HF model name or path")
    parser.add_argument(
        "--actor.gradient_checkpoint",
        nargs="?",
        const="full",
        default="full",
        help="Activation-checkpointing mode (string): 'full' = full-block AC (AutoModel "
        "recipe default), 'selective' = TorchTitan per-op AC, 'none'/'off'/'' = disable.",
    )
    parser.add_argument("--actor.aux_loss_coef", type=float, default=0, help="MoE balancing loss")
    parser.add_argument(
        "--actor.freezing_steps",
        type=int,
        default=0,
        help="Critic warmup: freeze the actor's policy update for the first N optimizer steps so "
        "the value model fits the initial rollouts before its early, high-variance advantages move "
        "the policy. The critic keeps training while frozen. 0 disables; only applies with "
        "--algo.advantage.estimator gae.",
    )
    parser.add_argument(
        "--actor.freeze_visual_encoder",
        action="store_true",
        default=False,
        help="Freeze vision encoder weights (only train language model). Reduces the trainer's memory; "
        "the weight sync still sends them.",
    )
    parser.add_argument(
        "--actor.freeze_moe_router",
        action="store_true",
        default=False,
        help="Freeze the MoE router/gate weights so routing is held fixed during training, which "
        "stabilizes MoE training and keeps the vLLM-vs-actor routing identical.",
    )
    parser.add_argument(
        "--actor.freeze_ngram_embedding",
        action="store_true",
        default=False,
        help="Freeze the n-gram embedding table of a model that has one (Qwen4-35B-A3B: 20.5B of its 56B "
        "parameters), in the actor and the critic. It is not trained and not synced to vLLM, which keeps "
        "the checkpoint's table.",
    )
    parser.add_argument(
        "--actor.mtp_loss_coef",
        type=float,
        default=0.0,
        help="Train the checkpoint's multi-token-prediction head during RL, on the rollouts' own tokens, so that "
        "the draft of --vllm.mtp_num_speculative_tokens keeps up with the policy. The loss is Megatron-Core's MTP "
        "loss, as slime and verl use it, with this scaling factor over the number of MTP layers (0 = off; 0.1 "
        "to 0.2 is usual). The head's inputs are detached: the loss updates the MTP block alone and reaches no "
        "policy weight. With speculative decoding on, every weight sync also sends the head to the engines' "
        "draft. Logs mtp_loss.",
    )
    parser.add_argument(
        "--actor.mtp_detach_heads",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With --actor.mtp_loss_coef: detach the hidden states and the embeddings that enter the MTP head, so "
        "that its loss trains the MTP block alone (Megatron's mtp_detach_heads). --no-actor.mtp_detach_heads lets "
        "the loss also train the policy through them. The output head is read without gradient either way.",
    )

    # LoRA (0 = off, full fine-tune)
    parser.add_argument("--actor.lora_dim", type=int, default=0, help="LoRA rank; 0 disables LoRA.")
    parser.add_argument("--actor.lora_alpha", type=int, default=32, help="LoRA alpha; scale = alpha / dim.")
    parser.add_argument(
        "--actor.lora_target_modules",
        type=str,
        nargs="+",
        default=None,
        help="Wildcard patterns matched against FULL module names (AutoModel "
        "ModuleMatcher), e.g. '*.q_proj' '*.v_proj' — bare leaf names like 'q_proj' "
        "match nothing. Default: all linear layers (match_all_linear). On MoE models, "
        "name targets explicitly to keep the router gate out of the patch set.",
    )
    parser.add_argument(
        "--ref.model_name_or_path",
        type=str,
        default=None,
        help="Reference/teacher checkpoint. Defaults to the actor checkpoint (standard KL-to-init RL). "
        "Set to a different (e.g. larger, same-tokenizer) model for on-policy distillation.",
    )
    # Critic (PPO value model; used only when --algo.advantage.estimator gae). Its own actor group
    # with its own --critic.* optimizer; it shares the actor's GPUs under --train.colocate_fsdp_models.
    parser.add_argument(
        "--critic.model_name_or_path",
        type=str,
        default=None,
        help="Critic init checkpoint (a reward model or the policy). Defaults to the actor checkpoint.",
    )
    parser.add_argument(
        "--critic.value_clip",
        type=float,
        default=0.2,
        help="PPO value-clip range for the value loss.",
    )
    parser.add_argument(
        "--critic.freeze_moe_router",
        action="store_true",
        default=False,
        help="Freeze the critic's MoE router/gate weights. They are frozen as well whenever "
        "--actor.freeze_moe_router is set; this flag freezes the critic's alone.",
    )
    parser.add_argument(
        "--critic.max_epochs",
        type=int,
        default=None,
        help="Optimization epochs the critic runs per RL step; defaults to --train.max_epochs. Set "
        "higher to fit the value function harder each step (a PPO critic often wants more passes).",
    )
    # Independent critic optimizer + scheduler + grad-clip ("critic." prefix), so the
    # value model can use its own LR/optimizer (PPO critics often want a higher LR).
    add_optimizer_args(parser, prefix="critic.", default_adam_lr=5e-6)

    # Data
    parser.add_argument("--data.prompt_dataset", type=str, default=None, help="HF dataset name or path")
    parser.add_argument(
        "--data.prompt_probs",
        type=str,
        default=None,
        help="sampling probs for datasets",
    )
    parser.add_argument("--data.prompt_split", type=str, default="train")
    parser.add_argument("--data.max_samples", type=int, default=int(1e8), help="Max number of samples")
    parser.add_argument("--data.max_len", type=int, default=2048, help="Max total sequence length (prompt + response)")
    parser.add_argument("--data.input_key", type=str, default="input", help="JSON dataset key")
    parser.add_argument(
        "--data.label_key",
        type=str,
        default=None,
        help="Dataset column holding the ground-truth answer/label used for reward scoring.",
    )
    parser.add_argument(
        "--data.tools_key",
        type=str,
        default=None,
        help="Dataset key whose value is a list of OpenAI function-call schemas; rendered "
        "into the chat template (see Qwen `tools=`) so the model is taught the native "
        "<tool_call>{...}</tool_call> emission format without manual prompt engineering.",
    )
    parser.add_argument(
        "--data.apply_chat_template",
        action="store_true",
        default=False,
        help="Dataset rows are chat messages. Step runners render them here with the HF chat "
        "template; chat agents require this flag and hand the raw messages to the chat server, "
        "which renders them once with the model's own template.",
    )
    parser.add_argument("--data.image_key", type=str, default="images", help="Dataset key for image paths/URLs")
    parser.add_argument(
        "--data.max_images_per_prompt", type=int, default=0, help="Max images per prompt for vLLM (0 = text-only)"
    )
    parser.add_argument("--data.disable_fast_tokenizer", action="store_true", default=False)
    parser.add_argument(
        "--data.dataloader_num_workers",
        type=int,
        default=0,
        help="Number of dataloader workers for IO (for Ray training, ensure sufficient CPU resources per actor)",
    )

    # Algorithm: advantage estimation, KL, policy clipping, reward shaping
    parser.add_argument(
        "--algo.advantage.estimator",
        type=str,
        choices=[
            "reinforce",
            "rloo",
            "reinforce_baseline",
            "grpo",
            "dr_grpo",
            "on_policy_distill",
            "gae",
            "flash_reinforce",
        ],
        default="reinforce",
        help="Advantage estimation method: reinforce, rloo, reinforce_baseline, grpo, dr_grpo, "
        "on_policy_distill (per-token reverse KL to the --ref.model_name_or_path teacher), gae "
        "(PPO value baseline — builds a critic, on its own GPUs unless --train.colocate_fsdp_models; "
        "see --critic.*), or flash_reinforce "
        "(FlashREINFORCE: reward minus the rollout-batch mean, no group, no whitening — the "
        "n_samples_per_prompt=1 estimator; see examples/scripts/quick_start/rl_flash_reinforce_r1d_1p5b.sh)",
    )
    parser.add_argument("--algo.advantage.gamma", type=float, default=1, help="discount factor")
    parser.add_argument(
        "--algo.advantage.lam",
        type=lambda s: s if s == "length_adaptive" else float(s),
        default=1.0,
        help="GAE lambda (PPO only). 1.0 = Monte-Carlo return minus the value baseline. `length_adaptive` "
        "(VAPO, https://arxiv.org/abs/2504.05118): each sample's lambda is max(0, 1 - 1/(alpha * H)), H its "
        "generated tokens, and the value target uses lambda 1 (decoupled GAE).",
    )
    parser.add_argument(
        "--algo.advantage.length_adaptive_alpha",
        type=float,
        default=0.5,
        help="alpha of `--algo.advantage.lam length_adaptive`. The outcome reward keeps about exp(-1/alpha) of "
        "the weight at the first token whatever the length (0.1: 5e-5, 0.5: 0.14, 1.5: 0.51).",
    )
    parser.add_argument(
        "--algo.advantage.no_whiten",
        action="store_true",
        default=False,
        help="skip cross-batch advantage whitening — use raw returns (no mean-center, no std). "
        "Affects the whitening estimators (reinforce / reinforce_baseline / gae); for a no-std GRPO "
        "use --algo.advantage.estimator dr_grpo. Useful in single-rollout / async where the batch "
        "mean/std couple samples and are a noisy moving target.",
    )
    # Train/rollout (FSDP-actor vs vLLM) logprob-mismatch importance-sampling correction.
    parser.add_argument(
        "--algo.advantage.is_correction_level",
        type=str,
        default="off",
        choices=["off", "token", "seq", "geo"],
        help="Granularity of the gated statistic: off (correction disabled), token (each token), "
        "seq (ratio: product = exp(sum), unbiased/high-variance; binary_kl/tv: per-sequence mean), "
        "geo (per-seq geometric mean ratio = exp(mean), balanced). seq/geo are rejection filters and "
        "require --algo.advantage.is_correction_mode mask.",
    )
    parser.add_argument(
        "--algo.advantage.is_correction_gating",
        type=str,
        default="ratio",
        choices=["ratio", "binary_kl", "tv"],
        help="Statistic the IS-correction gate reads: ratio (the importance weight itself, TIS) or the sampled-token "
        "binary_kl / tv divergence between rollout and train policy (a trust region; FlashREINFORCE = binary_kl at "
        "level seq, the per-sequence mean). Divergences only mask, with --algo.advantage.is_correction_threshold "
        "delta.",
    )
    parser.add_argument(
        "--algo.advantage.is_correction_mode",
        type=str,
        default="mask",
        choices=["mask", "clip", "trunc"],
        help="Bound treatment (token level only for clip/trunc): mask (drop out-of-band units, zero "
        "gradient), clip (clamp the weight into [low, high]), trunc (clamp only the upper tail).",
    )
    parser.add_argument(
        "--algo.advantage.score_centering_top_k",
        type=int,
        default=0,
        help="Score centering (https://arxiv.org/abs/2609.20807): record the rollout sampler's top-k log-probs per "
        "generated token and subtract its expected score from the policy loss, so vLLM/trainer drift cancels "
        "without an importance ratio. 0 = off; the paper uses 128 and reports 32 within noise at a quarter of the "
        "payload. Needs one update per batch (--train.max_epochs 1), --rollout.top_p 1.0 and fsdp tp_size 1; "
        "composes with is_correction_level token (mode trunc/clip/mask = the paper's TIS/MIS variants).",
    )
    parser.add_argument(
        "--algo.advantage.is_correction_threshold",
        type=float,
        nargs="+",
        default=[0.5, 5.0],
        help="Bounds on the gated statistic: LOW HIGH is the [low, high] band on the off-policy IS ratio "
        "pi_train/pi_rollout; a single HIGH is an upper bound only (no lower bound, e.g. a trust-region delta).",
    )
    parser.add_argument(
        "--algo.kl.use_loss",
        action="store_true",
        default=False,
        help="Add the KL term to the loss, as GRPO does. Off: reinforce, gae and on_policy_distill subtract "
        "coef * KL from the per-token reward instead, and the other estimators have no KL term.",
    )
    parser.add_argument(
        "--algo.kl.estimator",
        type=str,
        default="k1",
        choices=["k1", "k2", "k3"],
        help=(
            "In GRPO, k3 is utilized as the loss function, while k2, when used as the loss, is nearly equivalent to k1. "
            "The KL runs from the distribution that sampled the tokens to the other one: the policy with "
            "--algo.kl.ref model, the rollout policy with --algo.kl.ref rollout (k3 takes the matching form)."
        ),
    )
    parser.add_argument(
        "--algo.kl.ref",
        type=str,
        default="rollout",
        choices=["model", "rollout"],
        help=(
            "What the KL term compares the policy to. rollout (default): the policy that generated the samples, "
            "read from the log-probs vLLM returns with them -- no reference workers, so no extra memory; the "
            "trainer-generator KL of https://huggingface.co/blog/NormalUhr/sfc-kl (pair with --algo.kl.use_loss "
            "--algo.kl.estimator k3). model: a frozen reference model on its own GPUs (--ref.*); on_policy_distill "
            "always uses it (the teacher)."
        ),
    )
    parser.add_argument(
        "--algo.kl.init_coef",
        type=float,
        default=None,
        help="KL coefficient. Defaults to 0 (no KL term, no reference workers); on_policy_distill defaults to 1.0.",
    )
    parser.add_argument(
        "--algo.kl.target",
        type=float,
        default=None,
        help=(
            "Target KL for adaptive control. Set to a positive value to adjust the "
            "KL coefficient so measured KL moves toward this target; leave unset "
            "to keep the coefficient fixed at --algo.kl.init_coef."
        ),
    )
    parser.add_argument(
        "--algo.kl.horizon",
        type=int,
        default=10000,
        help=(
            "Adaptive-KL horizon in rollout samples; larger values produce slower "
            "coefficient updates. Used only when --algo.kl.target is set."
        ),
    )
    parser.add_argument(
        "--algo.dynamic_filtering_enable", action="store_true", default=False, help="Enable dynamic filtering"
    )
    parser.add_argument(
        "--algo.dynamic_filtering_range", nargs=2, default=(0, 1), type=float, help="Dynamic filtering rewards range"
    )
    parser.add_argument(
        "--actor.eps_clip_low_high",
        type=float,
        nargs=2,
        default=(0.2, 0.2),
        help="Policy clip LOW HIGH. ppo, fipo and gspo clamp the ratio to [1 - LOW, 1 + HIGH]; cispo ignores LOW and "
        "reads HIGH as the absolute ratio ceiling (e.g. 1.2).",
    )
    parser.add_argument("--actor.dual_clip", type=float, default=None, help="Dual-clip policy objective")
    parser.add_argument(
        "--actor.loss_mode",
        type=str,
        default="ppo",
        choices=["ppo", "cispo", "gspo", "fipo"],
        help="Policy-gradient surrogate: ppo (clipped min(surr1,surr2), optionally --actor.dual_clip) or "
        "cispo (https://arxiv.org/abs/2506.13585 — clips only the upper side of the IS ratio, "
        "stop-gradient through that weight, gradient flows through log-probs only; pass "
        "--actor.eps_clip_low_high's high value as the absolute ratio ceiling, e.g. 1.2, not a +offset; "
        "--actor.dual_clip is rejected in this mode) or "
        "gspo (https://arxiv.org/abs/2507.18071 — clips ONE ratio per sequence, its geometric mean, "
        "so a single outlier token cannot clip the whole update; aggregated with molt's global "
        "token-mean denominator, not the paper's per-sequence 1/|y|; --actor.dual_clip is rejected). "
        "fipo (https://arxiv.org/abs/2603.19835) reweights PPO advantages by Future-KL and supports --actor.dual_clip.",
    )

    def optional_float(value):
        return None if value.lower() == "none" else float(value)

    parser.add_argument("--actor.fipo.decay_rate", type=float, default=32.0, help="Future-KL half-life in tokens.")
    parser.add_argument(
        "--actor.fipo.gamma", type=float, default=None, help="Discount in [0, 1] overriding the half-life."
    )
    parser.add_argument("--actor.fipo.alpha", type=float, default=1.0, help="Scale Future-KL before exponentiation.")
    parser.add_argument(
        "--actor.fipo.kl_mode",
        type=str,
        default="k1",
        choices=["k1", "k2", "k3"],
        help="Future-KL signal. k1 uses the signed current minus old log-probability.",
    )
    parser.add_argument(
        "--actor.fipo.clip_low_high",
        type=optional_float,
        nargs=2,
        default=(1.0, 1.2),
        help="Absolute influence weight bounds LOW HIGH. Use none to omit either bound.",
    )
    parser.add_argument(
        "--actor.fipo.safety_threshold",
        type=optional_float,
        default=2.0,
        help="Above this policy ratio, clamp negative-advantage weights to [safety_min_weight, 1]. Use none to disable.",
    )
    parser.add_argument(
        "--actor.fipo.safety_min_weight", type=float, default=0.8, help="Lower bound for the safety clamp."
    )
    parser.add_argument(
        "--actor.fipo.dual_clip_participation_mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Exclude tokens above --actor.dual_clip from the Future-KL sum.",
    )
    parser.add_argument(
        "--actor.fipo.max_future_kl", type=float, default=20.0, help="Bound the magnitude of Future-KL before scaling."
    )
    parser.add_argument(
        "--actor.fipo.chunk_size", type=int, default=128, help="Tokens per block in the exact reverse scan."
    )
    parser.add_argument(
        "--actor.entropy_coef",
        type=float,
        default=None,
        help=(
            "Entropy coefficient. Any nonzero value enables entropy computation and "
            "logs entropy_loss; positive values encourage higher entropy. "
            "0 or unset skips entropy computation."
        ),
    )
    parser.add_argument(
        "--actor.loss_agg_mode",
        type=str,
        default="token-mean",
        choices=["token-mean", "seq-mean-token-mean", "prompt-mean-token-mean"],
        help="Policy-loss aggregation: token-mean (global token mean), seq-mean-token-mean (every sequence weighs "
        "the same) or prompt-mean-token-mean (token mean inside each prompt's rollouts, then every prompt weighs "
        "the same).",
    )
    parser.add_argument("--reward.clip_range", type=float, nargs=2, default=(-10, 10), help="Reward clip range")
    parser.add_argument(
        "--reward.overlong_buffer_len",
        type=float,
        default=None,
        help="DAPO-style context penalty: subtract factor * clamp((peak_context_length - "
        "(data.max_len - buffer)) / buffer, 0, 1). Peak context includes prompt, generated "
        "tokens, tool feedback and expanded image tokens; take the maximum across segments "
        "after history compaction. Uses data.max_len, independently of the per-turn "
        "rollout.max_new_tokens (which may be unset). Unset disables it.",
    )
    parser.add_argument(
        "--reward.overlong_penalty_factor",
        type=float,
        default=1.0,
        help="Maximum magnitude of the overlong penalty. No effect without --reward.overlong_buffer_len.",
    )
    parser.add_argument(
        "--reward.stop_properly_penalty_coef",
        type=float,
        default=None,
        help="ProRL-style stop-properly penalty: scale truncated-rollout rewards by this "
        "coefficient in [0, 1], or set them to this value if negative. Note: 'truncated' in "
        "Molt covers vLLM finish_reason=length AND context exhaustion AND env turn caps. "
        "Unset disables it.",
    )

    # Rollout / generation
    parser.add_argument("--train.agent_path", type=str, default=None, help="Agent script path")
    # -- vLLM engine --
    parser.add_argument("--vllm.num_engines", type=int, default=None, help="number of vLLM engines (required, > 0)")
    parser.add_argument(
        "--vllm.tensor_parallel_size",
        type=int,
        default=1,
        help="tensor parallel size of vLLM Engine for multi-GPU inference",
    )
    parser.add_argument(
        "--vllm.pipeline_parallel_size",
        type=int,
        default=1,
        help="pipeline parallel size per vLLM engine. For a giant MoE that overflows a "
        "node, set TP to the node GPU count and PP to the node span (TP*PP GPUs/engine, "
        "ray executor): PP hands off between stages point-to-point across nodes instead "
        "of a cross-node TP all-reduce every layer.",
    )
    parser.add_argument(
        "--vllm.data_parallel_size",
        type=int,
        default=1,
        help="data parallel size per vLLM engine (mp DP backend, single node). vLLM has no standalone "
        "expert-parallel size: EP = TP * DP, so raise DP to decouple EP from TP "
        "(DeepSeek-V3-style TP8+DP4 attention -> EP32 experts). An engine spans TP*DP GPUs; requires "
        "--vllm.enable_expert_parallel and the mp executor, and excludes --vllm.pipeline_parallel_size > 1.",
    )
    parser.add_argument(
        "--vllm.sync_backend",
        type=str,
        default="nccl",
        help="No effect: the trainer -> vLLM weight sync backend follows --train.colocate_all_models (CUDA IPC "
        "when colocated, NCCL otherwise). Kept so existing command lines parse.",
    )
    parser.add_argument(
        "--vllm.reload_mode",
        type=str,
        default="layerwise",
        choices=["layerwise", "auto", "direct"],
        help="How vLLM reloads weights on a sync (its VLLM_RELOAD_MODE). layerwise: a weight the trainer does not "
        "send (a module it never builds) keeps its checkpoint value. auto: direct reload where vLLM supports it, "
        "faster, but every sync must carry every weight the engine loaded, or it fails. direct: as auto, and fail "
        "instead of falling back to layerwise where direct reload is not supported.",
    )
    parser.add_argument("--vllm.enforce_eager", action="store_true", default=False, help="Disable CUDA graph in vLLM")
    parser.add_argument(
        "--vllm.router_policy",
        type=str,
        default="cache_aware",
        help="vllm-router policy (default cache_aware: token-prefix affinity keeps a rollout's turns on one "
        "engine and falls back to the shortest queue when engines are imbalanced; "
        "consistent_hash | round_robin | power_of_two | random)",
    )
    parser.add_argument(
        "--vllm.router_balance_abs",
        type=int,
        default=10,
        help="cache_aware keeps a rollout's turns on one engine until (max_in_flight - min_in_flight) "
        "exceeds this AND max > --vllm.router_balance_rel * min. The router's own 64 is sized for a "
        "serving fleet and is unreachable when one batch puts --rollout.vllm_generate_batch_size prompts "
        "in flight.",
    )
    parser.add_argument(
        "--vllm.router_balance_rel",
        type=float,
        default=1.2,
        help="The ratio half of the cache_aware load-balance trigger (the router's own default is 1.5).",
    )
    parser.add_argument(
        "--vllm.mtp_num_speculative_tokens",
        type=int,
        default=0,
        help="MTP speculative-decoding tokens for rollout (0=off). >0 enables multi-token "
        "prediction in vLLM; the draft is auto-detected from the checkpoint's MTP head "
        "(Qwen3.6-MoE). Lossless (target verifies every token). 1 is a good default.",
    )
    parser.add_argument("--vllm.dtype", type=str, default="bfloat16", help="vLLM inference dtype")
    parser.add_argument(
        "--vllm.gpu_memory_utilization",
        type=float,
        default=None,
        help="vLLM gpu_memory_utilization: the engines' share of each GPU. Defaults to 0.95, and to 0.85 under "
        "--train.colocate_all_models, where the FSDP models' processes keep their CUDA and NCCL state on the "
        "GPU while the engines generate.",
    )
    parser.add_argument(
        "--vllm.mm_encoder_attn_backend",
        type=str,
        default=None,
        help="Optional vLLM vision encoder attention backend, e.g. TORCH_SDPA.",
    )
    parser.add_argument(
        "--vllm.gdn_prefill_backend",
        type=str,
        choices=("flashinfer", "triton"),
        default=None,
        help="Optional vLLM GDN prefill backend for Qwen3-style linear attention layers.",
    )
    parser.add_argument(
        "--vllm.attention_backend",
        type=str,
        default=None,
        help="Optional vLLM attention backend (FLASH_ATTN/FLASHINFER/TRITON_ATTN/FLEX_ATTENTION). "
        "Pass TRITON_ATTN to bypass AOT-compiled FA2/FlashInfer kernels on older drivers.",
    )
    parser.add_argument(
        "--vllm.moe_backend",
        type=str,
        default=None,
        help="Optional vLLM fused-MoE kernel backend (triton, flashinfer_trtllm, flashinfer_cutlass; default: "
        "vLLM's choice, FlashInfer TRT-LLM for bf16 MoE on Blackwell).",
    )
    parser.add_argument(
        "--vllm.block_size",
        type=int,
        default=None,
        help="vLLM KV cache block size (tokens). MiniMax-M3 MSA sparse attention requires 128; "
        "vLLM's default (16) raises 'No common block size' across M3's dense+sparse layers.",
    )
    parser.add_argument(
        "--vllm.mamba_ssm_cache_dtype",
        type=str,
        choices=("auto", "float32", "float16"),
        default=None,
        help="vLLM Mamba SSM state-cache dtype. Force 'float32' for hybrid Mamba2 models "
        "(NemotronH/omni3): vLLM defaults NemotronH to float16, so the recurrent SSM scan "
        "accumulates error over the rollout and rollout log-probs drift from the fp32 training "
        "recompute (inflates vllm_kl / seq-mask-TIS filtering).",
    )
    parser.add_argument(
        "--vllm.distributed_executor_backend",
        type=str,
        choices=("ray", "mp", "uni"),
        default=None,
        help="Optional vLLM distributed executor backend override.",
    )
    parser.add_argument(
        "--vllm.enable_expert_parallel",
        action="store_true",
        default=False,
        help="Enable vLLM TP+EP hybrid: experts EP-sharded across the TP ranks (Qwen3.5/3.6 MoE).",
    )
    parser.add_argument(
        "--vllm.disable_custom_all_reduce",
        action="store_true",
        default=False,
        help=(
            "Disable vLLM's custom all-reduce kernel and fall back to NCCL. "
            "Useful when custom all-reduce fails because GPU P2P or CUDA IPC "
            "is unavailable or incompatible."
        ),
    )
    # vLLM throughput features. `chunked_prefill` and `async_scheduling` stay None so vLLM's own
    # auto-resolution decides (both default ON for non-encoder-decoder models with mp/uniproc executors).
    parser.add_argument(
        "--vllm.enable_prefix_caching",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="vLLM prefix KV cache. Multi-turn rollouts re-prefill the growing history each turn; "
        "prefix caching cuts that cost. The trainer invalidates the cache after every weight "
        "broadcast, including the blocks held by requests that straddle it — without that, "
        "rollouts get served KV computed under the previous policy. Off by default: it makes "
        "the rollout/train logprob drift arrive sooner and larger. Incompatible with MTP "
        "speculative decoding.",
    )
    parser.add_argument(
        "--vllm.enable_chunked_prefill",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="vLLM chunked prefill (default: vLLM auto — True for non-encoder-decoder models).",
    )
    parser.add_argument(
        "--vllm.max_num_batched_tokens",
        type=int,
        default=None,
        help="vLLM scheduler token budget per iteration (default: vLLM auto, ~2048 with chunked "
        "prefill). Set >= max_model_len so every prefill fits in one chunk and a recurrent-state "
        "model (Mamba2/GDN) never hands its state across chunk boundaries.",
    )
    parser.add_argument(
        "--vllm.async_scheduling",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="vLLM async scheduling (default: vLLM auto — True for mp/uniproc executors with no spec-decode).",
    )
    parser.add_argument(
        "--vllm.decode_context_parallel_size",
        type=int,
        default=1,
        help="vLLM decode-context-parallel size; shards KV cache across decode workers for long contexts.",
    )
    # -- sampling & rollout batching --
    parser.add_argument(
        "--rollout.batch_size",
        type=int,
        default=1024,
        help="Prompts per rollout batch: a training step takes this many finished prompt groups, each with its "
        "--rollout.n_samples_per_prompt rollouts.",
    )
    parser.add_argument(
        "--rollout.num_runners",
        type=int,
        default=2,
        help="Number of runner-pool actors (rollouts + in-process reward grading). Rollouts "
        "are dispatched one per call, so up to vllm_generate_batch_size * n_samples_per_prompt runners stay busy.",
    )
    parser.add_argument(
        "--rollout.vllm_generate_batch_size",
        type=int,
        default=None,
        help="Prompts kept in flight at once; defaults to --rollout.batch_size. A larger value turns on "
        "--train.partial_rollout_enable: the surplus stays in flight across the weight sync.",
    )
    parser.add_argument("--rollout.micro_batch_size", type=int, default=1)
    parser.add_argument(
        "--rollout.max_new_tokens",
        type=int,
        default=None,
        help="Max tokens to generate per sample. If None, dynamically computed as max_len - prompt_len per sample.",
    )
    parser.add_argument("--rollout.max_tokens_per_gpu", type=int, default=None)
    parser.add_argument(
        "--rollout.n_samples_per_prompt", type=int, default=1, help="number of responses for each prompt in generation"
    )
    parser.add_argument("--rollout.top_p", type=float, default=1.0)
    parser.add_argument("--rollout.temperature", type=float, default=1.0)

    # Training (loop hyperparameters; optimizer/scheduler/grad-clip are in the shared block above)
    parser.add_argument("--train.batch_size", type=int, default=128, help="Global training batch size")
    parser.add_argument("--train.micro_batch_size", type=int, default=1, help="batch size per GPU")
    parser.add_argument("--train.max_tokens_per_gpu", type=int, default=16192)
    parser.add_argument("--train.max_epochs", type=int, default=1)
    parser.add_argument("--train.num_episodes", type=int, default=1)
    parser.add_argument("--train.seed", type=int, default=42)
    parser.add_argument(
        "--train.full_determinism_enable",
        action="store_true",
        default=False,
        help="Enable reproducible behavior during distributed training",
    )
    parser.add_argument(
        "--train.dynamic_batch_enable",
        action="store_true",
        default=False,
        help="Size the micro-batches by a token budget (--train.max_tokens_per_gpu) instead of "
        "--train.micro_batch_size samples. Requires --fsdp.packing_samples.",
    )
    parser.add_argument(
        "--train.force_on_policy",
        action="store_true",
        default=False,
        help=(
            "Force true on-policy updates: accumulate gradients over the ENTIRE flattened rollout "
            "batch and run a single optimizer step at the final microbatch, instead of splitting "
            "the rollout into several train.batch_size / grad-accum windows. Needed for multi-turn "
            "flatten, where the per-rollout sample count is variable and a fixed train.batch_size "
            "would make every step after the first off-policy and drop the trailing samples. "
            "Requires --train.max_epochs 1."
        ),
    )

    # Distributed: Ray actor/ref placement + async pipelining (FSDP TP/CP/EP sizes are in the shared block above)
    parser.add_argument("--actor.num_nodes", type=int, default=1, help="number of nodes for actor")
    parser.add_argument("--actor.num_gpus_per_node", type=int, default=8, help="number of gpus per node for actor")
    parser.add_argument("--ref.num_nodes", type=int, default=1, help="number of nodes for reference")
    parser.add_argument("--ref.num_gpus_per_node", type=int, default=8, help="number of gpus per node for reference")
    parser.add_argument(
        "--train.colocate_fsdp_models",
        action="store_true",
        default=False,
        help="Colocate the FSDP models (actor, reference, critic) on the actor's GPUs (they time-slice the same GPUs).",
    )
    parser.add_argument(
        "--train.colocate_all_models",
        action="store_true",
        default=False,
        help="Run every model on the actor's GPUs: the FSDP models, as --train.colocate_fsdp_models does, and "
        "the vLLM engines. Rollout and training take turns on the GPUs, and whoever is not working leaves "
        "them: the engines sleep through a training step, the FSDP models wait in CPU memory through a "
        "rollout. A run needs half the GPUs; it gives up the generate/train overlap and moves the models "
        "every step. --vllm.num_engines defaults to as many engines of --vllm.tensor_parallel_size GPUs as "
        "the actor's GPUs hold. Requests in flight are kept across a training step under "
        "--train.partial_rollout_enable; without it the run is synchronous (--train.force_sync_mode).",
    )
    parser.add_argument("--train.async_queue_size", type=int, default=1, help="Queue size for async sampler<->trainer")
    parser.add_argument(
        "--train.partial_rollout_enable",
        action="store_true",
        default=False,
        help="Use vLLM pause/resume during weight sync so generation can overlap with training.",
    )
    parser.add_argument(
        "--train.force_sync_mode",
        action="store_true",
        default=False,
        help="Strictly on-policy: free the rollout slot only AFTER train_step refits vLLM, so the "
        "next batch is generated with the same weights the trainer recomputes it under. Removes the "
        "1-step-stale rollout that inflates vllm_kl on routing-sensitive MoE checkpoints, at the "
        "cost of the generate/train overlap.",
    )
    parser.add_argument(
        "--train.routing_replay",
        action="store_true",
        default=False,
        help="R3: capture the rollout router's per-token expert selection (vLLM) and replay it in "
        "the training forward (AutoModel RouterReplay) so MoE training/rollout routing match. "
        "MoE models only; turns on --vllm.enable_prefix_caching (the capture requires it); incompatible "
        "with --train.partial_rollout_enable (preemption drops routing).",
    )
    # Debug / repro: dump a rollout batch and replay it train-only (skip generation) to
    # iterate on the training+refit path in isolation; check_weight_update_equal proves the weight sync.
    parser.add_argument(
        "--train.rollout_dump_dir",
        type=str,
        default=None,
        help="Save each rollout batch to <dir>/rollout_step{N}.pt for later train-only replay.",
    )
    parser.add_argument(
        "--train.rollout_replay_dir",
        type=str,
        default=None,
        help="Load <dir>/rollout_step{N}.pt instead of generating (train-only replay).",
    )
    parser.add_argument(
        "--train.check_weight_update_equal",
        action="store_true",
        default=False,
        help="Before the first update, zero the vLLM weights, sync them from the actor and verify every parameter "
        "on every worker bit for bit (SHA-256) against the loaded checkpoint; fail on any difference.",
    )

    # Eval
    parser.add_argument("--eval.dataset", type=str, default=None, help="Path to the evaluation dataset")
    parser.add_argument(
        "--eval.batch_size",
        type=int,
        default=None,
        help="Concurrent eval prompt groups; defaults to --rollout.batch_size when unset.",
    )
    parser.add_argument("--eval.split", type=str, default="train")
    parser.add_argument("--eval.steps", type=int, default=-1, help="Evaluate every N steps; -1 disables eval.")
    parser.add_argument(
        "--eval.temperature",
        type=float,
        default=None,
        help="Eval temperature; falls back to --rollout.temperature when unset.",
    )
    parser.add_argument(
        "--eval.top_p", type=float, default=None, help="Eval top-p; falls back to --rollout.top_p when unset."
    )
    parser.add_argument(
        "--eval.max_new_tokens",
        type=int,
        default=None,
        help="Eval max new tokens; falls back to --rollout.max_new_tokens when unset.",
    )
    parser.add_argument(
        "--eval.n_samples_per_prompt",
        type=int,
        default=None,
        help="Eval samples per prompt; falls back to --rollout.n_samples_per_prompt when unset.",
    )
    parser.add_argument(
        "--eval.eval_at_start",
        action="store_true",
        help="Run one baseline eval at global_step 0 (before any update) to measure the pre-RL model. "
        "Fresh runs only — gated on the consumed-prompt counter being 0, so a resume (which loads a "
        "non-zero step) does not add a redundant eval.",
    )
    parser.add_argument(
        "--eval.eval_only",
        action="store_true",
        help="Score --eval.dataset once and exit — no training. vLLM already holds the HF weights, so "
        "the policy/ref/critic FSDP actors are never built and their GPUs go to the eval (use all nodes "
        "for vLLM engines / env runners, or fewer nodes). Requires --eval.dataset.",
    )

    # Runtime / misc
    parser.add_argument(
        "--local_rank",
        type=int,
        default=-1,
        help="Leave at -1: each Ray worker selects its own GPU. Any other value is the CUDA device every FSDP "
        "worker selects.",
    )
    parser.add_argument("--use_ms", action="store_true", default=False, help="Resolve models from ModelScope hub.")

    args = parser.parse_args()
    from molt.utils.config import hierarchize

    args = hierarchize(args)
    resolve_ckpt_retention(args.ckpt)

    # ============================ Validate / derive arguments ============================
    # NOTE: ordering matters where a branch derives state a later check reads: colocate_all_models
    # fills in vllm.num_engines, on_policy_distill fills in agent_path / kl.*, a rollout pool larger
    # than the batch turns on partial_rollout_enable, the VLM branch turns off fsdp.packing_samples and
    # routing_replay turns on vllm.enable_prefix_caching, each before the checks that read it.

    # --- Required inputs ---
    if not args.actor.model_name_or_path:
        raise ValueError("--actor.model_name_or_path is required")

    if args.train.colocate_all_models:
        args.train.colocate_fsdp_models = True
        actor_gpus = args.actor.num_nodes * args.actor.num_gpus_per_node
        engine_gpus = args.vllm.tensor_parallel_size * args.vllm.pipeline_parallel_size
        if not args.vllm.num_engines:
            args.vllm.num_engines = actor_gpus // engine_gpus
        if args.vllm.num_engines * engine_gpus > actor_gpus:
            raise ValueError(
                f"--train.colocate_all_models runs the engines on the actor's {actor_gpus} GPUs, but "
                f"{args.vllm.num_engines} engines of {engine_gpus} GPUs ask for more."
            )
        if not args.train.partial_rollout_enable and not args.train.force_sync_mode:
            # On shared GPUs generation cannot overlap a training step. A batch started before the
            # step (async mode) would run first while the step waits for the lock: nothing gained,
            # and its samples are one update stale. So the next batch starts after the step.
            print("[colocate_all_models] enabling --train.force_sync_mode: rollout and training take turns.")
            args.train.force_sync_mode = True
        if not args.train.check_weight_update_equal:
            # The engines drop their weights for a training step and get them back from its weight
            # sync (unless --actor.freeze_ngram_embedding leaves the table out of it: then they keep a
            # CPU copy). The check proves, before the first step, which engine weights a sync rewrites.
            print("[colocate_all_models] enabling --train.check_weight_update_equal: the engines rely on the sync.")
            args.train.check_weight_update_equal = True
    if args.vllm.gpu_memory_utilization is None:
        args.vllm.gpu_memory_utilization = 0.85 if args.train.colocate_all_models else 0.95

    if not args.vllm.num_engines or args.vllm.num_engines <= 0:
        raise NotImplementedError("RL rollout requires vLLM: set --vllm.num_engines > 0.")

    # --- Length penalties (DAPO overlong / ProRL stop-properly) ---
    factor = args.reward.overlong_penalty_factor
    if not math.isfinite(factor) or factor < 0:
        raise ValueError("--reward.overlong_penalty_factor must be finite and nonnegative")
    buf = args.reward.overlong_buffer_len
    if buf is not None and not (math.isfinite(buf) and 0 < buf <= args.data.max_len):
        raise ValueError("--reward.overlong_buffer_len must be finite and in (0, data.max_len]")
    coef = args.reward.stop_properly_penalty_coef
    if coef is not None and (not math.isfinite(coef) or coef > 1):
        raise ValueError("--reward.stop_properly_penalty_coef must be finite and <= 1 (negative overrides reward)")
    if buf is not None and coef is not None:
        raise ValueError(
            "--reward.overlong_buffer_len and --reward.stop_properly_penalty_coef are two answers to the "
            "same question; a rollout that runs out of context trips either one, so enabling both "
            "penalizes its length twice. Pick one."
        )

    # --- Algorithm setup & defaults ---
    threshold = args.algo.advantage.is_correction_threshold
    if len(threshold) == 1:  # a single value is the upper bound; no lower bound
        args.algo.advantage.is_correction_threshold = [float("-inf"), threshold[0]]
    elif len(threshold) != 2:
        raise ValueError("--algo.advantage.is_correction_threshold takes HIGH or LOW HIGH")

    if args.algo.advantage.estimator == "on_policy_distill":
        # On-policy distillation is a single switch. The reference model IS the teacher and the
        # per-token reverse KL to it is the whole training signal, so the rest is derived here —
        # no flags needed beyond --ref.model_name_or_path (and optional --algo.kl.init_coef).
        if not args.ref.model_name_or_path:
            raise ValueError("on_policy_distill requires --ref.model_name_or_path (the teacher checkpoint).")
        args.algo.kl.estimator = "k1"  # ctx.kls = log pi_student - log pi_teacher (the reverse-KL reward)
        args.algo.kl.use_loss = False  # KL flows through the advantage, not a separate loss term
        args.algo.kl.ref = "model"  # the teacher is the reference
        if args.algo.kl.init_coef is None:
            args.algo.kl.init_coef = 1.0  # pull onto the teacher at unit scale
        if not args.train.agent_path:
            # Distillation needs no task agent — default to the built-in generator (which just
            # samples one on-policy completion per prompt, VLM-aware). Override for multi-turn.
            from molt.agents import distill_agent

            args.train.agent_path = distill_agent.__file__

    # No KL term by default (on_policy_distill set its own coefficient above).
    if args.algo.kl.init_coef is None:
        args.algo.kl.init_coef = 0.0

    # --- Agent / rollout ---
    if not args.train.agent_path:
        raise ValueError("--train.agent_path is required")

    if not args.rollout.vllm_generate_batch_size:
        args.rollout.vllm_generate_batch_size = args.rollout.batch_size
    if args.rollout.vllm_generate_batch_size > args.rollout.batch_size and not args.train.partial_rollout_enable:
        # More rollouts in flight than one batch means the unfinished tail carries over the weight refit:
        # that is partial rollout, so turn it on instead of silently capping the pool at the batch.
        print(
            "[Rollout] --rollout.vllm_generate_batch_size exceeds --rollout.batch_size; enabling "
            "--train.partial_rollout_enable so the in-flight surplus survives the weight refit."
        )
        args.train.partial_rollout_enable = True

    # --- Algorithm checks ---
    if args.actor.loss_mode == "fipo":
        from molt.models import FIPOConfig

        FIPOConfig.from_namespace(args.actor.fipo)
        if args.train.force_on_policy:
            print("[Warning] --train.force_on_policy sets old_log_probs == action_log_probs, so Future-KL is zero.")

    # Group-relative estimators need >1 sample per prompt to form a baseline during training;
    # eval-only never trains, so skip that gate (eval uses --eval.n_samples_per_prompt).
    if not args.eval.eval_only and args.algo.advantage.estimator in ["rloo", "reinforce_baseline", "grpo", "dr_grpo"]:
        assert args.rollout.n_samples_per_prompt > 1, (
            f"{args.algo.advantage.estimator} requires n_samples_per_prompt > 1"
        )

    if args.algo.advantage.lam == "length_adaptive" and not args.algo.advantage.length_adaptive_alpha > 0:
        # A negative alpha puts lambda above 1, where the advantages grow with the length.
        raise ValueError("--algo.advantage.length_adaptive_alpha must be > 0")

    if args.algo.kl.ref == "rollout" and args.algo.kl.use_loss and args.algo.kl.estimator == "k1":
        # The tokens came from the reference, so minimising log pi - log mu over them RAISES
        # KL(rollout || policy); k2 / k3 descend it.
        raise ValueError(
            "--algo.kl.estimator k1 as a loss has the wrong sign under --algo.kl.ref rollout; use k3 (or k2)."
        )
    if args.algo.kl.use_loss and args.algo.kl.estimator not in ("k2", "k3"):
        print("Recommend setting --algo.kl.estimator to 'k2' or 'k3' when using KL as a loss")
    elif not args.algo.kl.use_loss and args.algo.kl.estimator != "k1":
        print("Recommend setting --algo.kl.estimator to 'k1' when not using KL as a loss.")

    if args.algo.dynamic_filtering_enable:
        assert args.algo.dynamic_filtering_range[0] < args.algo.dynamic_filtering_range[1], (
            "dynamic_filtering_range[0] must be less than dynamic_filtering_range[1]"
        )
        assert args.rollout.n_samples_per_prompt > 1, (
            "n_samples_per_prompt must be greater than 1 when using dynamic filtering"
        )

    # Which IS correction score centering composes with is checked where the loss is built (PolicyLoss).
    if args.algo.advantage.score_centering_top_k:
        if args.train.max_epochs != 1:
            # The centered term is the REINFORCE score; a second epoch over the same batch moves the
            # policy ratio off 1 and the clipped surrogate no longer is that score.
            raise ValueError(
                "--algo.advantage.score_centering_top_k needs one update per batch (--train.max_epochs 1)"
            )
        if args.rollout.top_p != 1.0 or args.rollout.temperature <= 0:
            # The head plus the reconstructed tail must be the distribution the engine actually sampled
            # from; a top-p nucleus truncates the tail and greedy decoding has no distribution at all.
            raise ValueError("score centering needs --rollout.top_p 1.0 and --rollout.temperature > 0")
        if args.fsdp.tp_size > 1:
            raise ValueError("score centering requires --fsdp.tp_size 1 (the head is not vocab-parallel yet)")

    # Score centering is itself the off-policy correction (the centered score is unbiased under the
    # rollout policy), so it may train async / partial rollouts without an importance ratio.
    if args.algo.advantage.is_correction_level == "off" and not args.algo.advantage.score_centering_top_k:
        # The HTTP router path can't observe a mid-request weight swap, so off_policy_len is always 0
        # (no slime-style masking of stale-weight tokens). Async rollout (crosses broadcasts between
        # requests) and partial rollout (preempts mid-request at every weight sync) both then feed
        # off-policy tokens into the loss uncorrected AND unmasked -> fail fast instead of silently
        # biasing the update. Per-token IS (is_correction_level != off) is the correction that replaces it.
        if args.train.async_queue_size > 1 or args.train.partial_rollout_enable:
            raise ValueError(
                "Off-policy rollout (--train.async_queue_size > 1 or --train.partial_rollout_enable) "
                "produces tokens across weight broadcasts that the router path does NOT mask "
                "(off_policy_len is always 0 over HTTP). Set --algo.advantage.is_correction_level "
                "(token|seq|geo) to correct them, or run strictly on-policy (--train.async_queue_size 1 "
                "AND --train.force_sync_mode, no --train.partial_rollout_enable). Note: async_queue_size 1 "
                "alone frees the rollout slot before the refit, so the next batch is still 1-step stale."
            )
        print(
            "[Warning] Rollout samples may be off-policy. Set "
            "--algo.advantage.is_correction_level (token|seq|geo) to correct rollout logprobs during training."
        )
    elif args.train.partial_rollout_enable:
        # IS is on, so the off-policy tokens are corrected; note only that slime-style MASKING is not.
        print(
            "[Warning] --train.partial_rollout_enable: slime-style off-policy token MASKING "
            "(off_policy_len) is INACTIVE on the HTTP router path — the transport can't observe a "
            "mid-request weight swap. Per-token IS is correcting those tokens instead."
        )

    kl_to_rollout = args.algo.kl.init_coef > 0 and args.algo.kl.ref == "rollout"
    if (args.algo.advantage.is_correction_level != "off" or kl_to_rollout) and args.rollout.top_p < 1.0:
        # vLLM computes `processed_logprobs` AFTER the top-p mask, so they are renormalized over the
        # kept nucleus while training recomputes over the full vocabulary. Every rollout log-prob is
        # then offset by -log(kept mass), biasing vllm_kl, the IS ratio and a rollout-referenced KL.
        raise ValueError(
            f"--rollout.top_p {args.rollout.top_p} biases the rollout log-probs the IS correction / "
            "--algo.kl.ref rollout consume; use --rollout.top_p 1.0, or turn those off."
        )

    # --- Data ---
    if args.data.max_images_per_prompt > 0 and args.fsdp.packing_samples:
        print("[Warning] VLM training does not support --fsdp.packing_samples; disabling packing for this run.")
        args.fsdp.packing_samples = False

    # --- Parallelism / FSDP ---
    if args.fsdp.pp_size > 1:
        raise NotImplementedError("Molt trainers are not pipeline-parallel aware yet; set --fsdp.pp_size 1")

    if args.train.routing_replay and args.train.partial_rollout_enable:
        # vLLM frees a request's captured routing on preemption, and partial
        # rollout preempts in-flight requests at every weight sync -> the routing
        # for those tokens would be lost. Keep partial rollout off under R3.
        raise ValueError("--train.routing_replay is incompatible with --train.partial_rollout_enable.")

    if args.train.routing_replay and not args.vllm.enable_prefix_caching:
        # vLLM's routed-experts capture (the AuxOutput connector) refuses to start without prefix
        # caching; the trainer invalidates the cache after every weight broadcast either way.
        print("[routing_replay] enabling --vllm.enable_prefix_caching: vLLM's routed-experts capture requires it.")
        args.vllm.enable_prefix_caching = True

    if args.train.routing_replay and args.vllm.mtp_num_speculative_tokens > 0:
        # The engine's routed-experts capture misaligns under speculative decoding, and replaying
        # misaligned rows routes the training forward wrong: R3 then raises vllm_kl instead of
        # lowering it. Refuse the combination until the engine capture is spec-decode aware.
        raise ValueError(
            "--vllm.mtp_num_speculative_tokens is incompatible with --train.routing_replay: "
            "the rollout engine's routed-experts capture misaligns under speculative "
            "decoding. Disable MTP or run without routing replay."
        )

    if args.vllm.enable_prefix_caching and args.vllm.mtp_num_speculative_tokens > 0:
        # Each feature alone leaves the rollout log-probs clean; together they inflate vllm_kl
        # (spec-decode KV rollback vs cached-block reuse). Engine-side issue; refuse the combination.
        raise ValueError(
            "--vllm.mtp_num_speculative_tokens is incompatible with --vllm.enable_prefix_caching: "
            "speculative decoding corrupts rollout logprobs when prefix-cached blocks are "
            "reused. Enable at most one of the two."
        )

    if args.train.routing_replay:
        # Fail in seconds (not 2+ min into vLLM/model init) if the runtime's AutoModel
        # predates Rollout Routing Replay (PR #2797). The vLLM side only needs
        # enable_return_routed_experts; the training side needs this module + the Gate hooks.
        try:
            import nemo_automodel.components.moe.router_replay  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "--train.routing_replay needs AutoModel Rollout Routing Replay "
                "(nemo_automodel.components.moe.router_replay, PR #2797). The installed nemo_automodel "
                "predates it — rebuild the container with nemo-automodel >= 98e772cf0 (the requirements.txt "
                "pin already includes it)."
            ) from exc

    if args.fsdp.packing_samples:
        # tilelang joins te/fa2: DSA (glm_moe_dsa) is THD-native and *requires* packing.
        if args.fsdp.attn_implementation not in {"te", "flash_attention_2", "tilelang"}:
            raise ValueError(
                "--fsdp.packing_samples requires --fsdp.attn_implementation te, flash_attention_2, or tilelang."
            )

    # --- Training / rollout sizing ---
    if args.train.dynamic_batch_enable:
        if not args.fsdp.packing_samples:
            raise ValueError(
                "--train.dynamic_batch_enable requires packed training batches; "
                "pass --fsdp.packing_samples or disable dynamic batch."
            )
        if args.rollout.max_tokens_per_gpu is None:
            print("[Warning] Set --rollout.max_tokens_per_gpu to --train.max_tokens_per_gpu.")
            args.rollout.max_tokens_per_gpu = args.train.max_tokens_per_gpu

    if args.train.force_on_policy and args.train.max_epochs != 1:
        raise ValueError(
            "--train.force_on_policy requires --train.max_epochs 1: max_epochs is the number of PPO "
            "epochs over each rollout, and on-policy training must take exactly one pass — any epoch "
            "after the first trains on data the (now updated) weights did not generate."
        )

    # A rollout batch is spread over the actor's data-parallel ranks; eval-only builds no actor.
    if not args.eval.eval_only:
        assert (
            args.rollout.n_samples_per_prompt * args.rollout.batch_size // args.rollout.micro_batch_size
            >= args.actor.num_nodes * args.actor.num_gpus_per_node // get_model_parallel_size(args)
        ), "The number of sample batches must be greater than or equal to the effective number of actor processes."

    # --- Eval ---
    if args.eval.eval_only:
        assert args.eval.dataset, "--eval.eval_only requires --eval.dataset."

    if args.eval.batch_size is not None and args.eval.batch_size <= 0:
        raise ValueError(f"--eval.batch_size must be greater than zero, got {args.eval.batch_size}.")

    # --- Runtime ---
    if args.use_ms:
        from modelscope.utils.hf_util import patch_hub

        patch_hub()

    train(args)
