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

import json
import os
import shutil
import time
from contextlib import ExitStack
from dataclasses import fields
from functools import partial
from typing import Dict, List, Optional

import ray
import torch
import torch.distributed
import torch.nn.functional as F
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm
from vllm.distributed.weight_transfer import RayVLLMWeightSyncClient, WeightTransferTrainerFactory
from vllm.distributed.weight_transfer.ipc_engine import IPCTrainerInitInfo
from vllm.distributed.weight_transfer.nccl_engine import NCCLTrainerInitInfo
from vllm.utils.network_utils import get_open_port

from molt.models import Actor, PolicyLoss, agg_loss
from molt.models.utils import compute_approx_kl, masked_mean, mismatch_metrics, split_moe_aux_loss
from molt.trainer.algorithm.experience import Experience, get_model_parallel_size
from molt.trainer.fsdp import FsdpStrategy
from molt.trainer.fsdp.packing import unshard_dtensor
from molt.trainer.fsdp.refit import ActorWeights
from molt.trainer.vllm.vllm_engine import batch_vllm_engine_call
from molt.utils import get_tokenizer
from molt.utils.distributed_util import torch_dist_barrier_and_cuda_sync
from molt.utils.logging_utils import init_logger
from molt.utils.utils import convert_to_torch_dtype
from molt.utils.vlm_utils import merge_mm_train_inputs

from ..algorithm import NaiveReplayBuffer
from .actor_group import BaseModelActor

logger = init_logger(__name__)

# How fast the DFlash loss decays over the positions of a block, by block size: the paper's values, which
# AutoModel's recipes and the published drafters train with. A later position counts less, since a
# verifier reaches it only when every earlier one was accepted.
_DFLASH_GAMMA = {16: 7.0, 10: 5.0, 8: 4.0}


class _DraftSyncClient(RayVLLMWeightSyncClient):
    """Opens a weight update on the engines' draft model (the MTP head or a DFlash 2 drafter) instead of
    the policy."""

    def start_weight_update(self) -> None:
        ray.get([handle.start_draft_weight_update.remote() for handle in self.handles])


class PolicyTrainer:
    """Owns actor-side policy optimization on each Ray/FSDP worker."""

    draft = None  # --actor.dflash_lr: the DFlash 2 drafter under training (_init_draft)

    def __init__(
        self,
        strategy,
        actor: Actor,
        actor_optim: Optimizer,
        actor_scheduler,
        micro_train_batch_size: int = 8,
        buffer_limit: int = 0,
        buffer_cpu_offload: bool = True,
        tokenizer=None,
        dataloader_pin_memory: bool = True,
        vllm_engines: List = None,
        **kwargs,
    ):
        """Policy trainer for Ray actor workers. ``vllm_engines`` are the rollout engines the
        trained weights are broadcast to; the actor itself never generates."""
        self.strategy = strategy
        self.args = strategy.args
        # MOLT_DEFER_GRAD_SYNC=1 → defer the FSDP grad reduce-scatter to the last
        # microbatch of the accumulation window (AutoModel's get_sync_ctx /
        # defer_fsdp_grad_sync default: ~1 reduce-scatter/step instead of one per
        # microbatch). Mathematically identical (reduce-scatter is linear over the
        # accumulated grad). Default ON to align with AutoModel's default; it trades
        # comm for higher peak memory, so set =0 for memory-bound runs that OOM.
        self._defer_grad_sync = os.environ.get("MOLT_DEFER_GRAD_SYNC", "1") == "1"
        self.tokenizer = tokenizer
        self.dataloader_pin_memory = dataloader_pin_memory

        self.actor = actor
        self.actor_optim = actor_optim
        self.actor_scheduler = actor_scheduler
        self.vllm_engines = vllm_engines
        self.max_epochs = self.args.train.max_epochs

        self.actor_loss_fn = PolicyLoss(
            clip_eps_low=self.args.actor.eps_clip_low_high[0],
            clip_eps_high=self.args.actor.eps_clip_low_high[1],
            dual_clip=self.args.actor.dual_clip,
            loss_mode=self.args.actor.loss_mode,
            is_correction_level=self.args.algo.advantage.is_correction_level,
            is_correction_mode=self.args.algo.advantage.is_correction_mode,
            is_correction_threshold=(
                self.args.algo.advantage.is_correction_threshold
                if self.args.algo.advantage.is_correction_level != "off"
                else None
            ),
            loss_agg_mode=self.args.actor.loss_agg_mode,
            is_correction_gating=self.args.algo.advantage.is_correction_gating,
            score_centering=self.args.algo.advantage.score_centering_top_k > 0,
        )

        # Add the MoE router load-balancing aux loss only when its coefficient is set.
        self.aux_loss = self.args.actor.aux_loss_coef > 1e-8

        self.replay_buffer = NaiveReplayBuffer(
            micro_train_batch_size,
            buffer_limit,
            buffer_cpu_offload,
            dynamic_batch=self.args.train.dynamic_batch_enable,
        )

        if self.args.actor.dflash_lr > 0:
            self._init_draft()

        # Weight sync to vLLM: NCCL to engines on GPUs of their own, CUDA IPC to colocated ones.
        if self.vllm_engines is not None:
            self._init_vllm_weight_transfer()

        # AutoModel's MFU calculator (owns the per-arch FLOP model + device-peak
        # table); None if AutoModel/arch unsupported -> we then report memory only.
        self._mfu = None
        try:
            from nemo_automodel._transformers.mfu import AutoMFU

            self._mfu = AutoMFU.from_config(self.actor.model)
        except Exception as exc:
            logger.warning(f"perf: MFU unavailable ({exc!r}); reporting memory only.")

        torch_dist_barrier_and_cuda_sync()

    def _init_draft(self):
        """--actor.dflash_lr: the engines' DFlash 2 drafter (--vllm.dflash_model), as a model to train.

        AutoModel's drafter, loaded from the checkpoint the engines serve. It is small, so every rank holds
        a whole copy. The weights stay in fp32 while the forward runs in the policy's compute dtype: at a
        fine-tuning learning rate an update is smaller than the spacing of bf16 weights. The AdamW has the
        betas and the weight decay of AutoModel's DFlash 2 recipe, at a constant learning rate; the strategy
        clips its gradient at 1.0, its norm for an optimizer without one of its own and the recipe's too.
        """
        from nemo_automodel.components.speculative.dflash.draft_qwen3_dflash2 import Qwen3DFlash2DraftModel
        from safetensors.torch import load_file
        from vllm.transformers_utils.configs.speculators.base import SpeculatorsConfig

        path = self.args.vllm.dflash_model
        with open(os.path.join(path, "config.json")) as f:
            config = json.load(f)
        if "speculators_model_type" in config:
            # The layout of the drafters published for vLLM. vLLM's own reader turns it into the draft's
            # config, so the trainer reads the same target layers as the engines; the block size is the
            # one entry that reader leaves behind.
            block_size = config["block_size"]
            config = {**SpeculatorsConfig.extract_transformers_pre_trained_config(config), "block_size": block_size}
        # AutoModel reads num_target_layers even from a config that names the target layers.
        config = Qwen3DFlash2DraftModel.config_class.from_dict(
            {**config, "num_target_layers": len(self.actor.model.model.layers)}
        )
        config._attn_implementation = "sdpa"
        draft = Qwen3DFlash2DraftModel(config)
        draft.load_state_dict(load_file(os.path.join(path, "model.safetensors")))
        self.draft = draft.cuda()
        self.draft_optim = torch.optim.AdamW(
            self.draft.parameters(), lr=self.args.actor.dflash_lr, betas=(0.9, 0.95), weight_decay=0.0
        )

    def _draft_step(self, experience: Experience, context: torch.Tensor, num_microbatches: int, step_now: bool):
        """--actor.dflash_lr: one micro-batch of the drafter's training, and its update at the window's end.

        AutoModel's DFlash 2 loss on the rollouts themselves, every rollout alike: from generated tokens
        drawn at random the drafter drafts the block that follows each, reading the policy's hidden
        states before it (``context``), and is scored on the tokens the policy generated there. Nothing
        reaches the policy: the hidden states, the embeddings and the output head are read without
        gradient.
        """
        from nemo_automodel.components.speculative.dflash.core import NoValidAnchorsError
        from nemo_automodel.components.speculative.dflash.dflash2_core import DFlash2TrainerModule

        draft, sequences = self.draft, experience.sequences
        seqlen, dtype = sequences.shape[1], context.dtype
        # The drafter owns neither table: it embeds through the policy's and is scored under the policy's
        # output head. Both are gathered from their shards here, by every rank on every micro-batch.
        embed = unshard_dtensor(self.actor.model.get_input_embeddings().weight).detach().to(sequences.device, dtype)
        head = self.actor.output_head_weight().to(sequences.device, dtype)
        loss_fn = DFlash2TrainerModule(
            draft,
            partial(F.linear, weight=head),
            partial(F.embedding, weight=embed),
            draft.mask_token_id,
            draft.block_size,
            attention_backend="sdpa",
            # The logits of the blocks drive the memory. 64 blocks a sequence is what AutoModel's recipe
            # takes for a vocabulary of this size, and no more than tile the sequence once: the drafter
            # then scores at most as many positions as the policy does on the same micro-batch.
            num_anchors=max(1, min(64, seqlen // draft.block_size)),
            loss_decay_gamma=_DFLASH_GAMMA[draft.block_size],
        ).to(sequences.device)
        generated = F.pad(experience.action_mask, (seqlen - experience.action_mask.shape[1], 0))
        try:
            with torch.autocast("cuda", dtype=dtype):
                step = loss_fn(sequences, context, generated.to(dtype))
            (step.loss / num_microbatches).backward()
            experience.info["dflash_loss"] = step.loss.detach()
            experience.info["dflash_accept_len"] = step.accept_len
        except NoValidAnchorsError:
            pass  # every response of this micro-batch is shorter than a block
        if step_now:
            params = list(draft.parameters())
            for param in params:
                # A rank whose window held no block still takes part in the gradient sync.
                if param.grad is None:
                    param.grad = torch.zeros_like(param)
            self.strategy.sync_replicated_grads(params)
            self.strategy.optimizer_step(self.draft_optim, draft, None, name="draft", accumulate=False)

    def export_draft(self, model_dir: str):
        """--actor.dflash_lr: write the trained drafter into an exported policy's directory, as a directory
        to serve: the config of the drafter's own checkpoint, the weights of this run in the export's dtype."""
        if self.draft is None or not self.strategy.is_rank_0():
            return
        from safetensors.torch import save_file

        path = os.path.join(model_dir, "dflash")
        os.makedirs(path, exist_ok=True)
        shutil.copy(os.path.join(self.args.vllm.dflash_model, "config.json"), path)
        dtype = convert_to_torch_dtype(self.args.fsdp.param_dtype)
        weights = {name: weight.to(dtype) for name, weight in self.draft.state_dict().items()}
        save_file(weights, os.path.join(path, "model.safetensors"))

    def _init_vllm_weight_transfer(self):
        """Join vLLM's weight transfer (vLLM docs: training/weight_updates); every trainer rank calls this.

        NCCL: rank 0 forms an NCCL group with every vLLM worker and is the only sender; the other ranks
        only take part in the gathers. One transfer rank per vLLM worker GPU, e.g. 3 engines with TP=4:
            [    0,      1, 2, 3, 4,  5, 6, 7, 8,  9, 10, 11, 12]
            |train rank|  engine-0  |  engine-1  |   engine-2   |
        IPC (--train.colocate_all_models): every rank gathers the full weights on its own GPU and shares them
        with the vLLM worker there through CUDA IPC handles, which rank 0 collects and sends.
        Either way every worker receives the full weights and loads the shards / experts / PP-stage
        layers it owns.
        """
        rank = torch.distributed.get_rank()
        # 512 MiB chunks, not vLLM's 1 GiB: the engines run at a high gpu_memory_utilization and hold
        # a receive buffer per chunk.
        chunk_bytes = 512 * 1024**2
        if self.args.train.colocate_all_models:
            init_info = IPCTrainerInitInfo(rank=rank, packed=True, packed_buffer_size_bytes=chunk_bytes)
        else:
            vllm_args = self.args.vllm
            workers_per_engine = (
                vllm_args.tensor_parallel_size * vllm_args.pipeline_parallel_size * vllm_args.data_parallel_size
            )
            init_info = NCCLTrainerInitInfo(
                master_address=ray.util.get_node_ip_address(),
                master_port=get_open_port(),
                world_size=1 + len(self.vllm_engines) * workers_per_engine,
                rank=rank,
                packed_buffer_size_bytes=chunk_bytes,
            )
        self._actor_weights = ActorWeights(
            self.actor.model, self.strategy.ep_size, self.args.actor.freeze_ngram_embedding
        )
        self._weight_transfer = WeightTransferTrainerFactory.trainer_init(
            init_info=init_info, client=RayVLLMWeightSyncClient(self.vllm_engines), source=self._actor_weights
        )
        # A trained draft travels apart from the policy (broadcast_to_vllm), to engines that hold it as
        # their draft model: the DFlash 2 drafter of --actor.dflash_lr, or the MTP head of
        # --actor.mtp_loss_coef when the rollouts use it.
        self._draft_weights = None
        if self.draft is not None:
            self._draft_weights = ActorWeights(self.draft)
        elif getattr(self.args.actor, "mtp_loss_coef", 0) > 0 and self.args.vllm.mtp_num_speculative_tokens > 0:
            self._draft_weights = ActorWeights(self.actor.model, self.strategy.ep_size, mtp=True)

    def verify_weight_sync(self):
        """--train.check_weight_update_equal: prove the sync before the first update.

        The actor still holds the checkpoint the engines loaded. Two syncs: one of the weights shifted
        by 1, which shows the engine tensors a sync writes, then one of the weights themselves, after
        which vLLM's SHA-256 of every parameter on every worker must be what it was (vLLM docs:
        training/weight_updates/weight_checker). A sync has to write every engine tensor, except the
        n-gram table that --actor.freeze_ngram_embedding leaves out of it.
        Every trainer rank calls this, as the sync is a collective; the engine calls run on rank 0.
        Colocated, this runs in the FSDP models' first turn on the GPUs, the model load, for which the
        engines went to sleep with a CPU copy of the checkpoint (train() in cli/train_rl_ray.py). They
        take these syncs like every later one, with only their weights back on the GPU, and wake up
        fully when that turn ends.
        """
        engines = self.vllm_engines
        colocated = self.args.train.colocate_all_models
        if colocated:
            batch_vllm_engine_call(engines, "wake_up", ["weights"])
        else:
            batch_vllm_engine_call(engines, "pause_generation")
        loaded = batch_vllm_engine_call(engines, "weight_checksums")
        self._actor_weights.shift = 1.0  # the weight source has this attribute for the check alone
        self.broadcast_to_vllm()
        self._actor_weights.shift = 0.0
        shifted = batch_vllm_engine_call(engines, "weight_checksums")
        self.broadcast_to_vllm()
        synced = batch_vllm_engine_call(engines, "weight_checksums")
        if not colocated:
            batch_vllm_engine_call(engines, "resume_generation")
        if synced is None:  # not rank 0
            return

        # One digest per engine tensor, keyed "<worker>:<name>": dp0:pp0:pcp0:tp1:model.embed_tokens.weight
        tensors = [(i, key) for i, digests in enumerate(loaded) for key in digests]
        if not tensors:
            raise RuntimeError("[check_weight_update] vLLM returned no weight checksums, so nothing was verified")
        wrong = [f"engine {i} {key}" for i, key in tensors if synced[i].get(key) != loaded[i][key]]
        if wrong:
            # The engines now hold these weights altered: do not train on them.
            raise RuntimeError(
                f"[check_weight_update] {len(wrong)} of {len(tensors)} vLLM weight tensors differ from the "
                f"checkpoint after a weight sync: {wrong[:10]}"
            )
        # The shifted sync changed every tensor a sync writes. A tensor it left as loaded would stay on
        # the checkpoint for good, which only the n-gram tables left out of the sync are meant to.
        # vLLM names its tensors its own way, so the tables are counted, not matched: one name each.
        unwritten = sorted({key.rsplit(":", 1)[-1] for i, key in tensors if shifted[i].get(key) == loaded[i][key]})
        tables = len(self._actor_weights.unsent_tables)
        if len(unwritten) != tables:
            raise RuntimeError(
                f"[check_weight_update] a weight sync must write every vLLM weight tensor but the {tables} n-gram "
                f"tables it leaves out, and it leaves {len(unwritten)} unwritten: {unwritten[:10]}"
            )
        logger.info(
            f"[check_weight_update] a weight sync reproduced all {len(tensors)} vLLM weight tensors bit for bit "
            f"({len(engines)} engines) and writes all of them but the n-gram tables left out of it: {unwritten}"
        )

    def _record_status(self, status, status_list, pbar):
        metrics = status["metrics"]
        weights = status["weights"]
        n_tokens = status["num_action_tokens"]
        n_samples = status["num_samples"]

        # Weighted mean of each metric across ranks: this rank sends (value * its local token/sample
        # count, that count) per key, and a key is summed over the ranks that report it. Gathered, not
        # all-reduced key by key: an info key only some samples carry can be missing on a rank, and
        # reduces paired by position would mix metrics. weight None = "report as-is" (e.g. lr).
        local = {"_num_action_tokens": (n_tokens, 1), "_num_samples": (n_samples, 1)}  # per-rank means
        last_metrics = {}
        for k, value in metrics.items():
            weight = weights[k]
            if weight is None:
                last_metrics[k] = value
                continue
            scale = n_tokens if weight == "token" else n_samples
            mean = value.float().mean().item() if isinstance(value, torch.Tensor) else value
            local[k] = (mean * scale, scale)

        parts = self.strategy.all_gather_object(local)
        merged_status = {}
        for k in dict.fromkeys(k for part in parts for k in part):  # rank order: the log keeps its key order
            pairs = [part[k] for part in parts if k in part]
            merged_status[k] = sum(total for total, _ in pairs) / sum(count for _, count in pairs)

        merged_status.update(last_metrics)
        merged_status["_weights"] = weights

        short_status = {
            "act_loss": merged_status["policy_loss"],
            "reward": merged_status.get("reward", 0),
            "return": merged_status.get("return", 0),
            "gen_len": merged_status.get("response_length", 0),
            "tot_len": merged_status.get("total_length", 0),
            "kl": merged_status.get("kl", 0),
            "act_lr": merged_status.get("actor_lr", 0),
            "grad_norm": merged_status.get("actor_grad_norm", 0),
        }
        if "entropy_loss" in merged_status:
            short_status["ent_loss"] = merged_status["entropy_loss"]

        status_list.append(merged_status)
        pbar.set_postfix(short_status)

    def policy_train(self, kl_ctl: float):
        # replay buffer may be empty at first, we should rebuild at each training
        if self.args.train.dynamic_batch_enable:
            self.replay_buffer.setup_dynamic_batch(self.strategy)

        should_shuffle = get_model_parallel_size(self.args) <= 1 and not self.args.train.dynamic_batch_enable
        dataloader = DataLoader(
            self.replay_buffer,
            batch_size=self.replay_buffer.sample_batch_size,
            shuffle=should_shuffle,
            # Force-on-policy trains the whole buffer in one step, its short last microbatch included:
            # the window takes its denominators from the microbatches it holds, and
            # balance_experiences gives every rank the same sample count.
            drop_last=not self.args.train.force_on_policy,
            pin_memory=self.dataloader_pin_memory,
            collate_fn=self.replay_buffer.collate_fn,
        )
        device = torch.cuda.current_device()

        # Perf accounting: peak memory + FLOPs/MFU for this optimization phase.
        torch.cuda.reset_peak_memory_stats(device)
        perf_t0 = time.time()
        local_seq_count = 0.0
        local_token_sum = 0.0

        status_list = []
        status_mean = {}
        for epoch in range(self.max_epochs):
            pbar = tqdm(
                dataloader,
                desc=f"Train epoch [{epoch + 1}/{self.max_epochs}]",
                disable=not self.strategy.is_rank_0(),
            )
            dynamic = self.args.train.dynamic_batch_enable
            force_on_policy = self.args.train.force_on_policy
            accum_steps = self.strategy.accumulated_gradient
            max_steps = len(dataloader)
            if force_on_policy and not dynamic:
                # On-policy: the whole rollout is ONE accumulation window —
                # accumulate every microbatch and step once at the end, so the
                # update is computed from exactly the data the current weights
                # generated. max_epochs is asserted == 1, so this is one step.
                accum_steps = max(max_steps, 1)
            elif not dynamic:
                # Only run complete accumulation windows; partial windows leave
                # gradients live because optimizer_step() has not stepped yet.
                remainder = max_steps % accum_steps
                if remainder:
                    max_steps -= remainder
                    self.strategy.print(
                        f"[PolicyRL] dropping {remainder} trailing actor microbatches "
                        f"(< grad_accum={accum_steps}) to avoid partial gradients."
                    )
            # slime global token-mean: every microbatch of one optimizer-step
            # batch ("window") shares a single token denominator summed over all
            # its microbatches and all DP ranks. Buffer the window, count its
            # action tokens on the full pre-CP mask, then run its microbatches.
            window = []
            for step, experience in enumerate(pbar):
                if step >= max_steps:
                    break
                window.append(experience)
                if dynamic:
                    window_end = bool(self.replay_buffer.dynamic_optimizer_step[step])
                else:
                    window_end = len(window) == accum_steps
                if not window_end:
                    continue
                local_tokens = sum(exp.action_mask.sum() for exp in window)
                batch_num_tokens = self.strategy.global_token_count(local_tokens)
                # The seq-mean aggregation modes divide by the window's global
                # SEQUENCE count instead; reduce it the same way as the token count.
                batch_num_seqs = None
                if self.actor_loss_fn.loss_agg_mode != "token-mean":
                    local_seqs = torch.tensor(sum(exp.action_mask.shape[0] for exp in window))
                    batch_num_seqs = self.strategy.global_token_count(local_seqs)
                # prompt-mean-token-mean divides every sequence by its PROMPT's action tokens in
                # the whole window (all microbatches, all DP ranks; prompts = group ids) and the
                # window by its prompt count, which here takes the place of the sequence count.
                prompt_token_counts = [None] * len(window)
                if self.actor_loss_fn.loss_agg_mode == "prompt-mean-token-mean":
                    local_counts: Dict[str, float] = {}
                    for exp in window:
                        for key, n in zip(exp.group_ids, exp.action_mask.sum(dim=-1).tolist(), strict=True):
                            local_counts[key] = local_counts.get(key, 0.0) + n
                    counts = self.strategy.global_prompt_token_counts(local_counts)
                    batch_num_seqs = torch.tensor(float(sum(n > 0 for n in counts.values())))
                    prompt_token_counts = [
                        torch.tensor([counts[key] for key in exp.group_ids], device=device) for exp in window
                    ]
                for idx, exp in enumerate(window):
                    exp.to_device(device)
                    # Full per-sequence lengths drive the FLOP estimate (forward
                    # processes the whole sequence, not just action tokens).
                    seqlens = exp.attention_mask.sum(dim=-1)
                    local_seq_count += float(seqlens.numel())
                    local_token_sum += float(seqlens.sum())
                    is_optimizer_step = idx == len(window) - 1
                    status = self.training_step(
                        exp,
                        kl_ctl,
                        batch_num_tokens,
                        len(window),
                        is_optimizer_step,
                        batch_num_seqs,
                        prompt_token_counts[idx],
                    )
                    self._record_status(status, status_list, pbar)
                    if force_on_policy and self.replay_buffer.cpu_offload:
                        # The window spans the whole rollout; offload each
                        # microbatch back to CPU after use so peak GPU holds one
                        # microbatch, not the entire buffer (matters for VLM).
                        exp.to_device(torch.device("cpu"))
                window = []
            assert not window, "actor train window not flushed at epoch end"

        if status_list:
            for k in set().union(*(s.keys() for s in status_list)):
                if k in ("_num_samples", "_num_action_tokens", "_weights"):
                    continue
                # Average over the microbatches that report k: grad_norm exists on optimizer-step
                # microbatches only, and an env info key set on some samples only (e.g. a failure
                # code) is absent from microbatches without such samples -- zero-filling would bias
                # both toward 0.
                present = [s for s in status_list if k in s]
                if k == "actor_grad_norm":
                    status_mean[k] = sum(s[k] for s in present) / len(present)
                elif k == "actor_lr":
                    status_mean[k] = present[-1][k]
                else:
                    n = "_num_action_tokens" if present[0]["_weights"].get(k) == "token" else "_num_samples"
                    status_mean[k] = sum(s[k] * s[n] for s in present) / sum(s[n] for s in present)

        status_mean.update(
            self.strategy.compute_perf_metrics(self._mfu, local_seq_count, local_token_sum, time.time() - perf_t0)
        )
        return status_mean

    def training_step(
        self,
        experience: Experience,
        kl_ctl: float,
        batch_num_tokens: torch.Tensor,
        num_microbatches: int,
        is_optimizer_step: bool,
        batch_num_seqs: Optional[torch.Tensor] = None,
        prompt_token_counts: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        self.actor.train()

        sequences = experience.sequences
        action_mask = experience.action_mask
        attention_mask = experience.attention_mask
        old_action_log_probs = experience.action_log_probs
        advantages = experience.advantages
        base_action_log_probs = experience.base_action_log_probs
        rollout_log_probs = experience.rollout_log_probs

        # Stage 1: prepare tensors and optional multimodal inputs.
        multimodal_inputs = {}
        if experience.mm_train_inputs and getattr(self.actor, "is_vlm", False):
            multimodal_inputs = merge_mm_train_inputs(experience.mm_train_inputs, sequences.device)

        # AutoModel CP train context must cover both forward and backward.
        cp_context_stack = ExitStack()

        # Stage 2: forward actor. CP is only an implementation detail here:
        # log-probs are restored to the dense token axis before losses run.
        # The loss uses slime's global token-mean: batch_num_tokens is the action
        # token count of the whole optimizer-step batch (all microbatches, all DP
        # ranks), so FSDP's dp_cp reduce-scatter cannot bias gradients toward DP
        # shards with fewer action tokens. The dp_size scale stays DP-only (CP ranks share the
        # sample); the CP gather's sum-backward already offsets FSDP's extra dp_cp averaging.
        loss_data_parallel_size = self.strategy.dp_size
        # Score centering: the sampler head is stored seq-last (B, k, T-1) like routed_experts; the
        # actor and the loss take it step-major (B, T-1, k) next to the log-probs.
        rollout_top_ids = rollout_top_log_probs = None
        if experience.rollout_top_ids is not None:
            rollout_top_ids = experience.rollout_top_ids.permute(0, 2, 1)
            rollout_top_log_probs = experience.rollout_top_log_probs.permute(0, 2, 1)
        model_output = self.actor(
            sequences,
            action_mask,
            attention_mask=attention_mask,
            cp_context_stack=cp_context_stack,
            # entropy_coef=0.0 disables the entropy term in loss. Skip the
            # entropy forward path entirely in that case.
            return_entropy=bool(self.args.actor.entropy_coef),
            # R3: replay the rollout's expert selection (None when routing replay off).
            routed_experts=experience.routed_experts,
            # Score centering: also score the sampler's top-k ids in the same pass (None otherwise).
            top_ids=rollout_top_ids,
            # --actor.dflash_lr: also hand out the hidden states the drafter reads.
            draft_layers=self.draft.target_layer_ids if self.draft is not None else (),
            **multimodal_inputs,
        )
        action_log_probs = model_output["action_log_probs"]
        if old_action_log_probs is None:
            # force_on_policy: experience_maker skipped the redundant old-logprob forward.
            # The batch is trained for one on-policy step, so old == this forward -> PPO
            # ratio 1 -> REINFORCE gradient; the IS correction still runs vs rollout_log_probs.
            # Taking old FROM this forward also guarantees old and action share the exact
            # R3-replayed routing (they are the same forward) — the importance ratio needs
            # both log-probs computed under the rollout's expert selection.
            old_action_log_probs = action_log_probs.detach()

        # Debug observability: MOLT_DUMP_ROLLOUT_LOGPROBS=<path> dumps per-position
        # token_id / rollout(vLLM) logprob / actor recomputed logprob for the first
        # sequence of the first microbatch (rank 0, once) — the token-level evidence
        # needed to diagnose rollout-vs-actor logprob misalignment (e.g. a one-token
        # shift shows up as actor_logp[i] ~ vllm_logp[i+1]).
        dump_path = os.environ.get("MOLT_DUMP_ROLLOUT_LOGPROBS")
        if dump_path and rollout_log_probs is not None and not getattr(self, "_rollout_logprob_dumped", False):
            self._rollout_logprob_dumped = True
            if torch.distributed.get_rank() == 0:
                with open(dump_path, "w") as f:
                    f.write("pos\ttoken_id\tvllm_logp\tactor_logp\tmask\n")
                    rows = zip(
                        sequences[0, 1:].tolist(),
                        rollout_log_probs[0].float().tolist(),
                        action_log_probs[0].detach().float().tolist(),
                        action_mask[0].long().tolist(),
                    )
                    for j, (t, v, a, m) in enumerate(rows):
                        f.write(f"{j}\t{t}\t{v:.6f}\t{a:.6f}\t{m}\n")
                logger.info(f"MOLT_DUMP_ROLLOUT_LOGPROBS: wrote token-level logprob dump to {dump_path}")

        # Stage 3: compute policy loss and metric-only policy diagnostics.
        # reported_actor_loss is a plain per-token mean for logging, decoupled
        # from the global token-mean used for the gradient (actor_loss).
        actor_loss, reported_actor_loss, clip_ratio, policy_kl, vllm_kl, is_filter_ratio = self.actor_loss_fn(
            action_log_probs,
            old_action_log_probs,
            advantages,
            action_mask=action_mask,
            rollout_log_probs=rollout_log_probs,
            dp_size=loss_data_parallel_size,
            batch_num_tokens=batch_num_tokens,
            global_batch_size=batch_num_seqs,
            prompt_token_counts=prompt_token_counts,
            top_log_probs=model_output.get("action_top_log_probs"),
            rollout_top_log_probs=rollout_top_log_probs,
        )
        experience.info["policy_clip_ratio"] = clip_ratio.detach()
        experience.info["policy_kl"] = policy_kl.detach()
        if vllm_kl is not None:
            experience.info["vllm_kl"] = vllm_kl.detach()
        if is_filter_ratio is not None:
            experience.info["is_filter_ratio"] = is_filter_ratio.detach()
        if rollout_log_probs is not None:
            experience.info.update(mismatch_metrics(rollout_log_probs, action_log_probs, action_mask))
        if rollout_top_log_probs is not None:
            # Score centering runs without the IS path, so report the train/rollout drift it would have
            # (k1 log-ratio mean) and how much of each distribution the top-k head covers: 1 - sampler
            # mass is the tail the correction has to model (the paper's k ablation).
            if vllm_kl is None:
                diff = rollout_log_probs.float() - action_log_probs.detach().float()
                experience.info["vllm_kl"] = masked_mean(
                    torch.nan_to_num(diff, nan=0.0, posinf=30.0, neginf=-30.0), action_mask
                )
            policy_head = model_output["action_top_log_probs"].detach()
            experience.info["sc_sampler_head_mass"] = masked_mean(
                rollout_top_log_probs.float().exp().sum(-1), action_mask
            )
            experience.info["sc_policy_head_mass"] = masked_mean(policy_head.float().exp().sum(-1), action_mask)

        # Stage 4: add optional KL-as-loss, MoE aux loss, and entropy regularization.
        if self.args.algo.kl.use_loss:
            if self.args.algo.kl.init_coef > 0:
                approx_kl = compute_approx_kl(
                    action_log_probs,
                    base_action_log_probs,
                    kl_estimator=self.args.algo.kl.estimator,
                    kl_ref=self.args.algo.kl.ref,
                )
                logprob_diff = torch.nan_to_num(
                    action_log_probs.float() - base_action_log_probs.float(),
                    nan=0.0,
                    posinf=30.0,
                    neginf=-30.0,
                )
            else:
                approx_kl = torch.zeros_like(action_log_probs)
                logprob_diff = torch.zeros_like(action_log_probs)
            kl_loss = agg_loss(
                approx_kl,
                action_mask,
                "token-mean",
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
            )
            mean_logprob_diff = masked_mean(logprob_diff, action_mask)
            # Report a plain per-token mean (kl_loss itself is global-token-mean
            # normalized for the gradient, i.e. a fraction-of-window, not a mean).
            experience.info["kl"] = masked_mean(approx_kl, action_mask).detach()
            experience.info["logprobs_diff"] = mean_logprob_diff.detach()
        else:
            kl_loss = 0

        total_loss = actor_loss + kl_loss * kl_ctl
        # MoE balancing loss. It is a per-microbatch mean, so divide by the
        # window's microbatch count to average it over the optimizer-step batch
        # (the token-level terms above are already whole-batch normalized).
        if self.aux_loss:
            aux_loss, _ = split_moe_aux_loss(model_output, self.aux_loss)
            total_loss += aux_loss * self.args.actor.aux_loss_coef / num_microbatches
        # --actor.mtp_loss_coef: the MTP head learns the rollout's own tokens, every rollout alike, so
        # that the draft of speculative decoding keeps up with the policy. The loss reaches no policy
        # weight: the head's inputs are detached (molt.models.base) and its output head is read without
        # gradient (Actor.forward). Only the clip norm, which the policy shares, sees its gradient.
        if self.args.actor.mtp_loss_coef > 0:
            if "mtp_loss" not in model_output:
                raise RuntimeError("--actor.mtp_loss_coef: this model's MTP head returns no hidden states to score.")
            # A token mean over the update, like the policy loss (agg_loss's "token-mean").
            mtp_loss = model_output["mtp_loss"] / batch_num_tokens * loss_data_parallel_size
            total_loss += mtp_loss * self.args.actor.mtp_loss_coef
            experience.info["mtp_loss"] = (model_output["mtp_loss"] / model_output["mtp_tokens"].clamp(min=1)).detach()
        # entropy loss — only computed when entropy is actually wanted; matches
        # the return_entropy gating on the forward call above. With coef=0/None,
        # model_output.entropy was never materialized. entropy_loss is the plain
        # per-token mean reported in metrics; the gradient term uses the same
        # global token-mean as the policy loss.
        if bool(self.args.actor.entropy_coef):
            entropy = model_output.entropy[:, -experience.action_mask.shape[1] :]
            entropy_loss = masked_mean(entropy, action_mask)
            entropy_term = agg_loss(
                entropy,
                action_mask,
                "token-mean",
                dp_size=loss_data_parallel_size,
                batch_num_tokens=batch_num_tokens,
            )
            total_loss -= entropy_term * self.args.actor.entropy_coef
        else:
            entropy_loss = None

        # Stage 5: backward and optimizer step. The global token denominator
        # already normalizes over the whole optimizer-step batch, so the loss
        # must NOT be re-divided by the accumulation count (scale_loss_by_
        # accumulation=False) — same contract as the SFT trainer.
        try:
            self.strategy.backward(
                total_loss,
                self.actor,
                self.actor_optim,
                name="actor",
                accumulate=not self.args.train.dynamic_batch_enable,
                scale_loss_by_accumulation=False,
                num_microbatches=num_microbatches,
                # Defer the grad reduce-scatter to the optimizer-step microbatch (default);
                # MOLT_DEFER_GRAD_SYNC=0 syncs every microbatch. See _defer_grad_sync.
                sync_gradients=(is_optimizer_step if self._defer_grad_sync else True),
            )
        finally:
            cp_context_stack.close()

        if self.draft is not None:
            # Between the policy's backward and its update: the graph is freed, and the embeddings and the
            # output head still are those of the weights that computed the drafter's context.
            self._draft_step(experience, model_output["draft_context"], num_microbatches, is_optimizer_step)

        # The window loop owns the optimizer-step boundary (is_optimizer_step) for
        # every batching mode — grad-accum, dynamic token-budget, and
        # force-on-policy alike. Accumulate until then; step on the final
        # microbatch, where .grad is the fully reduced batch gradient.
        if is_optimizer_step:
            self.strategy.optimizer_step(
                self.actor_optim, self.actor, self.actor_scheduler, name="actor", accumulate=False
            )

        # Stage 6: collect weighted metrics from this microbatch.
        metrics = {"policy_loss": reported_actor_loss.detach()}
        weights = {"policy_loss": "token"}
        if entropy_loss is not None:
            metrics["entropy_loss"] = entropy_loss.detach()
            weights["entropy_loss"] = "token"

        # Action-token-weighted mean of the policy advantages. The aggregate is
        # near zero when batch whitening is enabled; otherwise it is the raw
        # policy-signal mean.
        metrics["advantage_mean"] = masked_mean(advantages, action_mask).detach()
        weights["advantage_mean"] = "token"

        metrics["actor_lr"] = self.actor_scheduler.get_last_lr()[0]
        weights["actor_lr"] = None
        # grad_norm is meaningful only on the optimizer-step microbatch, where
        # .grad is the fully reduced batch gradient.
        if is_optimizer_step:
            # True clip-time norm of the accumulated gradient. Normalization now
            # comes from the global token denominator (whole optimizer-step
            # batch), not a /accum factor, so after accumulation .grad is already
            # the correctly normalized batch gradient. This matches the value
            # clipped against max_norm and the grad_norm convention on wandb.
            metrics["actor_grad_norm"] = self.strategy.get_grad_norm(self.actor)
            weights["actor_grad_norm"] = None

        for k, v in experience.info.items():
            if isinstance(v, torch.Tensor):
                metrics[k] = v
                weights[k] = "token" if v.dim() == 0 else "sample"
            elif isinstance(v, list):
                # Numeric on the samples that report the key (None elsewhere, see make_experience_batch):
                # the metric is the mean over those samples. Text stays out of the metrics.
                vals = [item for item in v if item is not None]
                if vals and all(isinstance(item, (int, float, bool, torch.Tensor)) for item in vals):
                    metrics[k] = torch.tensor(vals, dtype=torch.float)
                    weights[k] = "sample"

        for f in fields(Experience):
            if f.name in {"rewards", "scores"} or not Experience.is_episode_tensor_field(f.name):
                continue
            value = getattr(experience, f.name)
            if isinstance(value, torch.Tensor) and f.name not in metrics:
                metrics[f.name] = value
                weights[f.name] = "sample"

        return {
            "metrics": metrics,
            "weights": weights,
            "num_samples": float(experience.action_mask.shape[0]),
            "num_action_tokens": float(action_mask.sum().item()),
        }

    def broadcast_to_vllm(self):
        """One weight sync, on every trainer rank: rank 0 sends, the others join the gathers."""
        torch.cuda.empty_cache()
        transfer = self._weight_transfer
        transfer.send_weights()
        if self._draft_weights is not None:
            # To vLLM a trained draft (the MTP head, a DFlash 2 drafter) is a model of its own, which a
            # weight update reaches in a session of its own. The same transfer runs it, with the draft's
            # weights as the source and the engines' draft as the target. The embeddings and the output
            # head the draft reads are the policy's own tensors in the engine, already written above.
            policy = transfer.client, transfer.source
            transfer.client, transfer.source = _DraftSyncClient(self.vllm_engines), self._draft_weights
            try:
                transfer.send_weights()
            finally:
                transfer.client, transfer.source = policy
        torch.cuda.empty_cache()
        torch_dist_barrier_and_cuda_sync()


@ray.remote(num_gpus=1)
class PolicyModelActor(BaseModelActor):
    def init_model_from_pretrained(self, strategy: FsdpStrategy, pretrain, max_steps=None, vllm_engines=None):
        args = strategy.args
        self.save_hf_ckpt = args.ckpt.save_hf
        self.vllm_engines = vllm_engines
        self.max_steps = max_steps

        # Only set NCCL_CUMEM_ENABLE=0 on vLLM < 0.16; on >= 0.16 it causes
        # ncclCommInitRank to fail ("unhandled cuda error") under NCCL 2.27+.
        if getattr(args.vllm, "sync_backend", "nccl") == "nccl":
            import vllm
            from packaging import version as pkg_version

            if pkg_version.parse(vllm.__version__) < pkg_version.parse("0.16"):
                os.environ["NCCL_CUMEM_ENABLE"] = "0"

        self._setup_distributed(strategy)

        # LoRA patches the actor only: reference workers load the plain checkpoint, which
        # equals the step-0 policy (lora_B starts at zero), so KL-to-init is unchanged.
        actor = Actor(
            pretrain,
            attn_implementation=strategy.args.fsdp.attn_implementation,
            param_dtype=strategy.args.fsdp.param_dtype,
            device_mesh=strategy.device_mesh,
            moe_mesh=strategy.moe_mesh,
            distributed_config=strategy.distributed_config,
            moe_config=strategy.moe_config,
            activation_checkpointing=args.actor.gradient_checkpoint,
            packing_samples=strategy.args.fsdp.packing_samples,
            temperature=strategy.args.rollout.temperature,
            freeze_visual_encoder=getattr(strategy.args.actor, "freeze_visual_encoder", False),
            freeze_moe_router=getattr(strategy.args.actor, "freeze_moe_router", False),
            freeze_ngram_embedding=args.actor.freeze_ngram_embedding,
            moe_aux_loss_coef=args.actor.aux_loss_coef,
            routing_replay=getattr(args.train, "routing_replay", False),
            lora_dim=args.actor.lora_dim,
            lora_alpha=args.actor.lora_alpha,
            lora_target_modules=args.actor.lora_target_modules,
            train_mtp_head=getattr(args.actor, "mtp_loss_coef", 0) > 0,
            mtp_detach_heads=getattr(args.actor, "mtp_detach_heads", True),
        )
        if actor.peft_config is not None:
            # Two target sets the vLLM refit cannot merge: training them would leave the
            # rollout policy behind the trainer, so refuse at build rather than diverge.
            if getattr(actor.model.config, "tie_word_embeddings", False):
                lm_head = getattr(actor.model, "lm_head", None)
                if lm_head is not None and getattr(lm_head, "lora_A", None) is not None:
                    # The refit skips a tied lm_head (vLLM takes it from embed_tokens).
                    raise ValueError(
                        "LoRA targets a tied lm_head, whose trained delta cannot reach vLLM "
                        "(the refit skips it in favour of embed_tokens). Exclude it, e.g. "
                        "--actor.lora_target_modules '*.q_proj' '*.k_proj' '*.v_proj' '*.o_proj'."
                    )
            for name, module in actor.model.named_modules():
                if getattr(module, "lora_gate_and_up_A", None) is not None:
                    # Grouped MoE adapters are not lora_A/lora_B, so the merge never sees them.
                    raise ValueError(
                        f"LoRA targets MoE experts ({name}), which the vLLM refit cannot merge. "
                        "Restrict --actor.lora_target_modules to linear layers (e.g. '*.q_proj' ...)."
                    )
        if vllm_engines is not None:
            adapter = getattr(actor.model, "state_dict_adapter", None)
            if (
                adapter is not None
                and getattr(adapter, "convert_single_tensor_to_hf", None) is None
                and getattr(adapter, "to_hf", None) is None
            ):
                raise RuntimeError(
                    f"{type(actor.model).__name__} uses an AutoModel state_dict_adapter without "
                    "`convert_single_tensor_to_hf`; vLLM refit cannot safely map this custom "
                    "weight layout to HuggingFace/vLLM names."
                )
        strategy.print(actor)

        # configure tokenizer
        self.tokenizer = get_tokenizer(
            pretrain, actor.model, "left", use_fast=not strategy.args.data.disable_fast_tokenizer
        )

        actor_cfg = {
            "optim": args.actor.optim,
            "muon": vars(args.actor.muon),
            "adam": vars(args.actor.adam),
            "lr_scheduler": args.actor.lr_scheduler,
            "lr_warmup_ratio": args.actor.lr_warmup_ratio,
            "min_lr_ratio": args.actor.min_lr_ratio,
            "max_norm": args.actor.max_norm,
            "scheduler_steps": max_steps,
        }
        self.actor, self.actor_optim, self.actor_scheduler = strategy.prepare((actor, actor_cfg))
        self.model_and_optimizer = (self.actor, self.actor_optim)

        # load checkpoint
        self.checkpoint_states = {}
        load_dir = None
        ckpt_path = os.path.join(args.ckpt.path, "_actor")
        if args.ckpt.load_enable and os.path.exists(ckpt_path):
            strategy.print(f"Loading the checkpoint: {ckpt_path}")
            # LOAD_MODEL_ONLY=1: skip optim/scheduler state to allow switching optimizer kinds
            # (e.g. Adam ckpt → Muon resume). LambdaLR's strict-zip on get_lr breaks when
            # base_lrs (loaded, 1 entry for Adam) mismatches lr_lambdas (fresh, 4 entries for Muon).
            model_only = os.environ.get("LOAD_MODEL_ONLY", "0") == "1"
            load_dir, states = strategy.load_ckpt(
                self.actor.model,
                ckpt_path,
                optimizer=None if model_only else self.actor_optim,
                scheduler=None if model_only else self.actor_scheduler,
            )
            self.checkpoint_states = states

        # configure Trainer
        self.trainer = PolicyTrainer(
            strategy,
            self.actor,
            actor_optim=self.actor_optim,
            actor_scheduler=self.actor_scheduler,
            micro_train_batch_size=args.train.micro_batch_size,
            tokenizer=self.tokenizer,
            vllm_engines=self.vllm_engines,
        )
        # --actor.dflash_lr: the drafter resumes from the file save_checkpoint writes into the actor's
        # checkpoint. A checkpoint without one, made before the flag was on, leaves the drafter as loaded.
        if self.trainer.draft is not None and load_dir and os.path.isfile(os.path.join(load_dir, "draft.pt")):
            strategy.print(f"Loading the drafter: {load_dir}/draft.pt")
            state = torch.load(os.path.join(load_dir, "draft.pt"), map_location="cuda")
            self.trainer.draft.load_state_dict(state["draft"])
            # The moments alone: the learning rate and the other settings stay the command line's.
            optim = self.trainer.draft_optim
            optim.load_state_dict({**optim.state_dict(), "state": state["moments"]})
            strategy.offload_moments_to_cpu(optim)
        if self.vllm_engines is not None and args.train.check_weight_update_equal:
            if self.checkpoint_states:
                strategy.print(
                    "[check_weight_update] skipped: resumed from a checkpoint, so the actor no longer "
                    "holds the weights the engines loaded"
                )
            else:
                self.trainer.verify_weight_sync()

    def to_device(self, device: str) -> None:
        super().to_device(device)
        trainer = getattr(self, "trainer", None)  # not built yet when the engines leave for the model load
        if trainer is not None and trainer.draft is not None:
            self.strategy.to_device(trainer.draft, trainer.draft_optim, device)

    def fit(self, kl_ctl: float = 0, train: bool = True):
        """Train actor model with the replay buffer.

        ``train=False`` (critic warmup / actor freeze) skips the policy update but
        still drains the replay buffer, so it does not accumulate across the frozen
        steps while the critic keeps training on the same rollouts.
        """
        torch.cuda.empty_cache()
        status = {}
        if train:
            self.actor.train()
            status = self.trainer.policy_train(kl_ctl)
        self.trainer.replay_buffer.clear()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        return status

    def export_hf_model(self):
        """Export HF safetensors snapshot to ckpt.output_dir.

        This is NOT a resumable checkpoint — for that, see ``save_checkpoint``
        (DCP rolling save). Called once at end of training to produce a
        deployable HF model directory.
        """
        args = self.strategy.args

        self.strategy.save_model(
            self.actor,
            self.tokenizer,
            args.ckpt.output_dir,
        )
        self.trainer.export_draft(args.ckpt.output_dir)

    def forward(self, experience) -> torch.Tensor:
        """Old actor action log-probs for one rollout Experience — the old log-probs used off-policy
        and the student side of the KL-as-reward path (on_policy_distill / reinforce-KL). reload()
        first fetches the sample's heavy tensors (token ids / images / routing) from the producing
        runner's shared-memory store — they reach this rank straight from the runner, never through
        the controller. Called per sample by execute_batch; the controller attaches the result as
        action_log_probs."""
        experience = experience.reload()
        device = torch.cuda.current_device()

        # VLM: merge pre-processed multimodal inputs.
        mm_inputs = {}
        if experience.mm_train_inputs and getattr(self.actor, "is_vlm", False):
            mm_inputs = merge_mm_train_inputs(experience.mm_train_inputs, device)

        routed_experts = experience.routed_experts
        self.actor.eval()
        with torch.no_grad():
            output = self.actor(
                experience.sequences.to(device),
                experience.action_mask.to(device),
                experience.attention_mask.to(device),
                # R3: replay rollout routing so old picks the same experts as training.
                routed_experts=routed_experts.to(device) if routed_experts is not None else None,
                **mm_inputs,
            )
        self.actor.train()  # reset model state
        return output["action_log_probs"].to("cpu")

    def broadcast_to_vllm(self):
        self.trainer.broadcast_to_vllm()

    def get_checkpoint_states(self):
        return self.checkpoint_states

    def append(self, experience: Experience):
        # reload() fetches the sample's heavy tensors (images / token ids / routing) from the
        # producing runner's shared-memory store — they reach this rank straight from the runner,
        # never through the controller. A no-op for an already-local experience.
        self.trainer.replay_buffer.append(experience.reload())

    def save_checkpoint(self, tag, client_states=None, metric_value=None, metric_key=None):
        args = self.strategy.args
        client_states = client_states or {}
        draft = self.trainer.draft
        if draft is not None and self.strategy.is_rank_0():
            # --actor.dflash_lr: the drafter, the same on every rank, with its Adam moments, in a file of
            # its own inside the actor's checkpoint, which is pruned with it. Written whole and first: the
            # actor's save below is what marks the checkpoint as the one to resume from.
            state = {"draft": draft.state_dict(), "moments": self.trainer.draft_optim.state_dict()["state"]}
            path = os.path.join(args.ckpt.path, "_actor", tag, "draft.pt")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            torch.save(state, path + ".tmp")
            os.replace(path + ".tmp", path)
        self.strategy.save_ckpt(
            self.actor.model,
            os.path.join(args.ckpt.path, "_actor"),
            tag,
            args.ckpt.dcp_max_num,
            args.ckpt.max_mem,
            client_states,
            metric_value=metric_value,
            metric_key=metric_key,
            optimizer=self.actor_optim,
            scheduler=self.actor_scheduler,
        )
        if self.save_hf_ckpt:
            # Versioned HF export mirrors the DCP layout (_actor/<tag>) and gets its own
            # recency pruning, so save_hf can run every step without unbounded disk growth.
            hf_root = os.path.join(args.ckpt.path, "_hf")
            self.strategy.save_model(self.actor, self.tokenizer, os.path.join(hf_root, tag))
            self.trainer.export_draft(os.path.join(hf_root, tag))
            self.strategy.prune_checkpoints(hf_root, tag, args.ckpt.max_num, args.ckpt.max_mem)
        torch_dist_barrier_and_cuda_sync()
