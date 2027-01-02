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

import inspect
from functools import cached_property
from typing import Optional

import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from molt.trainer.fsdp.packing import log_probs_from_vocab_parallel_logits, unshard_dtensor

from .base import BaseModel, _AttrDict
from .utils import compute_entropy, log_probs_from_hidden_states, log_probs_from_logits


class Actor(BaseModel):
    """Policy model wrapper for RLHF.

    Reuses ``BaseModel`` for construction and the shared ``_forward_backbone``
    (packing / VLM / CP prep + model call); ``forward`` turns the model logits into
    per-token log-probs, optionally entropy, and the action-span log-probs.
    """

    @cached_property
    def _head_in_chunks(self) -> bool:
        """Whether the log-probs can run the output head themselves, on a chunk of the final hidden state at
        a time, instead of reading the model's [tokens, vocab] logits (see ``forward``).

        The conditions of AutoModel's own chunked loss: a forward that takes ``logits_to_keep`` and an
        ``LMHead`` that is the whole path from the hidden state to the logits (no bias, no LoRA adapter, no
        softcap outside the head). A vocab-parallel head keeps the logits path, which scores it shard by shard.
        """
        from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
        from nemo_automodel.components.models.common.lm_head import LMHead

        head = getattr(self.model, "get_output_embeddings", lambda: None)()
        mesh_dims = getattr(self.device_mesh, "mesh_dim_names", None) or ()
        if (
            not isinstance(head, LMHead)
            or "logits_to_keep" not in inspect.signature(self.model.forward).parameters
            or ("tp" in mesh_dims and self.device_mesh["tp"].size() > 1)
        ):
            return False
        try:
            ChunkedCrossEntropy.validate_lm_head(head, model_config=getattr(self.model, "config", None))
        except ValueError:
            return False
        return True

    def forward(
        self,
        sequences: torch.LongTensor,
        action_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        cp_context_stack=None,
        return_entropy=False,
        routed_experts: Optional[torch.Tensor] = None,
        top_ids: Optional[torch.Tensor] = None,
        **mm_inputs,
    ) -> _AttrDict:
        """Run the policy forward and return one named output dict.

        Always returns an ``_AttrDict`` (key- and attribute-accessible) with:

        - ``logits``:           model logits (TP-sharded DTensor unless gathered; of the last position
                                only when the log-probs ran the output head in chunks).
        - ``log_probs``:        ``[B, S-1]`` log-probs of the realized next tokens.
        - ``action_log_probs``: ``[B, num_actions]`` masked to the generated span —
                                only when ``action_mask`` is given (RL / reference).
        - ``entropy``:          ``[B, S-1]`` — only when ``return_entropy`` (RL).
        - ``action_top_log_probs``: ``[B, num_actions, k]`` log-probs of the sampler's top-k
                                candidate ids ``top_ids`` (``[B, S-1, k]``, caller coordinates)
                                — only when given (score centering).
        - ``aux_loss``:         MoE load-balancing loss — only for NeMo custom MoE.
        """
        # The entropy reads every row of the logits, so it keeps the model's own.
        head_in_chunks = self._head_in_chunks and not return_entropy
        output, rolled_sequences, cp_forward, indices, batch, seqlen = self._forward_backbone(
            sequences,
            attention_mask,
            position_ids,
            cp_context_stack,
            mm_inputs,
            output_hidden_states=head_in_chunks,
            routed_experts=routed_experts,
        )
        logits = output["logits"]
        fp32_logits = None

        if return_entropy:
            fp32_logits = unshard_dtensor(logits).to(torch.float32)
            if not cp_forward:
                # Nothing reads this entry, but replacing it lets the raw logits be freed before backward.
                output["logits"] = fp32_logits
            # Entropy of the same temperature-scaled distribution as the policy log-probs below.
            # Divide a copy: log_probs_from_logits applies its own temperature division.
            entropy_src = fp32_logits / self.temperature if self.temperature != 1.0 else fp32_logits
            entropy = compute_entropy(entropy_src)
            # entropy is seq-local even under TP+CP (unshard_dtensor only
            # collapses the TP vocab dim), so restore the full sequence axis the
            # same way as log_probs below.
            entropy = self._restore_full_sequence(
                entropy, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
            )
            output["entropy"] = entropy[:, :-1]

        # Score centering: the sampler's top-k ids ride along as extra targets of the SAME log-prob
        # pass (one log-softmax per row). They arrive step-major (B, S-1, k) in the caller's
        # coordinates and take the labels' seq-axis transform: the CP shard, or real-token packing.
        # Padded to (B, S, k) like rolled_sequences: row t holds the candidates for token t+1.
        def to_label_layout(ids, fill=0):
            if cp_forward:
                # Same verb as the R3 routing ids: THD layouts shard the flattened [B*S] stream
                # (token axes leading) after _forward_backbone padded it to a multiple of 2 * cp_size,
                # so the ids get the same tail; padded layouts shard the seq dim (the sharder pads).
                if self.packing_samples:
                    ids = F.pad(ids, (0, 0, 0, -ids.shape[1] % (2 * self.cp_size)), value=fill)
                    ids = self._cp_sharder.shard_token_tensor(ids, fill=fill)
                else:
                    ids = self._cp_sharder.shard_token_tensor(ids, seq_dim=1, fill=fill)
            elif indices is not None:  # packed forward: same real-token order (and pad) as the labels
                ids = ids.reshape(-1, ids.shape[-1]).index_select(0, indices).unsqueeze(0)
                ids = F.pad(ids, (0, 0, 0, rolled_sequences.shape[1] - ids.shape[1]), value=fill)
            return ids.reshape(*rolled_sequences.shape, -1)

        targets = rolled_sequences
        if top_ids is not None:
            if isinstance(logits, DTensor):
                raise NotImplementedError("top-k log-probs (score centering) need fsdp.tp_size == 1")
            ids = to_label_layout(F.pad(top_ids, (0, 0, 0, 1)))
            targets = torch.cat([rolled_sequences.unsqueeze(-1), ids], dim=-1)
        if head_in_chunks:
            # The output head runs on a chunk of the final hidden state's rows at a time and each chunk is
            # recomputed in backward, so neither the [tokens, vocab] logits nor a gradient of that size is
            # built: on a large vocabulary those are the largest tensors of the step. A head weight FSDP has
            # resharded is gathered with its gradient reduced over the ranks that shard it, like every weight
            # the forward itself uses.
            from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
            from nemo_automodel.components.loss.utils import prepare_lm_weight
            from nemo_automodel.components.training.model_output_utils import get_final_hidden_states

            head = self.model.get_output_embeddings()
            weight = prepare_lm_weight(
                ChunkedCrossEntropy(compile=False),
                self.model,
                grad_reduce_group=head.weight.device_mesh.get_group() if isinstance(head.weight, DTensor) else None,
            )
            # The hidden state in the layout the logits would have had: the labels', with the batch axis a
            # context-parallel forward leaves off them. A packed model may return it without that axis.
            rows = rolled_sequences.shape if rolled_sequences.ndim > 1 else (1, -1)
            hidden = get_final_hidden_states(output)
            hidden = hidden.reshape(*rows, hidden.shape[-1])
            all_log_probs = log_probs_from_hidden_states(hidden, targets, head.project, weight, self.temperature)
        elif isinstance(logits, DTensor):
            all_log_probs = log_probs_from_vocab_parallel_logits(logits, targets, temperature=self.temperature)
        else:
            # Outside CP reuse the entropy's fp32 copy; otherwise pass the raw bf16 logits:
            # log_probs_from_logits chunks the fp32 upcast internally to avoid the [B*S, V] memory
            # spike that OOMs on large-vocab models (Qwen3.6: 152K vocab × 65K tokens = 37 GiB).
            log_probs_input = logits if (cp_forward or fp32_logits is None) else fp32_logits
            all_log_probs = log_probs_from_logits(log_probs_input, targets, temperature=self.temperature)
        top_log_probs = None
        if top_ids is not None:
            log_probs, top_log_probs = all_log_probs[..., 0], all_log_probs[..., 1:]
        else:
            log_probs = all_log_probs

        log_probs = self._restore_full_sequence(
            log_probs, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
        )

        # --actor.mtp_loss_coef: AutoModel's MTP loss, the one of Megatron-Core that slime and verl train
        # with, summed over the tokens here (the trainer divides by the tokens of the update). Depth d of
        # the head, at row t, is scored on token t + 2 + d where the policy generated it; the targets take
        # the labels' layout. The output head the head shares with the policy is read without gradient,
        # merged with its LoRA adapter if it has one, so the loss cannot reach it (Megatron's
        # mtp_detach_heads).
        mtp_hidden = output.get("mtp_per_depth_h")
        if mtp_hidden and action_mask is not None:
            from nemo_automodel.components.loss.chunked_ce import ChunkedCrossEntropy
            from nemo_automodel.components.loss.mtp import calculate_mtp_loss

            generated = F.pad(action_mask.bool(), (seqlen - action_mask.shape[1], 0))
            wanted = sequences.masked_fill(~generated, -100)
            ahead = [F.pad(wanted[:, depth + 2 :], (0, depth + 2), value=-100) for depth in range(len(mtp_hidden))]
            # The same tokens in the same order as the head's hidden states, which a packed model may return
            # without the batch axis the labels have.
            targets = to_label_layout(torch.stack(ahead, dim=-1), fill=-100)
            targets = targets.reshape(*mtp_hidden[0].shape[:-1], -1).unbind(-1)
            head = self.model.get_output_embeddings()
            weight = unshard_dtensor(head.weight)
            if getattr(head, "lora_A", None) is not None:
                delta = unshard_dtensor(head.lora_B.weight) @ unshard_dtensor(head.lora_A.weight)
                weight = weight + head.scale * delta
            output["mtp_loss"] = calculate_mtp_loss(
                ChunkedCrossEntropy(compile=False),
                mtp_per_depth_h=mtp_hidden,
                mtp_per_depth_targets=targets,
                labels=targets[0],
                model=self.model,
                scaling_factor=1.0,
                lm_weight=weight.detach(),
            )
            output["mtp_tokens"] = (targets[0] != -100).sum()

        # Drop the final column: logits[t] predicts token[t+1], so the last
        # position has no target. log_probs / action_log_probs / entropy are all
        # shifted [:, :-1] and stay mutually aligned.
        output["log_probs"] = log_probs[:, :-1]

        # RL / reference (action_mask given) additionally expose the action-span
        # log-probs, zeroed outside the generated tokens.
        if action_mask is not None:
            output["action_log_probs"] = output["log_probs"][:, -action_mask.shape[1] :] * action_mask.float()
            if top_log_probs is not None:
                top_log_probs = self._restore_full_sequence(
                    top_log_probs, cp_forward=cp_forward, batch=batch, seqlen=seqlen, indices=indices
                )
                output["action_top_log_probs"] = top_log_probs[:, :-1][:, -action_mask.shape[1] :]

        return output
