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

"""Molt agent primitives — Gymnasium-aligned.

User writes one of two behavior classes:

    Env       — async step(state) -> Result ; async reset(state) -> dict
    ChatAgent  — async run(ctx: ChatContext) -> Result   (in chat_agent.py)

The trainer drives one of two Runners (both subclass Runner):

    StepEnvRunner   — binds an Env subclass; framework owns the LLM loop.
    ChatAgentRunner — binds a ChatAgent subclass; user owns the loop via the
                      OpenAI or Anthropic SDK against the session URL.
                      (in chat_agent.py)

`Result` mirrors Gymnasium's (observation, reward, terminated, truncated, info)
step-return tuple — used by both the per-step `Env.step()` and the one-shot
`ChatAgent.run()`. `Trajectory` is the accumulated rollout the trainer consumes.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import sys
from abc import ABC, abstractmethod
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import torch

from molt.utils.logging_utils import init_logger
from molt.utils.vlm_utils import (
    accumulate_mm_inputs,
    estimate_vllm_input_expansion_delta,
    media_token_ids,
    process_prompt_with_images,
)

logger = init_logger(__name__)


def _first_scalar(value):
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "flatten"):
        value = value.detach().flatten()
        return value[0].item() if value.numel() else None
    if isinstance(value, (list, tuple)):
        return _first_scalar(value[0]) if value else None
    return value


# Tokenizing an observation is a multi-second CPU op that must not share asyncio's default
# executor: a blocking agent parking its whole trajectory there saturates the pool, and the
# tokenize it awaits through the loopback chat server then starves and deadlocks. Off the hot
# path (one call per turn, gated by generation), so a small dedicated pool suffices.
_TOKENIZE_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="tokenize")


def _tokenize_observation(hf_tokenizer, text, images):
    """VLM-aware first-tokenize for the rollout entry point.

    Returns (tokens, mm_train_inputs, pil_images). When `images` is empty or
    `hf_tokenizer` has no image_processor, the last two are (None, []).
    """
    if images and hasattr(hf_tokenizer, "image_processor"):
        return process_prompt_with_images(hf_tokenizer, text, images)
    tokens = hf_tokenizer(text=text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
    return tokens, None, []


def _extract_generation_logprobs(action_token_ids, generation_logprobs):
    if generation_logprobs is None:
        raise RuntimeError("vLLM did not return token logprobs while rollout importance correction is enabled.")
    if len(generation_logprobs) != len(action_token_ids):
        raise RuntimeError(
            "vLLM token logprobs must align with generated token ids: "
            f"got {len(generation_logprobs)} logprob entries for {len(action_token_ids)} tokens."
        )
    out = []
    for token_id, entries in zip(action_token_ids, generation_logprobs):
        entry = entries.get(token_id) if entries else None
        out.append(entry.logprob if entry is not None else 0.0)
    return out


# ---------------------------------------------------------------------------
# Result — Gymnasium-style return type from Env.step() and ChatAgent.run().
# Fields mirror gymnasium.Env.step return:
#   observation, reward, terminated, truncated, info
# Molt extras: score (scoreboard), images (multimodal), sampling_params.
# ---------------------------------------------------------------------------
@dataclass
class Result:
    reward: float | torch.Tensor = 0.0  # Env.step: added to the episode's reward; ChatAgent.run: the reward
    observation: str = ""  # Env.step only: next-turn text, appended as is (must carry the turn markup)
    terminated: bool = True  # episode finished naturally (Env.step: False asks for another turn)
    truncated: bool = False  # cut off externally (max turns etc.)
    info: dict = field(default_factory=dict)  # numbers are logged as metrics, strings stay on the sample
    score: float | torch.Tensor | None = None  # defaults to reward at trainer boundary
    images: list | None = None  # Env.step: the observation's images; ChatAgent.run: replaces the dataset images
    sampling_params: object = None  # Env.step only: sampling params for the turns that follow


# ---------------------------------------------------------------------------
# Trajectory — the tokens of one rollout, as the trainer consumes them. A chat rollout whose
# history was rewritten comes as several Trajectory segments (see _chat_server). Field names are
# the stable contract with samples_generator; group_id / rollout_id are stamped by
# AgentRunnerActor.run_group after the rollout.
# ---------------------------------------------------------------------------
@dataclass
class Trajectory:
    prompt: str  # the dataset prompt (chat agents: the text of its last user turn)
    label: str  # the dataset label
    images: object  # the dataset row's image references
    observation_text: str  # step runner: the text so far (prompt, actions, feedback), as Env.step receives it
    observation_tokens: list  # every token so far: the prompt, each action and each feedback, in order
    mm_train_inputs: object = None  # the processor's image tensors (pixel_values, ...) for the training forward
    pil_images: list = field(default_factory=list)  # the loaded images, sent to vLLM with every generation
    # Computed per turn from the processor; tracks the actual model.
    image_budget: int = 0  # extra tokens vLLM injects when it re-expands the multimodal placeholder ids
    action_ranges: list = field(default_factory=list)  # (start, end) in observation_tokens of each generated turn
    # Tokens that older weights generated (slime's mask_offpolicy_in_partial_rollout). The HTTP
    # transport does not count them from the reply's weight_versions spans, so every entry is 0 and
    # such tokens are corrected by --algo.advantage.is_correction_level instead.
    off_policy_action_lens: list = field(default_factory=list)  # per action: leading tokens kept out of the loss
    # How many weight syncs the engines had taken when they sampled the segment's tokens (vLLM's
    # weight_versions spans of each reply). The trainer reads the weight lag from the oldest
    # (--train.max_weight_lag).
    weight_versions: list = field(default_factory=list)  # the weight version of each span of each reply, oldest first
    rollout_log_probs: list | None = None  # the sampler's log-prob per token; 0.0 outside the action ranges
    # One ``(ids [n, k], log_probs [n, k])`` pair per action range, parsed by the transport
    # (``generation.top_logprobs``). None unless requested (sampling_params.logprobs > 1).
    rollout_top_logprobs: list | None = None  # score centering: the sampler's top-k per generated token
    # R3 (rollout routing replay): one ``[num_moe_layers, topk]`` int16 row per token, filled by
    # absorb_routing so the training forward (AutoModel RouterReplay) picks the rollout's experts.
    # A token the engine returned no routing for stays None and is routed naturally.
    routed_experts: list | None = None  # the rollout's MoE expert ids per token; None when capture is off
    reward: float = 0.0  # the episode's reward: the sum of the Env.step rewards, or ChatAgent.run's
    scores: float = 0.0  # Result.score of the last step, or its reward when the agent set none
    truncated: bool = False  # a turn hit its token limit, the context ran out, or the agent cut the episode
    extra_logs: dict = field(default_factory=dict)  # Result.info of the last step
    group_id: str | None = None  # one per prompt group (N rollouts); GRPO baseline averaging
    rollout_id: str | None = None  # one per rollout; its segments share it, so its reward counts once

    def append_action(self, action_tokens, action_logprobs=None, off_policy_len=0, action_top_logprobs=None):
        start = len(self.observation_tokens)
        self.observation_tokens.extend(action_tokens)
        self.action_ranges.append((start, len(self.observation_tokens)))
        self.off_policy_action_lens.append(int(off_policy_len))
        if self.rollout_log_probs is not None:
            self.rollout_log_probs.extend(action_logprobs or [0.0] * len(action_tokens))
        if self.rollout_top_logprobs is not None:
            if action_top_logprobs is None or len(action_top_logprobs[0]) != len(action_tokens):
                raise RuntimeError("vLLM did not return the sampler's top-k logprobs for every generated token.")
            self.rollout_top_logprobs.append(action_top_logprobs)
        if self.routed_experts is not None:
            # placeholders; absorb_routing() fills them by absolute position (R3)
            self.routed_experts.extend([None] * len(action_tokens))

    def append_feedback(self, action_text: str, feedback_text: str, feedback_tokens):
        self.observation_text = self.observation_text + action_text + feedback_text
        self.observation_tokens.extend(feedback_tokens)
        if self.rollout_log_probs is not None:
            self.rollout_log_probs.extend([0.0] * len(feedback_tokens))
        if self.routed_experts is not None:
            # placeholders; the next turn's absorb_routing() fills them from its prefill
            # routing (by absolute position), else they stay None -> natural routing.
            self.routed_experts.extend([None] * len(feedback_tokens))

    def absorb_routing(self, request_output):
        """Place this turn's rollout MoE routing onto ``routed_experts`` (R3).

        The rollout engine returns the per-token expert ids for the tokens it processed,
        indexed from absolute position 0: all of them on the completion, or the generated
        tokens' there and the prompt's on the request, which are then concatenated.
        We lay it down first-writer-wins so each token keeps the routing from the turn
        that first produced it, leaving positions the engine gave no routing for as None
        (a sentinel downstream, so the training forward routes them naturally). No-op when
        capture is off. Call AFTER :meth:`append_action` so the generated positions exist.
        """
        gen = getattr(request_output.outputs[0], "routed_experts", None)
        if gen is None:
            return
        prompt = getattr(request_output, "prompt_routed_experts", None)
        routed = (list(prompt) + list(gen)) if prompt is not None else list(gen)
        if self.routed_experts is None:
            self.routed_experts = [None] * len(self.observation_tokens)
        for i in range(min(len(routed), len(self.routed_experts))):
            if self.routed_experts[i] is None:
                # copy: the engine hands back a read-only view under async D2H
                self.routed_experts[i] = routed[i].copy()


# ---------------------------------------------------------------------------
# Env — gym-style per-episode behavior. Subclass and implement step(); reset()
# is optional (default passes observation through).
# ---------------------------------------------------------------------------
class Env(ABC):
    def __init__(self, *args, **kwargs):
        pass

    async def reset(self, state: dict, **kwargs) -> dict:
        """Optional per-episode setup; override to rewrite the initial observation.

        Args:
            state: ``{"observation": <prompt str>, "label": <ground truth>}``.

        Returns:
            The (possibly modified) state dict; ``state["observation"]`` becomes
            the first model input. Default is an identity passthrough.
        """
        return state

    @abstractmethod
    async def step(self, state: dict, **kwargs) -> Result:
        """Score one model turn and optionally produce next-turn feedback.

        Args:
            state: keys ``observation_text`` (context so far), ``action_text``
                (the model's latest generation), ``label`` (ground truth), and
                ``sampling_params`` (this turn's params).

        Returns:
            Result with a scalar ``reward`` (required). Optional: ``observation``
            (next-turn feedback text for multi-turn), ``score`` (defaults to
            reward), ``info`` (numeric values are logged as metrics; string values
            stay on the sample as textual feedback and are None on samples that omit
            them), ``images``, ``sampling_params``, and ``terminated`` / ``truncated``
            to end the episode.

        The rewards of an episode's turns are summed; ``score`` and ``info`` keep the last
        turn's value. ``observation`` is tokenized as is and appended after the action, on the
        last turn too, so it must carry the model's own turn markup: the end of the assistant
        turn, the feedback turn and the next generation prompt (examples/python/agents/geo3k.py).
        The runner passes no keyword arguments to ``reset`` or ``step``.
        """
        raise NotImplementedError

    async def close(self):
        """Optional per-episode teardown. StepEnvRunner calls this on every exit
        path (episode end, context exhaustion, exception) — override to release
        OS resources such as subprocesses or VMs. Default: no-op.

        Contract: close() may run before reset() has succeeded (an aborted episode),
        so it must tolerate partially-initialized state."""


# ---------------------------------------------------------------------------
# Runner — abstract base: one rollout per execute() call, returned as a Trajectory
# (StepEnvRunner, in this file) or as its list of Trajectory segments (ChatAgentRunner,
# in chat_agent). The trainer consumes the Trajectory dataclass directly.
# ---------------------------------------------------------------------------
class Runner(ABC):
    # Where the chat template is applied; both runners read the same chat-format dataset
    # (--data.apply_chat_template). True: the dataset renders the prompt and the step runner appends
    # raw feedback tokens after it. False (ChatAgentRunner): the chat server renders the raw messages
    # once; a dataset pre-render would double-template and drop the image on structured-content VLMs.
    PRERENDER_PROMPT = True

    @abstractmethod
    async def execute(
        self,
        prompt: str,
        label: Any,
        sampling_params,
        max_length: int,
        hf_tokenizer,
        llm_engine,
        images=None,
        tools=None,
    ) -> Trajectory | list[Trajectory]:
        raise NotImplementedError


def load_agent_runner(agent_path: str) -> Runner:
    """Import ``agent_path`` and instantiate its ``AgentRunner`` (a ``Runner``).

    Loaded by the rollout driver/pool; the runner drives generation against the router,
    so it is engine-independent.
    """
    assert agent_path and agent_path.endswith(".py"), "Agent path must be a Python file"
    import importlib.util

    spec = importlib.util.spec_from_file_location("agent_module", agent_path)
    agent_module = importlib.util.module_from_spec(spec)
    # Registered only while the file runs: a dataclass with postponed annotations looks its module up
    # there. Left registered, Ray would pickle the agent's classes by reference to a module that the
    # processes receiving them never loaded; unregistered, it pickles them by value.
    sys.modules[spec.name] = agent_module
    try:
        spec.loader.exec_module(agent_module)
    finally:
        sys.modules.pop(spec.name, None)

    assert hasattr(agent_module, "AgentRunner"), "Agent module must contain AgentRunner class"
    agent_runner_cls = agent_module.AgentRunner
    assert issubclass(agent_runner_cls, Runner), "AgentRunner must inherit from Runner"
    return agent_runner_cls()


# ---------------------------------------------------------------------------
# StepEnvRunner — drives an Env via step/reset. Owns the LLM generation loop,
# tokenization, multimodal accounting, and per-turn budget enforcement.
# ---------------------------------------------------------------------------
class StepEnvRunner(Runner):
    def __init__(self, env_cls):
        assert issubclass(env_cls, Env), "env_cls must inherit from Env"
        self.env_cls = env_cls

    async def execute(
        self, prompt, label, sampling_params, max_length, hf_tokenizer, llm_engine, images=None, tools=None
    ):
        # tools are already rendered into the pre-rendered prompt (dataset chat template);
        # the kwarg exists only for Runner signature parity with the chat path.
        env = self.env_cls()  # fresh env instance per episode
        # One session id for the whole rollout, sent as the router's x-session-id: the key that keeps
        # every turn on one engine under consistent_hash (the default cache_aware pins by token prefix
        # instead). Per-rollout, like vime/slime.
        rollout_sid = uuid4().hex

        try:
            reset = await env.reset({"observation": prompt, "label": label})
            observation_text = reset["observation"]

            # process_prompt_with_images (inside _tokenize_observation) is a multi-second CPU op per image.
            # run_group gathers n_samples rollouts on ONE actor event loop, so a synchronous tokenize
            # blocks the loop and serializes the group (+ stalls the others' awaited generations). Run it
            # in a thread so the loop stays free and rollouts overlap (mirrors the chat server).
            obs_tokens, mm_train_inputs, pil_images = await asyncio.get_running_loop().run_in_executor(
                _TOKENIZE_EXECUTOR, _tokenize_observation, hf_tokenizer, observation_text, images
            )
            image_budget = 0
            if pil_images:
                image_budget = estimate_vllm_input_expansion_delta(
                    hf_tokenizer, obs_tokens, mm_train_inputs, pil_images
                )

            generation_reserve = sampling_params.max_tokens or 32
            max_initial_length = max(1, max_length - generation_reserve - image_budget)
            if len(obs_tokens) > max_initial_length:
                if pil_images:
                    raise ValueError(
                        f"VLM prompt length ({len(obs_tokens)}) exceeds max_initial_length ({max_initial_length}). "
                        "Truncating VLM prompts would break image token alignment with pixel_values. "
                        "Please increase --data.max_len or decrease --rollout.max_new_tokens."
                    )
                logger.warning(
                    f"Initial observation length ({len(obs_tokens)}) exceeds max_initial_length "
                    f"({max_initial_length}). Truncating to fit within max_length ({max_length})."
                )
                obs_tokens = obs_tokens[-max_initial_length:]
                observation_text = hf_tokenizer.decode(obs_tokens, skip_special_tokens=False)

            trajectory = Trajectory(
                prompt=prompt,
                label=label,
                images=images,
                observation_text=observation_text,
                observation_tokens=obs_tokens,
                mm_train_inputs=mm_train_inputs,
                pil_images=pil_images,
                image_budget=image_budget,
                rollout_log_probs=[0.0] * len(obs_tokens) if sampling_params.logprobs is not None else None,
                rollout_top_logprobs=[] if (sampling_params.logprobs or 0) > 1 else None,
            )

            while True:
                remaining = max_length - len(trajectory.observation_tokens) - trajectory.image_budget
                turn_sp = deepcopy(sampling_params)
                # Per-turn cap; remaining context dominates if smaller.
                if turn_sp.max_tokens is None or turn_sp.max_tokens > remaining:
                    turn_sp.max_tokens = remaining
                if turn_sp.max_tokens <= 0:
                    trajectory.truncated = True
                    break
                # A late turn's remaining budget can drop below a configured min_tokens;
                # vLLM only validates min<=max at construction, not on reassignment.
                min_tokens = getattr(turn_sp, "min_tokens", None)
                if min_tokens is not None and min_tokens > turn_sp.max_tokens:
                    turn_sp.min_tokens = turn_sp.max_tokens

                mm_data = {"image": trajectory.pil_images} if trajectory.pil_images else None
                request_output, off_policy_len = await llm_engine.generate(
                    trajectory.observation_tokens, turn_sp, multi_modal_data=mm_data, session_id=rollout_sid
                )
                generation = request_output.outputs[0]
                action_tokens = generation.token_ids
                # /inference/v1/generate is token-only (generation.text == ""); decode from the ids so
                # Env.step sees the action text. skip_special_tokens=False keeps answer markers (<answer>,
                # \boxed, tool tags) — matches observation_text decoding above.
                action_text = generation.text or (
                    hf_tokenizer.decode(action_tokens, skip_special_tokens=False) if action_tokens else ""
                )
                trajectory.truncated = trajectory.truncated or generation.finish_reason == "length"

                result: Result = await env.step(
                    {
                        "observation_text": trajectory.observation_text,
                        "action_text": action_text,
                        "label": label,
                        "sampling_params": turn_sp,
                    }
                )
                if not isinstance(result, Result):
                    raise TypeError(f"Env.step must return a Result, got {type(result).__name__}")

                reward_val = _first_scalar(result.reward)
                if reward_val is None:
                    raise ValueError("Env.step must return a Result with a scalar reward.")
                score_val = _first_scalar(result.score) if result.score is not None else reward_val

                trajectory.reward += reward_val
                trajectory.scores = score_val
                trajectory.extra_logs = result.info or {}

                action_logprobs = None
                if trajectory.rollout_log_probs is not None:
                    action_logprobs = _extract_generation_logprobs(action_tokens, generation.logprobs)
                trajectory.append_action(
                    action_tokens,
                    action_logprobs,
                    off_policy_len=off_policy_len,
                    action_top_logprobs=getattr(generation, "top_logprobs", None),
                )
                trajectory.weight_versions += getattr(generation, "weight_versions", ())
                trajectory.absorb_routing(request_output)  # fills routing by absolute position (R3)

                feedback_tokens = _tokenize_feedback(
                    hf_tokenizer, result.observation, result.images, trajectory, max_length
                )
                feedback_budget = max(0, max_length - len(trajectory.observation_tokens) - trajectory.image_budget)
                feedback_tokens = feedback_tokens[:feedback_budget]
                trajectory.append_feedback(action_text, result.observation, feedback_tokens)

                if result.sampling_params is not None:
                    sampling_params = deepcopy(result.sampling_params)

                if result.terminated or result.truncated:
                    trajectory.truncated = trajectory.truncated or result.truncated
                    break

            return trajectory
        finally:
            # An env can own OS resources (a subprocess, a VM, a browser), and episodes routinely
            # exit without step() ever returning terminated/truncated (context exhaustion,
            # exceptions) — close here so teardown never depends on the env's own GC. A close()
            # failure must not discard the completed trajectory or mask an in-flight error.
            try:
                await env.close()
            except Exception:
                logger.warning("Env.close() failed; resources may leak", exc_info=True)


def _tokenize_feedback(hf_tokenizer, feedback_text: str, new_images, trajectory: Trajectory, max_length: int):
    """Tokenize next-turn feedback; absorb new images when budget allows."""
    if new_images and hasattr(hf_tokenizer, "image_processor"):
        tokens, new_mm, new_pil = process_prompt_with_images(hf_tokenizer, feedback_text, new_images)
        new_budget = estimate_vllm_input_expansion_delta(hf_tokenizer, tokens, new_mm, new_pil)
        if (
            len(trajectory.observation_tokens) + len(tokens) + trajectory.image_budget + new_budget <= max_length
            or new_mm is None
        ):
            trajectory.pil_images.extend(new_pil)
            trajectory.mm_train_inputs = accumulate_mm_inputs(trajectory.mm_train_inputs, new_mm)
            trajectory.image_budget += new_budget
            return tokens
        # Overflow — drop images and strip their placeholder ids so vLLM does not try to expand them.
        # Same resolver the truncation guard uses: a placeholder this misses has no pixel_values
        # under it and misaligns the actor's vit-embed scatter.
        pad_ids = media_token_ids(hf_tokenizer)
        return [t for t in tokens if t not in pad_ids]
    return hf_tokenizer(text=feedback_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].tolist()
