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

"""Chat-completion agent — public face for the chat-agent path.

Subclass `ChatAgent` and implement `run(ctx)`. A stock OpenAI *or* Anthropic
client points at the session URL with `api_key=EMPTY`, and the server captures
the token trace because the URL carries the session id as a path prefix
(`/s/<id>`). No `extra_body`, no `logprobs=True`, no auth/session plumbing
leaks into agent code. `ChatAgent.run` says what a request may carry and what
the reply holds.

    from openai import AsyncOpenAI
    from molt.agents import ChatAgent, ChatAgentRunner, ChatContext, Result

    class MyAgent(ChatAgent):
        async def run(self, ctx: ChatContext) -> Result:
            client = AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key)
            resp = await client.chat.completions.create(
                model=ctx.model_name,
                messages=list(ctx.messages),  # the dataset row, ready to send
                max_tokens=ctx.sampling_params.max_tokens,
            )
            return Result(reward=grade(resp.choices[0].message.content, ctx.label))

    class AgentRunner(ChatAgentRunner):
        def __init__(self):
            super().__init__(MyAgent)

Same server, Anthropic wire — point `AsyncAnthropic` at `ctx.session_url`
(no `/v1` suffix; the SDK appends `/v1/messages` itself):

    from anthropic import AsyncAnthropic

    client = AsyncAnthropic(base_url=ctx.session_url, api_key=ctx.api_key)
    msg = await client.messages.create(
        model=ctx.model_name,
        messages=list(ctx.messages),
        max_tokens=ctx.sampling_params.max_tokens,
    )
    text = msg.content[0].text

The server is a FastAPI forwarder on loopback (127.0.0.1) in front of the vLLM
engines, so a third-party agent framework running on the same host reaches it
through `ctx.base_url` / `ctx.session_url` as well.
"""

from __future__ import annotations

import asyncio
import base64
import io
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from fastapi import FastAPI

from molt.agents._chat_server import (
    ChatServerState,
    mount_session_capture,
    serve_on_current_loop,
    stitch_session,
)
from molt.agents.base import Result, Runner
from molt.utils.logging_utils import init_logger
from molt.utils.vlm_utils import load_images

# The model id agents send as ``ctx.model_name`` and get back in every reply. The chat server does
# not read a request's ``model``; the transport names the served model to the router itself.
_SERVED_MODEL_NAME = "policy"

logger = init_logger(__name__)


# ---------------------------------------------------------------------------
# ChatContext — per-rollout bundle handed to ChatAgent.run().
# ---------------------------------------------------------------------------
@dataclass
class ChatContext:
    # The dataset row as OpenAI wire-format messages: system/multi-turn structure preserved,
    # `<image>` placeholders inlined as image_url data URIs. Send them verbatim
    # (`messages=list(ctx.messages)`) — the chat server renders them once with the model's own
    # template, so step and chat runners consume the SAME chat-format dataset.
    messages: list
    # The dataset row's `tools` column (--data.tools_key): OpenAI function-call schemas, the
    # same ones the step runner renders into its prompt. None when the dataset has none.
    tools: list | None
    prompt: str  # the last user turn's text — a scalar view of the task (grading/logging)
    label: Any
    images: list | None
    # Session-scoped base_url WITH the "/v1" suffix, e.g.
    # "http://127.0.0.1:port/s/<sid>/v1". Point a stock OpenAI client here
    # (the SDK appends "/chat/completions"); every call is traced transparently.
    base_url: str
    # The same session root WITHOUT "/v1", e.g. ".../s/<sid>". Point a stock
    # Anthropic client here — AsyncAnthropic appends "/v1/messages" itself.
    session_url: str
    model_name: str
    api_key: str  # always "EMPTY" — session lives in base_url, not auth
    session_id: str  # raw id; rarely needed once base_url carries it
    sampling_params: Any
    max_length: int


# ---------------------------------------------------------------------------
# ChatAgent — behavior class for the chat-agent path. User owns the loop and uses
# `openai.AsyncOpenAI` directly.
# ---------------------------------------------------------------------------
class ChatAgent(ABC):
    def __init__(self, *args, **kwargs):
        pass

    @abstractmethod
    async def run(self, ctx: ChatContext) -> Result:
        """Run one episode against an OpenAI-compatible endpoint and score it.

        Point ``openai.AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key)``
        at the session URL; every call through it is recorded as the rollout's
        training Trajectory (several segments if the history is rewritten
        mid-episode). Start from ``ctx.messages`` / ``ctx.tools`` (the dataset row,
        ready to send verbatim), grade against ``ctx.label``, and respect
        ``ctx.sampling_params`` / ``ctx.max_length`` for the generation budget.

        The server answers with one non-streaming reply whose content is the
        model's raw text, so a tool call is text to parse (see
        examples/python/agents/chat_geo3k.py). From a request it reads
        ``messages``, ``tools`` (rendered by the chat template), ``max_tokens``
        (or ``max_completion_tokens``) and, on the Anthropic wire, ``system``. It
        samples at the rollout's ``temperature`` / ``top_p`` and warns about a
        request that asks for others; ``model``, ``stream``, ``stop`` and the
        rest are not read.

        Returns:
            Result with a scalar ``reward`` (required); ``score`` and ``info``
            are optional (same contract as ``Env.step``). Set ``truncated=True``
            when your own loop cuts the episode off (a turn cap, a wall-clock
            budget, ...): the server only detects generation-length / context
            truncation by itself, and the trainer's ``truncated_rate`` metrics
            read the OR of the two. ``observation``, ``terminated`` and
            ``sampling_params`` are not read on this path, and ``images``
            replaces the dataset images the sample carries.
        """
        raise NotImplementedError


def _pil_data_uri(pil) -> str:
    buf = io.BytesIO()
    pil.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _extract_prompt_text(prompt) -> str:
    """Scalar text view of the last user turn: its text parts joined, images skipped.

    Multimodal rows carry list content ([{type:text}, {type:image_url}, ...]); keeping only
    the text guarantees ChatContext.prompt / grading always receive a plain string.
    """
    if not isinstance(prompt, list):
        return str(prompt)
    last_user = next((m for m in reversed(prompt) if m.get("role") == "user"), None)
    content = last_user.get("content") if last_user else ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return "" if content is None else str(content)
    return "".join(part.get("text") or "" for part in content if isinstance(part, dict) and part.get("type") == "text")


def _wire_messages(prompt, images) -> list:
    """Dataset row -> OpenAI wire-format messages, ready to send verbatim.

    Each ``<image>`` in a user turn's text consumes the next image of the row's images
    column (in order) as an ``image_url`` data URI — the wire analogue of the step
    path's placeholder expansion, so both runners read the dataset identically.
    Structured (list) content and images the text never references pass through on
    ``ctx.images`` untouched."""
    messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": str(prompt)}]
    pil_images = list(load_images(images)) if images else []
    out = []
    for msg in messages:
        content = msg.get("content")
        if pil_images and msg.get("role") == "user" and isinstance(content, str) and "<image>" in content:
            parts = []
            for i, chunk in enumerate(content.split("<image>")):
                if i:
                    # More markers than images: keep the literal marker so the mismatch
                    # surfaces at the processor's count check instead of vanishing here.
                    parts.append(
                        {"type": "image_url", "image_url": {"url": _pil_data_uri(pil_images.pop(0))}}
                        if pil_images
                        else {"type": "text", "text": "<image>"}
                    )
                if chunk:
                    parts.append({"type": "text", "text": chunk})
            msg = {**msg, "content": parts}
        out.append(msg)
    return out


# ---------------------------------------------------------------------------
# ChatAgentRunner — drives a ChatAgent subclass; returns its token traces as the
# list of Trajectory segments the trainer consumes.
# ---------------------------------------------------------------------------
class ChatAgentRunner(Runner):
    # The chat server renders the raw messages (see Runner.PRERENDER_PROMPT);
    # --data.apply_chat_template is still required, asserted at startup.
    PRERENDER_PROMPT = False

    def __init__(self, agent_cls: type[ChatAgent]):
        assert issubclass(agent_cls, ChatAgent), "agent_cls must inherit from ChatAgent"
        self.agent_cls = agent_cls
        self._state: ChatServerState | None = None
        self._server_root: str | None = None
        self._server_task: asyncio.Task | None = None
        self._boot_lock = asyncio.Lock()  # serialize first-call server bring-up

    async def _ensure_server(self, llm_engine, hf_tokenizer, max_length, sampling_params):
        """Bring the loopback chat forwarder up once, on the actor's OWN event loop.
        It forwards each turn over HTTP to the router (via the transport's shared aiohttp
        session). Concurrent first calls are serialized; later return at once."""
        if self._state is not None:
            return
        async with self._boot_lock:
            if self._state is not None:
                return
            app = FastAPI()

            @app.get("/health")
            async def _health():
                return {"status": "ok", "model": _SERVED_MODEL_NAME}

            # transport = the shared RouterGenerateClient; the forwarder renders each turn client-side
            # and generates token-in via the transport (/inference/v1/generate) — see _chat_server.
            state = ChatServerState(llm_engine, hf_tokenizer, _SERVED_MODEL_NAME, max_length, sampling_params)
            mount_session_capture(app, state)
            port, self._server_task = await serve_on_current_loop(app)
            self._server_root = f"http://127.0.0.1:{port}"
            self._state = state
            logger.info(f"Chat server ready at {self._server_root} (model={_SERVED_MODEL_NAME})")

    async def execute(
        self, prompt, label, sampling_params, max_length, hf_tokenizer, llm_engine, images=None, tools=None
    ):
        await self._ensure_server(llm_engine, hf_tokenizer, max_length, sampling_params)
        session_id = uuid4().hex
        messages = await asyncio.to_thread(_wire_messages, prompt, images)
        # Scalar view of the task for grading/logging (and Trajectory.prompt): the last user
        # turn's text — taken from the RAW row (wire messages may have inlined its images).
        prompt_text = _extract_prompt_text(prompt)
        # The session samples at THIS call's sampling_params (train or eval), whatever the agent sends.
        self._state.open(session_id, prompt_text, label, images, sampling_params)
        session_root = f"{self._server_root}/s/{session_id}"
        ctx = ChatContext(
            messages=messages,
            tools=tools,
            prompt=prompt_text,
            label=label,
            images=images,
            base_url=f"{session_root}/v1",
            session_url=session_root,
            model_name=self._state.model_name,
            api_key="EMPTY",
            session_id=session_id,
            sampling_params=sampling_params,
            max_length=max_length,
        )
        try:
            result = await self.agent_cls().run(ctx)
            if not isinstance(result, Result):
                raise TypeError(f"ChatAgent.run must return a Result, got {type(result).__name__}")
            return stitch_session(self._state, session_id, result)
        finally:
            self._state.discard(session_id)
