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

"""Unit tests for chat-agent prompt helpers."""

import asyncio
import runpy
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch


@pytest.mark.parametrize(
    "label, answer, expected",
    [
        (0, r"\boxed{0}", 1.0),
        (0.0, r"\boxed{0}", 1.0),
        ("0", r"\boxed{0}", 1.0),
        ({"ground_truth": 0}, r"\boxed{0}", 1.0),
        (0, r"\boxed{1}", 0.0),
        (0.0, r"\boxed{1}", 0.0),
        ("0", r"\boxed{1}", 0.0),
        (None, r"\boxed{0}", 0.0),
        ("", r"\boxed{0}", 0.0),
        ({}, r"\boxed{%}", 0.0),
        ({}, r"\boxed{cm}", 0.0),
        ({}, r"\boxed{{}}", 0.0),
        ([], r"\boxed{[]}", 0.0),
        (False, r"\boxed{False}", 0.0),
    ],
)
def test_math_agents_distinguish_zero_from_a_missing_label(monkeypatch, label, answer, expected):
    from molt.agents import chat_agent
    from molt.agents.base import load_agent_runner

    agents = Path(__file__).resolve().parents[2] / "examples/python/agents"
    params = SimpleNamespace(max_tokens=32, temperature=1.0, logprobs=None)
    tokenizer = Mock(return_value={"input_ids": torch.tensor([[1]])})
    generation = SimpleNamespace(token_ids=[2], text=answer, finish_reason="stop")
    engine = SimpleNamespace(generate=AsyncMock(return_value=(SimpleNamespace(outputs=[generation]), 0)))
    step = load_agent_runner(str(agents / "math.py"))
    trajectory = asyncio.run(step.execute("1 - 1?", label, params, 128, tokenizer, engine))

    client = AsyncMock()
    client.chat.completions.create.return_value.choices = [SimpleNamespace(message=SimpleNamespace(content=answer))]
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=lambda **kwargs: client))
    monkeypatch.setattr(chat_agent, "stitch_session", lambda state, session_id, result: [result])
    chat = load_agent_runner(str(agents / "chat_minimal.py"))
    chat._state = chat_agent.ChatServerState(None, None, "policy", 128)
    chat._server_root = "http://localhost"
    (result,) = asyncio.run(chat.execute("1 - 1?", label, params, 128, None, None))

    assert (trajectory.reward, result.reward.item()) == (expected, expected)


def test_math_agent_grading_keeps_event_loop_responsive(monkeypatch):
    response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=r"\boxed{42}"))])
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=AsyncMock(return_value=response)))
    )
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(AsyncOpenAI=lambda **kwargs: client))
    agent = runpy.run_path(str(Path(__file__).resolve().parents[2] / "examples/python/agents/chat_minimal.py"))
    started, release, timed_out = threading.Event(), threading.Event(), threading.Event()
    score_response = agent["_GRADER"].score_response

    def slow_grader(*args):
        started.set()
        if not release.wait(timeout=1):
            timed_out.set()
        return score_response(*args)

    monkeypatch.setattr(agent["_GRADER"], "score_response", slow_grader)
    ctx = SimpleNamespace(
        base_url="http://localhost",
        api_key="EMPTY",
        model_name="policy",
        messages=[],
        sampling_params=SimpleNamespace(max_tokens=32, temperature=1.0),
        label={"ground_truth": "42"},
    )

    async def run_agent():
        task = asyncio.create_task(agent["MathAgent"]().run(ctx))
        try:
            while not started.is_set() and not task.done():
                await asyncio.sleep(0)
            loop_remained_responsive = not timed_out.is_set()
        finally:
            release.set()
        return await task, loop_remained_responsive

    result, loop_remained_responsive = asyncio.run(run_agent())

    assert result.reward.item() == 1.0
    assert result.info["math_exact"].item() == 1.0
    assert loop_remained_responsive


def _import_helpers():
    try:
        from molt.agents.chat_agent import _extract_prompt_text
    except ImportError as exc:
        pytest.skip(f"chat_agent dependencies not available: {exc}")
    return _extract_prompt_text


def test_extract_prompt_text_uses_last_string_user_turn():
    _extract_prompt_text = _import_helpers()
    prompt = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "first"},
        {"role": "user", "content": "last"},
    ]
    assert _extract_prompt_text(prompt) == "last"


def test_extract_prompt_text_handles_scalar_prompt():
    _extract_prompt_text = _import_helpers()
    assert _extract_prompt_text("plain prompt") == "plain prompt"


def test_extract_prompt_text_extracts_text_from_structured_content():
    _extract_prompt_text = _import_helpers()
    prompt = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello "},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                {"type": "text", "text": "world"},
            ],
        }
    ]
    assert _extract_prompt_text(prompt) == "hello world"


def test_extract_prompt_text_returns_empty_string_when_no_user_turn():
    _extract_prompt_text = _import_helpers()
    assert _extract_prompt_text([{"role": "system", "content": "system only"}]) == ""


def test_extract_prompt_text_follows_last_user_turn_over_earlier_string():
    """The scalar view is the LAST user turn's text, even when an earlier user turn was a
    plain string and the final one carries structured (text + image) content."""
    _extract_prompt_text = _import_helpers()
    prompt = [
        {"role": "user", "content": "earlier"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "final"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            ],
        },
    ]
    assert _extract_prompt_text(prompt) == "final"


def test_runner_prepares_images_without_blocking_event_loop(monkeypatch):
    from molt.agents import chat_agent

    class Agent(chat_agent.ChatAgent):
        async def run(self, ctx):
            return chat_agent.Result(reward=1.0)

    started = threading.Event()
    release = threading.Event()
    timed_out = threading.Event()

    def slow_wire_messages(prompt, images):
        started.set()
        if not release.wait(timeout=1):
            timed_out.set()
        return [{"role": "user", "content": "prompt"}]

    monkeypatch.setattr(chat_agent, "_wire_messages", slow_wire_messages)
    monkeypatch.setattr(chat_agent, "stitch_session", lambda *args: [])
    runner = chat_agent.ChatAgentRunner(Agent)
    runner._state = SimpleNamespace(model_name="policy", open=lambda *args: None, discard=lambda *args: None)
    runner._server_root = "http://localhost"

    async def run_execute():
        task = asyncio.create_task(runner.execute("prompt", "label", SimpleNamespace(), 128, None, None, images=["u"]))
        while not started.is_set():
            await asyncio.sleep(0)
        loop_remained_responsive = not timed_out.is_set()
        release.set()
        return await task, loop_remained_responsive

    result, loop_remained_responsive = asyncio.run(run_execute())

    assert result == []
    assert loop_remained_responsive
