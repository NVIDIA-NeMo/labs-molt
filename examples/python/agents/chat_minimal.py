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

"""Hello-world chat agent — single turn, boxed-answer grading.

Models the rollout as a true black box: hand `ctx.base_url` + `ctx.api_key`
+ the prompt to any stock OpenAI client (or a remote harness like
opencode / claude code) and the server captures the token trace for RL.
No `extra_body`, no `logprobs=True`, no `session_id` plumbing in agent
code. Useful as a starting template for tool-using chat agents
(OSWorld, AgentScope, etc.).
"""

from __future__ import annotations

import asyncio
import importlib.util
from numbers import Number
from pathlib import Path

import torch
from openai import AsyncOpenAI

from molt.agents import ChatAgent, ChatAgentRunner, ChatContext, Result

_GRADER_SPEC = importlib.util.spec_from_file_location(
    "math_grader",
    Path(__file__).resolve().parent.parent / "utils" / "math_grader.py",
)
_GRADER = importlib.util.module_from_spec(_GRADER_SPEC)
_GRADER_SPEC.loader.exec_module(_GRADER)


class MathAgent(ChatAgent):
    async def run(self, ctx: ChatContext) -> Result:
        client = AsyncOpenAI(base_url=ctx.base_url, api_key=ctx.api_key)
        resp = await client.chat.completions.create(
            model=ctx.model_name,
            messages=list(ctx.messages),  # the dataset row, ready to send
            max_tokens=ctx.sampling_params.max_tokens,
            temperature=ctx.sampling_params.temperature,
        )
        text = resp.choices[0].message.content or ""
        label = ctx.label
        if not isinstance(label, Number) or isinstance(label, bool):
            label = label or ""
        graded = await asyncio.to_thread(_GRADER.score_response, text, "", label)
        reward = torch.tensor(float(graded.get("reward", 0.0)), dtype=torch.float32)
        return Result(reward=reward, info={"math_exact": reward})


class AgentRunner(ChatAgentRunner):
    def __init__(self):
        super().__init__(MathAgent)
