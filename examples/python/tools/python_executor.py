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

"""Sandboxed Python executor used as a model-callable tool during RL rollouts.

The model emits `<tool_call>` payloads like

    <tool_call><function=python_executor>
    <parameter=code>
    import sympy as sp
    x = sp.symbols('x'); print(sp.solve(x**2 - 4, x))
    </parameter>
    </function></tool_call>

and we run the `code` string in a subprocess with a hard wall-clock timeout
plus a memory cap so a runaway tool call cannot wedge the rollout. Stdout
(and stderr on error) is truncated to a small budget and returned as the
tool's response — the model uses it to continue reasoning.

Security: we run with `-I` (isolated mode, no user site / env), drop access
to disk / network via os.chroot is *not* feasible from userland, so we rely
on the timeout + mem-cap + subprocess isolation. Each call runs in a throwaway
temp directory (its cwd) that is deleted afterwards, so a snippet that writes
files (e.g. `open('x_value.txt', 'w')`) cannot pollute the rollout actor's
working directory. Acceptable for an on-cluster rollout actor; do NOT expose
this endpoint over the internet.
"""

from __future__ import annotations

import codecs
import io
import os
import selectors
import signal
import subprocess
import tempfile
import time

# How long we let a single tool call run before SIGKILL.
DEFAULT_TIMEOUT_SECONDS = float(os.environ.get("PYTHON_EXECUTOR_TIMEOUT", "10"))
# Per-call soft cap on resident memory (bytes). The hard cap is +50%.
DEFAULT_MEM_LIMIT_BYTES = int(os.environ.get("PYTHON_EXECUTOR_MEM_BYTES", str(1024 * 1024 * 1024)))
# Per-stream output retained for the next prompt. Additional output is drained
# without buffering it in the rollout actor. The truncation notice is additional,
# so very small values can return a response longer than this limit.
DEFAULT_OUTPUT_CHARS = int(os.environ.get("PYTHON_EXECUTOR_OUTPUT_CHARS", "2048"))

# Set the memory cap inside the fresh interpreter: preexec_fn is unsafe because tool calls launch
# from worker threads. Only preload cheap `math`; the model imports sympy/numpy itself when needed.
_PREAMBLE = f"""import math
import resource
try:
    resource.setrlimit(resource.RLIMIT_AS, ({DEFAULT_MEM_LIMIT_BYTES}, {int(DEFAULT_MEM_LIMIT_BYTES * 1.5)}))
except (ValueError, OSError):
    pass
"""


def run_python(
    code: str,
    *,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    output_chars: int = DEFAULT_OUTPUT_CHARS,
) -> str:
    """Run `code` and return the captured stdout/stderr.

    Returns a single string. On timeout / non-zero exit, the error is included
    in the returned string so the model sees what went wrong. Never raises.
    """
    if not isinstance(code, str) or not code.strip():
        return "Error: empty code argument."
    script = f"{_PREAMBLE}\n{code}\n"
    try:
        # Run in a throwaway working directory so files the snippet writes land
        # in temp and are removed on exit, instead of polluting the actor's cwd.
        with tempfile.TemporaryDirectory(prefix="py_executor_") as workdir:
            proc = subprocess.Popen(
                ["python3", "-I", "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                errors="replace",
                cwd=workdir,
                start_new_session=True,
            )
            try:
                decoder = codecs.getincrementaldecoder(proc.stdout.encoding)
                streams = {
                    stream: {
                        "decoder": io.IncrementalNewlineDecoder(decoder(errors=stream.errors), translate=True),
                        "text": "",
                        "total": 0,
                    }
                    for stream in (proc.stdout, proc.stderr)
                }
                deadline = time.monotonic() + timeout_seconds
                with selectors.DefaultSelector() as selector:
                    for stream in streams:
                        selector.register(stream, selectors.EVENT_READ)
                    while selector.get_map():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(proc.args, timeout_seconds)
                        events = selector.select(remaining)
                        if not events:
                            raise subprocess.TimeoutExpired(proc.args, timeout_seconds)
                        for key, _ in events:
                            stream = key.fileobj
                            chunk = os.read(stream.fileno(), 64 * 1024)
                            state = streams[stream]
                            text = state["decoder"].decode(chunk, final=not chunk)
                            state["total"] += len(text)
                            if stream is proc.stderr:  # a traceback names the error at its end
                                text = state["text"] + text
                                state["text"] = text[max(0, len(text) - output_chars) :]
                            else:
                                state["text"] += text[: max(0, output_chars - len(state["text"]))]
                            if not chunk:
                                selector.unregister(stream)
                                stream.close()
                # EOF can precede interpreter exit. Reaping stays under the original
                # deadline, while a final poll avoids losing an exit-boundary race.
                try:
                    proc.wait(timeout=max(0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    if proc.poll() is None:
                        raise
            except subprocess.TimeoutExpired:
                # Kill descendants that remain in the interpreter's process group.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                # Escaped descendants can retain these pipes. Close them and bound
                # reaping so cleanup cannot extend the tool timeout indefinitely.
                proc.stdout.close()
                proc.stderr.close()
                try:
                    proc.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
                return f"Error: execution timed out after {timeout_seconds:.1f}s."
    except Exception as exc:  # pragma: no cover - defensive
        return f"Error: failed to launch interpreter ({type(exc).__name__}: {exc})."
    for stream, state in streams.items():
        text = state["text"]
        if state["total"] > output_chars:
            kept = max(0, output_chars - 64)
            cut = state["total"] - kept
            if stream is proc.stderr:
                text = f"... [{cut} earlier chars truncated]\n{text[len(text) - kept :]}"
            else:
                text = f"{text[:kept]}\n... [{cut} more chars truncated]"
        state["text"] = text
    stdout = streams[proc.stdout]["text"]
    stderr = streams[proc.stderr]["text"]
    if proc.returncode != 0:
        return f"Exit code {proc.returncode}.\nstdout:\n{stdout}\nstderr:\n{stderr}".strip()
    if not stdout and stderr:
        return f"(no stdout)\nstderr:\n{stderr}"
    return stdout if stdout else "(no output)"


class PythonExecutor:
    """Sandboxed Python interpreter the model can call for math/geometry math."""

    schema = {
        "type": "function",
        "function": {
            "name": "python_executor",
            "description": (
                "Run a Python snippet in a sandbox for math/geometry calculations. "
                "Returns captured stdout (capped). `math` is preloaded; import sympy/numpy "
                "yourself if needed. Use print() to read intermediate values. "
                "Call as many times as needed to verify reasoning steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python source. Use print() for any value you want to read.",
                    },
                },
                "required": ["code"],
            },
        },
    }

    @classmethod
    def execute(cls, arguments):
        code = str((arguments or {}).get("code", "")).strip()
        if not code:
            return "Error: empty `code` argument."
        return run_python(code)


TOOL = PythonExecutor
