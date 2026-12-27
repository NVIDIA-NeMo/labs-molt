# `molt.agents`

> Generated from `molt/agents/` by `docs/guide/build_reference.py`. Edit the source, then rerun the script.

```text
Molt agents — Gymnasium-aligned public surface.

User writes ONE of:
  - `class MyEnv(Env)`         with async step() / reset() returning `Result`
  - `class MyAgent(ChatAgent)`  with async run(ctx) returning `Result`

User binds it via a Runner subclass and exports as `AgentRunner`:
  - `class AgentRunner(StepEnvRunner): super().__init__(MyEnv)`
  - `class AgentRunner(ChatAgentRunner): super().__init__(MyAgent)`

For the chat-agent path, build your own client from the session URL — either
`openai.AsyncOpenAI(base_url=ctx.base_url)` or
`anthropic.AsyncAnthropic(base_url=ctx.session_url)`. We don't wrap the SDKs —
use whichever directly; the server speaks both wires against the same engine.
```

## `Result`

`class Result` in `molt/agents/base.py`

| Field | Type | Default | Note |
|---|---|---|---|
| `reward` | `float \| torch.Tensor` | `0.0` | Env.step: added to the episode's reward; ChatAgent.run: the reward |
| `observation` | `str` | `''` | Env.step only: next-turn text, appended as is (must carry the turn markup) |
| `terminated` | `bool` | `True` | episode finished naturally (Env.step: False asks for another turn) |
| `truncated` | `bool` | `False` | cut off externally (max turns etc.) |
| `info` | `dict` | `field(default_factory=dict)` | numbers are logged as metrics, strings stay on the sample |
| `score` | `float \| torch.Tensor \| None` | `None` | defaults to reward at trainer boundary |
| `images` | `list \| None` | `None` | Env.step: the observation's images; ChatAgent.run: replaces the dataset images |
| `sampling_params` | `object` | `None` | Env.step only: sampling params for the turns that follow |

## `Trajectory`

`class Trajectory` in `molt/agents/base.py`

| Field | Type | Default | Note |
|---|---|---|---|
| `prompt` | `str` |  | the dataset prompt (chat agents: the text of its last user turn) |
| `label` | `str` |  | the dataset label |
| `images` | `object` |  | the dataset row's image references |
| `observation_text` | `str` |  | step runner: the text so far (prompt, actions, feedback), as Env.step receives it |
| `observation_tokens` | `list` |  | every token so far: the prompt, each action and each feedback, in order |
| `mm_train_inputs` | `object` | `None` | the processor's image tensors (pixel_values, ...) for the training forward |
| `pil_images` | `list` | `field(default_factory=list)` | the loaded images, sent to vLLM with every generation |
| `image_budget` | `int` | `0` | extra tokens vLLM injects when it re-expands the multimodal placeholder ids |
| `action_ranges` | `list` | `field(default_factory=list)` | (start, end) in observation_tokens of each generated turn |
| `off_policy_action_lens` | `list` | `field(default_factory=list)` | per action: leading tokens kept out of the loss |
| `weight_versions` | `list` | `field(default_factory=list)` | the weight version of each span of each reply, oldest first |
| `rollout_log_probs` | `list \| None` | `None` | the sampler's log-prob per token; 0.0 outside the action ranges |
| `rollout_top_logprobs` | `list \| None` | `None` | score centering: the sampler's top-k per generated token |
| `routed_experts` | `list \| None` | `None` | the rollout's MoE expert ids per token; None when capture is off |
| `reward` | `float` | `0.0` | the episode's reward: the sum of the Env.step rewards, or ChatAgent.run's |
| `scores` | `float` | `0.0` | Result.score of the last step, or its reward when the agent set none |
| `truncated` | `bool` | `False` | a turn hit its token limit, the context ran out, or the agent cut the episode |
| `extra_logs` | `dict` | `field(default_factory=dict)` | Result.info of the last step |
| `group_id` | `str \| None` | `None` | one per prompt group (N rollouts); GRPO baseline averaging |
| `rollout_id` | `str \| None` | `None` | one per rollout; its segments share it, so its reward counts once |

### `Trajectory.append_action`

```python
def append_action(self, action_tokens, action_logprobs=None, off_policy_len=0, action_top_logprobs=None)
```

### `Trajectory.append_feedback`

```python
def append_feedback(self, action_text: str, feedback_text: str, feedback_tokens)
```

### `Trajectory.absorb_routing`

```python
def absorb_routing(self, request_output)
```

```text
Place this turn's rollout MoE routing onto ``routed_experts`` (R3).

The rollout engine returns the per-token expert ids for the tokens it processed,
indexed from absolute position 0: all of them on the completion, or the generated
tokens' there and the prompt's on the request, which are then concatenated.
We lay it down first-writer-wins so each token keeps the routing from the turn
that first produced it, leaving positions the engine gave no routing for as None
(a sentinel downstream, so the training forward routes them naturally). No-op when
capture is off. Call AFTER :meth:`append_action` so the generated positions exist.
```

## `Env`

`class Env(ABC)` in `molt/agents/base.py`

### `Env.reset`

```python
async def reset(self, state: dict, **kwargs) -> dict
```

```text
Optional per-episode setup; override to rewrite the initial observation.

Args:
    state: ``{"observation": <prompt str>, "label": <ground truth>}``.

Returns:
    The (possibly modified) state dict; ``state["observation"]`` becomes
    the first model input. Default is an identity passthrough.
```

### `Env.step`

```python
async def step(self, state: dict, **kwargs) -> Result
```

```text
Score one model turn and optionally produce next-turn feedback.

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
```

### `Env.close`

```python
async def close(self)
```

```text
Optional per-episode teardown. StepEnvRunner calls this on every exit
path (episode end, context exhaustion, exception) — override to release
OS resources such as subprocesses or VMs. Default: no-op.

Contract: close() may run before reset() has succeeded (an aborted episode),
so it must tolerate partially-initialized state.
```

## `Runner`

`class Runner(ABC)` in `molt/agents/base.py`

### `Runner.execute`

```python
async def execute(self, prompt: str, label: Any, sampling_params, max_length: int, hf_tokenizer, llm_engine, images=None, tools=None) -> Trajectory | list[Trajectory]
```

## `StepEnvRunner`

`class StepEnvRunner(Runner)` in `molt/agents/base.py`

### `StepEnvRunner.execute`

```python
async def execute(self, prompt, label, sampling_params, max_length, hf_tokenizer, llm_engine, images=None, tools=None)
```

## `ChatContext`

`class ChatContext` in `molt/agents/chat_agent.py`

| Field | Type | Default | Note |
|---|---|---|---|
| `messages` | `list` |  |  |
| `tools` | `list \| None` |  |  |
| `prompt` | `str` |  | the last user turn's text — a scalar view of the task (grading/logging) |
| `label` | `Any` |  |  |
| `images` | `list \| None` |  |  |
| `base_url` | `str` |  |  |
| `session_url` | `str` |  |  |
| `model_name` | `str` |  |  |
| `api_key` | `str` |  | always "EMPTY" — session lives in base_url, not auth |
| `session_id` | `str` |  | raw id; rarely needed once base_url carries it |
| `sampling_params` | `Any` |  |  |
| `max_length` | `int` |  |  |

## `ChatAgent`

`class ChatAgent(ABC)` in `molt/agents/chat_agent.py`

### `ChatAgent.run`

```python
async def run(self, ctx: ChatContext) -> Result
```

```text
Run one episode against an OpenAI-compatible endpoint and score it.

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
```

## `ChatAgentRunner`

`class ChatAgentRunner(Runner)` in `molt/agents/chat_agent.py`

### `ChatAgentRunner.execute`

```python
async def execute(self, prompt, label, sampling_params, max_length, hf_tokenizer, llm_engine, images=None, tools=None)
```
