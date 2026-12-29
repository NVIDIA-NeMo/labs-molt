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

"""Unified chat-format dataset contract: one dataset, two runners.

Locks the invariants of the f193c302 data path — the bug classes these guard
(silent system-turn drop, silent image drop, template double-render) are all
invisible to reward/vllm_kl at run time.
"""

import asyncio
import runpy
import sys
from types import SimpleNamespace

import pytest
from datasets import Dataset
from PIL import Image
from torch.utils.data import DataLoader

from molt import utils
from molt.agents.base import Trajectory
from molt.agents.chat_agent import _extract_prompt_text, _wire_messages
from molt.cli import train_rl_ray
from molt.datasets.prompts_dataset import PromptDataset, preprocess_data
from molt.trainer.fsdp import FsdpStrategy
from molt.trainer.rl_trainer import BaseRLTrainer, GenerateSamplesActor, prepare_datasets
from molt.trainer.rollout import samples_generator
from molt.trainer.rollout.router import AgentRunnerActor

ROW = {
    "prompt": [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "<image>\nWhat is x?"},
    ],
    "answer": "42",
}
TOOLS = [{"type": "function", "function": {"name": "py", "parameters": {}}}]


def _template(chat, tokenize, add_generation_prompt, **kwargs):
    """Stub HF chat template: records tools, renders roles so drops are visible."""
    _template.tools = kwargs.get("tools")
    return "|".join(f"{m['role']}:{m['content']}" for m in chat) + "|gen"


# --------------------------- preprocess_data modes ---------------------------


def test_step_prerender_keeps_system_and_tools():
    prompt, label = preprocess_data(ROW, "prompt", "answer", _template, prerender=True, tools=TOOLS)
    assert prompt.startswith("system:Be brief.|user:")  # system turn rendered, not dropped
    assert label == "42"
    assert _template.tools is TOOLS  # tools reach the template (Hermes preamble)


def test_chat_passthrough_hands_full_messages_unrendered():
    prompt, label = preprocess_data(ROW, "prompt", "answer", _template, prerender=False, tools=TOOLS)
    assert prompt == ROW["prompt"]  # verbatim: system preserved, no template applied
    assert label == "42"


def test_chat_passthrough_wraps_string_rows():
    prompt, _ = preprocess_data({"prompt": "hi", "answer": ""}, "prompt", "answer", _template, prerender=False)
    assert prompt == [{"role": "user", "content": "hi"}]


def test_raw_mode_feeds_strings_verbatim_and_rejects_chat_rows():
    prompt, _ = preprocess_data({"prompt": "pre-rendered", "answer": ""}, "prompt", "answer", None)
    assert prompt == "pre-rendered"
    with pytest.raises(ValueError, match="apply_chat_template"):
        preprocess_data(ROW, "prompt", "answer", None)


# ------------------------------ PromptDataset --------------------------------


class _Tok:
    apply_chat_template = staticmethod(_template)
    image_token = "<image>"  # literal branch: no structured split


def _dataset(rows, prerender, apply_chat_template=True):
    strategy = SimpleNamespace(
        args=SimpleNamespace(
            data=SimpleNamespace(
                input_key="prompt",
                label_key="answer",
                tools_key="tools",
                image_key="images",
                apply_chat_template=apply_chat_template,
            )
        )
    )
    return PromptDataset(rows, _Tok(), strategy, prerender=prerender)


def test_dataset_row_is_five_tuple_and_collate_matches():
    rows = [{**ROW, "tools": TOOLS, "images": ["a.png"]}]
    ds = _dataset(rows, prerender=False)
    item = ds[0]
    assert len(item) == 5  # (datasource, prompt, label, images, tools) — dispatch chain contract
    datasources, prompts, labels, images, tools = ds.collate_fn([item])
    assert datasources == ["default"]
    assert prompts == [ROW["prompt"]] and images == [["a.png"]] and tools == [TOOLS]


# ----------------------------- prepare_datasets ------------------------------


def test_eval_only_builds_the_eval_loader_without_a_training_set(tmp_path):
    Dataset.from_list([{"prompt": "1+1?", "answer": "2"}]).save_to_disk(tmp_path)
    args = SimpleNamespace(
        fsdp=SimpleNamespace(),
        use_ms=False,
        train=SimpleNamespace(agent_path=None),
        data=SimpleNamespace(
            prompt_dataset=None,
            input_key="prompt",
            label_key="answer",
            tools_key=None,
            image_key="images",
            apply_chat_template=False,
            dataloader_num_workers=0,
        ),
        eval=SimpleNamespace(eval_only=True, dataset=str(tmp_path), split="train"),
    )
    prompts_dataloader, eval_dataloader, max_steps = prepare_datasets(FsdpStrategy(args=args), _Tok())
    assert prompts_dataloader is None and max_steps == 0
    assert [prompts for _, prompts, *_ in eval_dataloader] == [["1+1?"]]


# ------------------------------ _wire_messages -------------------------------


def _img():
    return Image.new("RGB", (4, 4), "red")


def test_wire_inlines_images_at_markers_preserving_order():
    out = _wire_messages(ROW["prompt"], [_img()])
    assert out[0] == ROW["prompt"][0]  # system untouched
    parts = out[1]["content"]
    assert [p["type"] for p in parts] == ["image_url", "text"]
    assert parts[0]["image_url"]["url"].startswith("data:image/png;base64,")
    assert parts[1]["text"] == "\nWhat is x?"


def test_wire_keeps_excess_markers_so_mismatch_fails_loudly():
    out = _wire_messages([{"role": "user", "content": "a<image>b<image>c"}], [_img()])
    parts = out[1 - 1]["content"]
    rebuilt = "".join("<image>" if p["type"] == "image_url" else p["text"] for p in parts)
    assert rebuilt == "a<image>b<image>c"  # nothing silently vanishes
    assert sum(p["type"] == "image_url" for p in parts) == 1


def test_wire_without_images_or_markers_is_identity():
    row = [{"role": "user", "content": "plain"}]
    assert _wire_messages(row, None) == row
    assert _wire_messages(row, [_img()]) == row  # no marker -> images stay on ctx.images
    assert _wire_messages("bare string", None) == [{"role": "user", "content": "bare string"}]


# ---------------------------- eval metrics mapping ----------------------------


@pytest.fixture
def run_eval(monkeypatch):
    """Run the dataset, dispatch, runner and eval path with a fake agent and local Ray transport."""
    gather = getattr(samples_generator._gather_group, "_function", samples_generator._gather_group)
    monkeypatch.setattr(samples_generator, "_gather_group", SimpleNamespace(remote=gather))
    ray = samples_generator.ray
    monkeypatch.setattr(ray, "get", lambda ref: ref)
    monkeypatch.setattr(ray, "put", lambda value: value)
    # Complete the last dispatched group first to exercise attribution out of input order.
    monkeypatch.setattr(ray, "wait", lambda refs, **_: (refs[-1:], refs[:-1]))

    def evaluate(rows, episodes_by_label, *, chat=False, n_samples=1):
        episodes_by_label = {label: iter(episodes) for label, episodes in episodes_by_label.items()}

        async def execute(prompt, label, images, **_):
            reward, segments = next(episodes_by_label[label])
            trajectories = [
                Trajectory(
                    prompt=_extract_prompt_text(prompt) if chat else prompt,
                    label=label,
                    images=images,
                    observation_text="",
                    observation_tokens=[10, 11, 12],
                    action_ranges=[(1, 3 if reward else 2)],
                    reward=reward,
                    truncated=not reward,
                    extra_logs={"datasource": 2.0},
                )
                for _ in range(segments)
            ]
            return trajectories if chat else trajectories[0]

        runner = object.__new__(AgentRunnerActor.__ray_actor_class__)
        runner._runner = SimpleNamespace(execute=execute)
        runner._tokenizer = runner._client = None
        runner._media_ids = set()

        def run_group(*args, **kwargs):
            results = asyncio.run(runner.run_group(*args, **kwargs))
            for sample, drop_reason in results:
                assert drop_reason is None
                assert sample.info["datasource"].item() == 2.0
            return results

        handle = SimpleNamespace(run_group=SimpleNamespace(remote=run_group))

        dataset = _dataset(rows, prerender=not chat, apply_chat_template=chat)
        loader = DataLoader(dataset, batch_size=1, collate_fn=dataset.collate_fn)
        args = SimpleNamespace(
            eval=SimpleNamespace(
                batch_size=2, n_samples_per_prompt=n_samples, temperature=None, top_p=None, max_new_tokens=None
            ),
            rollout=SimpleNamespace(n_samples_per_prompt=n_samples),
        )
        actor = object.__new__(GenerateSamplesActor.__ray_actor_class__)
        actor.args, actor.eval_dataloader = args, loader
        actor.generate_kwargs = {}
        actor.samples_generator = samples_generator.SamplesGenerator(
            SimpleNamespace(args=args), None, loader, None, [handle]
        )
        return actor.run_eval_only()

    return evaluate


@pytest.mark.parametrize(
    ("metric_key", "restored_key", "selected_key", "selected_value"),
    [
        ("", None, "eval_source_a_pass1", 1.0),
        ("eval_source_b_pass1", None, "eval_source_b_pass1", 0.0),
        ("", "eval_unknown_pass1", "eval_source_a_pass1", 1.0),
        ("eval_source_b_pass1", "eval_unknown_pass1", "eval_source_b_pass1", 0.0),
        ("", "eval_source_b_pass1", "eval_source_b_pass1", 0.0),
    ],
    ids=["automatic", "explicit", "resume-automatic", "resume-explicit", "resume-existing-key"],
)
def test_eval_keeps_identical_text_prompts_from_both_sources(
    run_eval, monkeypatch, metric_key, restored_key, selected_key, selected_value
):
    rows = [
        {"datasource": "source_a", "prompt": "What is x?", "answer": "1"},
        {"datasource": "source_b", "prompt": "What is x?", "answer": "0"},
    ]
    metrics = run_eval(rows, {"1": [(1.0, 1)], "0": [(0.0, 1)]})
    assert metrics == {
        "eval_source_a_pass1": 1.0,
        "eval_source_a_response_length_mean": 2.0,
        "eval_source_a_truncated_rate": 0.0,
        "eval_source_b_pass1": 0.0,
        "eval_source_b_response_length_mean": 1.0,
        "eval_source_b_truncated_rate": 1.0,
        "eval_response_length_mean": 1.5,
        "eval_truncated_rate": 0.5,
        "eval_num_samples": 2.0,
    }

    saved = []

    def select_checkpoint(args):
        trainer = BaseRLTrainer(SimpleNamespace(args=args), None, None, None, None)
        trainer._save_checkpoint = lambda tag, state, value, key: saved.append((tag, value, key))
        if restored_key:
            trainer.restore_checkpoint_states({"best_eval_metric_key": restored_key, "best_eval_metric_value": 1.0})
        other_metrics = {key: value for key, value in metrics.items() if key != selected_key}
        if restored_key == selected_key:
            trainer.save_best_checkpoint(other_metrics, global_step=2)
        trainer.save_best_checkpoint(metrics, global_step=3)
        assert trainer.best_eval_metric_key == selected_key
        # A temporary drop can leave the selected source without any scored rollouts.
        trainer.save_best_checkpoint(other_metrics, global_step=4)
        raise SystemExit(0)

    cli = train_rl_ray.__file__
    rollout_flags = ["--actor.model_name_or_path=unused", "--vllm.num_engines=1", "--train.agent_path=unused"]
    metric_flag = ["--ckpt.best_metric_key", metric_key] if metric_key else []
    monkeypatch.setattr(sys, "argv", [cli, *rollout_flags, *metric_flag])
    monkeypatch.setattr(samples_generator.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(utils, "get_strategy", select_checkpoint)
    with pytest.raises(SystemExit, match="^0$"):
        runpy.run_path(cli, run_name="__main__")

    assert saved == ([] if restored_key == selected_key else [("best_global_step3", selected_value, selected_key)])


@pytest.mark.parametrize("reset", [False, True], ids=["preserve-score", "reset-score"])
def test_resume_same_source_metric_after_attribution_fix(run_eval, monkeypatch, reset):
    rows = [
        {"datasource": source, "prompt": "What is x?", "answer": source}
        for source in ("source_a", "source_b")
        for _ in range(5)
    ]
    metrics = run_eval(rows, {"source_a": [(1.0, 1)] * 5, "source_b": [(1.0, 1)] * 2 + [(0.0, 1)] * 3})
    metric_key = "eval_source_b_pass1"
    assert metrics[metric_key] == 0.4
    state = {
        "best_eval_metric_key": metric_key,
        "best_eval_metric_value": 0.5,  # The old lookup combined source_a's 1.0 with source_b's 0.0.
        "kl_coef": 0.2,
    }
    saved = []

    def select_checkpoint(args):
        trainer = BaseRLTrainer(SimpleNamespace(args=args), None, None, None, None)
        trainer._save_checkpoint = lambda tag, state, value, key: saved.append((tag, value, key))
        trainer.restore_checkpoint_states(state)
        assert trainer.kl_ctl.value == 0.2
        trainer.save_best_checkpoint(metrics, global_step=3)
        raise SystemExit(0)

    cli = train_rl_ray.__file__
    flags = [
        "--actor.model_name_or_path=unused",
        "--vllm.num_engines=1",
        "--train.agent_path=unused",
        "--algo.kl.target=0.01",
        "--ckpt.load_enable",
    ]
    if reset:
        flags.append("--ckpt.reset_best_metric")
    monkeypatch.setattr(sys, "argv", [cli, *flags])
    monkeypatch.setattr(samples_generator.ray, "is_initialized", lambda: True)
    monkeypatch.setattr(utils, "get_strategy", select_checkpoint)
    with pytest.raises(SystemExit, match="^0$"):
        runpy.run_path(cli, run_name="__main__")

    assert saved == ([("best_global_step3", 0.4, metric_key)] if reset else [])


@pytest.mark.parametrize(
    "content",
    [
        "What is x?",
        [
            {"type": "text", "text": "What is x?"},
            {"type": "image_url", "image_url": {"url": "https://example.invalid/diagram.png"}},
        ],
    ],
    ids=["chat-text", "chat-image"],
)
def test_eval_keeps_geo3k_source_and_counts_each_rollout_once(run_eval, content):
    rows = [
        {
            "datasource": "geo3k_imgurl_processed",
            "prompt": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": content}],
            "answer": "42",
        }
    ]
    # The failing rollout has three segments and the passing one has one.
    metrics = run_eval(rows, {"42": [(0.0, 3), (1.0, 1)]}, chat=True, n_samples=2)
    assert metrics == {
        "eval_geo3k_imgurl_processed_pass1": 0.5,
        "eval_geo3k_imgurl_processed_pass2": 1.0,
        "eval_geo3k_imgurl_processed_response_length_mean": 1.25,
        "eval_geo3k_imgurl_processed_truncated_rate": 0.75,
        "eval_response_length_mean": 1.25,
        "eval_truncated_rate": 0.75,
        "eval_num_samples": 2.0,
    }


def test_eval_metrics_are_empty_without_prompts(run_eval):
    assert run_eval([], {}) == {}
