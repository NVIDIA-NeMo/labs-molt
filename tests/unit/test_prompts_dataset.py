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

from queue import SimpleQueue
from types import SimpleNamespace

import pytest
from datasets import Dataset
from PIL import Image

from molt.agents.chat_agent import _wire_messages
from molt.datasets.prompts_dataset import PromptDataset, preprocess_data
from molt.trainer.fsdp import FsdpStrategy
from molt.trainer.rl_trainer import BaseRLTrainer, GenerateSamplesActor, compute_eval_metrics, prepare_datasets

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


def _dataset(rows, prerender):
    strategy = SimpleNamespace(
        args=SimpleNamespace(
            data=SimpleNamespace(
                input_key="prompt", label_key="answer", tools_key="tools", image_key="images", apply_chat_template=True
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


class _LoaderReader:
    """A SamplesGenerator that only reads the episode's prompts, and the loader state after the third."""

    prompts_drained = True

    def __init__(self, loader):
        self.loader, self.episodes, self.states = loader, [], []

    def generate_samples(self):
        self.episodes.append([])
        for i, (_, prompts, *_) in enumerate(self.loader):
            self.episodes[-1] += prompts
            if i == 2:
                self.states.append(self.loader.state_dict())
        return [], {}, 0, True


def _prompt_orders(path, seed, episode=0, loader_state=None):
    """GenerateSamplesActor.fit from ``episode`` to the third one: the prompts each episode dispatched."""
    args = SimpleNamespace(
        fsdp=SimpleNamespace(),
        use_ms=False,
        train=SimpleNamespace(
            agent_path=None,
            seed=seed,
            num_episodes=3,
            max_epochs=1,
            batch_size=1,
            force_on_policy=False,
            rollout_replay_dir=None,
            rollout_dump_dir=None,
        ),
        rollout=SimpleNamespace(n_samples_per_prompt=1),
        data=SimpleNamespace(
            prompt_dataset=str(path),
            prompt_probs=None,
            prompt_split="train",
            max_samples=100,
            input_key="prompt",
            label_key="answer",
            tools_key=None,
            image_key="images",
            apply_chat_template=False,
            dataloader_num_workers=0,
        ),
        eval=SimpleNamespace(eval_only=False, dataset=None, steps=float("inf")),
    )
    cls = getattr(GenerateSamplesActor, "__ray_actor_class__", GenerateSamplesActor)
    actor = cls.__new__(cls)
    actor.args, actor.generate_kwargs, actor._partial_rollout = args, {}, True
    actor.prompts_dataloader, actor.eval_dataloader, _ = prepare_datasets(FsdpStrategy(seed=seed, args=args), _Tok())
    actor.prompts_dataloader.load_state_dict(loader_state or {})
    actor.samples_generator = _LoaderReader(actor.prompts_dataloader)
    actor.rollout_slots, actor.rollout_queue = SimpleQueue(), SimpleQueue()
    actor.rollout_slots.put(0)  # fit gives it back after every call that returns no sample
    actor.fit(episode, total_consumed_prompts=0)
    return actor.samples_generator


def test_train_seed_fixes_the_prompt_order_of_every_episode(tmp_path):
    prompts = [f"q{i}" for i in range(20)]
    Dataset.from_list([{"prompt": p, "answer": ""} for p in prompts]).save_to_disk(tmp_path)
    run = _prompt_orders(tmp_path, seed=42)
    first, second, third = run.episodes
    assert sorted(first) == sorted(second) == sorted(third) == sorted(prompts)
    assert first != second != third != first
    assert _prompt_orders(tmp_path, seed=42).episodes == run.episodes
    assert _prompt_orders(tmp_path, seed=7).episodes[0] != first
    # A resume at the second episode, and one after its third prompt, go on as the run would have.
    assert _prompt_orders(tmp_path, seed=42, episode=1).episodes == [second, third]
    resumed = _prompt_orders(tmp_path, seed=42, episode=1, loader_state=run.states[1])
    assert resumed.episodes == [second[3:], third]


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


def test_eval_metrics_maps_chat_list_prompts_to_datasource():
    # chat eval dataloader yields messages lists; samples carry the last user text
    eval_dataloader = [(["geo3k"], [ROW["prompt"]], ["42"], [None], [None])]
    sample = SimpleNamespace(
        prompts=["<image>\nWhat is x?"],
        group_ids=["g1"],
        rewards=[1.0],
        response_length=[7],
        truncated=[False],
    )
    metrics = compute_eval_metrics(eval_dataloader, [sample], n_samples_per_prompt=1)
    assert metrics["eval_geo3k_pass1"] == 1.0  # datasource resolved via the last user turn text


def test_eval_metrics_counts_each_episode_once_across_turn_segments():
    # Multi-turn flatten emits one sample per trajectory segment, all repeating the
    # episode reward. A failing episode runs to the step cap (many segments) while a
    # successful one stops early, so segment-averaging would read (0+0+0+1)/4 = 0.25
    # here. Deduping by rollout_id must read the true episode mean (0+1)/2 = 0.5.
    eval_dataloader = [(["geo3k"], [ROW["prompt"]], ["42"], [None], [None])]
    seg = lambda rid, reward: SimpleNamespace(  # noqa: E731
        prompts=["<image>\nWhat is x?"],
        group_ids=["g1"],
        rollout_ids=[rid],
        rewards=[reward],
        response_length=[7],
        truncated=[False],
    )
    samples = [seg("fail", 0.0), seg("fail", 0.0), seg("fail", 0.0), seg("ok", 1.0)]
    metrics = compute_eval_metrics(eval_dataloader, samples, n_samples_per_prompt=2)
    assert metrics["eval_geo3k_pass1"] == 0.5  # episode mean, not turn-weighted
    assert metrics["eval_geo3k_pass2"] == 1.0
    assert metrics["eval_num_samples"] == 2.0
    assert metrics["eval_dropped_rate"] == 0.0


def test_eval_that_lost_most_rollouts_does_not_become_the_best_checkpoint():
    eval_dataloader = [(["math"] * 2, [f"q{i}", f"q{i + 1}"], ["1"] * 2, [None] * 2, [None] * 2) for i in (0, 2)]

    def evaluate(rewards):
        """Rewards of the rollouts that came back, two per prompt; None is a dropped one."""
        samples = [
            SimpleNamespace(
                prompts=[f"q{i // 2}"],
                group_ids=[f"g{i // 2}"],
                rollout_ids=[f"r{i}"],
                rewards=[reward],
                response_length=[7],
                truncated=[False],
            )
            for i, reward in enumerate(rewards)
            if reward is not None
        ]
        return compute_eval_metrics(eval_dataloader, samples, n_samples_per_prompt=2)

    broken = evaluate([1.0, 1.0, None, None, None, None, None, None])
    healthy = evaluate([1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    assert (broken["eval_math_pass1"], broken["eval_dropped_rate"]) == (1.0, 0.75)
    assert (healthy["eval_math_pass1"], healthy["eval_dropped_rate"]) == (0.625, 0.0)

    trainer = BaseRLTrainer.__new__(BaseRLTrainer)
    trainer.best_eval_metric_key, trainer.best_eval_metric_value = "", float("-inf")
    saved = []
    trainer._save_checkpoint = lambda tag, states, value, key: saved.append((tag, value))
    trainer.save_best_checkpoint(broken, 10)
    trainer.save_best_checkpoint(healthy, 20)
    assert saved == [("best_global_step10", 0.25), ("best_global_step20", 0.625)]
