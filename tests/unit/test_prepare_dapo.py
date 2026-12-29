# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path

import pytest
from datasets import Dataset, load_from_disk


@pytest.mark.parametrize("prefix", [[], [{"role": "system", "content": "Be brief."}]], ids=["user", "shared-system"])
def test_prepare_dapo_deduplicates_prompts(monkeypatch, tmp_path, prefix):
    script = Path(__file__).parents[2] / "examples" / "python" / "utils" / "prepare_dapo.py"
    spec = importlib.util.spec_from_file_location("prepare_dapo", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rows = [
        {
            "data_source": "math",
            "prompt": [*prefix, {"role": "user", "content": prompt}],
            "reward_model": {"ground_truth": answer, "style": "rule"},
        }
        for prompt, answer in [("one", "1"), ("two", "2"), ("one", "ignored")]
    ]
    monkeypatch.setattr(module, "load_dataset", lambda *args, **kwargs: Dataset.from_list(rows))
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--out-dir", str(tmp_path), "--num-proc", "0"],
    )

    module.main()

    for split in ("train", "eval"):
        ds = load_from_disk(tmp_path / split)
        assert list(ds["prompt"]) == [rows[0]["prompt"], rows[1]["prompt"]]
        assert [row["reward_model"]["ground_truth"] for row in ds] == ["1", "2"]
