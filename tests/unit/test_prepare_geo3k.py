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

import runpy
import sys
from pathlib import Path

from datasets import Dataset, load_from_disk
from PIL import Image


def test_geo3k_excludes_only_matching_eval_questions_and_diagrams(tmp_path, monkeypatch):
    script = Path(__file__).parents[2] / "examples/python/utils/prepare_geo3k.py"
    source = tmp_path / "source"
    source.mkdir()
    for color in ("red", "green", "blue"):
        Image.new("RGB", (2, 2), color).save(tmp_path / f"{color}.png")

    # The same question can refer to different diagrams, and vice versa.
    for split, rows in {
        "train": [("Find x.", "red", "1"), ("Find x.", "green", "2"), ("Find y.", "red", "3")],
        "test": [("Find x.", "red", "1"), ("Find x.", "blue", "4")],
    }.items():
        Dataset.from_list(
            [
                {"problem": f"<image>{question}", "images": [(tmp_path / f"{color}.png").as_uri()], "answer": answer}
                for question, color, answer in rows
            ]
        ).to_parquet(source / f"{split}.parquet")

    monkeypatch.setattr(
        sys, "argv", [str(script), "--source", str(source), "--out-dir", str(tmp_path), "--num-proc", "0"]
    )
    runpy.run_path(str(script), run_name="__main__")

    train = load_from_disk(tmp_path / "train")
    evaluation = load_from_disk(tmp_path / "eval")
    assert [row["reward_model"]["ground_truth"] for row in train] == ["2", "3"]
    assert [row["reward_model"]["ground_truth"] for row in evaluation] == ["1", "4"]
