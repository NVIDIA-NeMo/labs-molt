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

"""usage: prepare_eval_mix.py <DAPO train dir> <out dir> [--aime-source <HF id or directory>] [--held-out 256]

Evaluation set with two sources in one dataset: problems held out of the DAPO train set of prepare_dapo.py (its first
rows after a seed-0 shuffle) and AIME 2024 + 2025 (the `test` split of sail/Sanity-Test-R1D-1.5B, one row per prompt).
molt reports the metrics of each `datasource` (math_dapo, aime) separately.

DAPO contains problems of the MATH data set: when the training problems come from MATH, drop the held-out problems
whose text is also a training problem.
"""

import argparse

from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk

parser = argparse.ArgumentParser()
parser.add_argument("dapo_train")
parser.add_argument("out")
parser.add_argument("--aime-source", default="sail/Sanity-Test-R1D-1.5B")
parser.add_argument("--held-out", type=int, default=256)
args = parser.parse_args()

held = load_from_disk(args.dapo_train).shuffle(seed=0).select(range(args.held_out))
seen: set[str] = set()
rows = []
for row in load_dataset(args.aime_source, split="test"):
    key = row["prompt"][0]["content"]
    if key in seen:
        continue
    seen.add(key)
    rows.append(
        {
            "datasource": "aime",
            "prompt": row["prompt"],
            "reward_model": {
                "ground_truth": str(row["reward_model"]["ground_truth"]),
                "style": row["reward_model"].get("style", "rule"),
            },
            "response": [{"role": "assistant", "content": ""}],
        }
    )
mix = concatenate_datasets([held, Dataset.from_list(rows, features=held.features)])
mix.save_to_disk(args.out)
print("EVAL_MIX", len(held), "held-out DAPO problems,", len(rows), "AIME problems ->", args.out)
