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

"""usage: build_repeated_dataset.py <source dataset dir> <output dir> <rows> [seed]

Training set with exactly <rows> prompts for a run of <rows>/batch optimizer steps in one pass, so the learning-rate
schedule ends on the last step. Every source problem appears once; the rest is filled with further passes over the
source in a new random order, so no problem appears more than one time above any other.
"""

import json
import random
import sys
from collections import Counter

from datasets import load_from_disk

src, out, rows = sys.argv[1], sys.argv[2], int(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
data = load_from_disk(src)
rng = random.Random(seed)
indices: list[int] = []
while len(indices) < rows:
    order = list(range(len(data)))
    rng.shuffle(order)
    indices.extend(order[: rows - len(indices)])
data.select(indices).flatten_indices().save_to_disk(out)
built = load_from_disk(out)
repeats = Counter(Counter(indices).values())
info = {
    "source": src,
    "source_rows": len(data),
    "rows": len(built),
    "seed": seed,
    "problems_by_times_used": dict(sorted(repeats.items())),
    "first_row_matches_source": built[0]["prompt"] == data[indices[0]]["prompt"],
    "last_row_matches_source": built[rows - 1]["prompt"] == data[indices[-1]]["prompt"],
}
with open(f"{out}/build_info.json", "w") as f:
    json.dump(info, f, indent=1)
print("BUILD", json.dumps(info))
