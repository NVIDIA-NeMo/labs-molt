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

"""usage: keep_spike_dumps.py <run dir> <gradient-norm threshold>   Deletes saved rollouts of steps at or below the threshold.

Step n trains on dump/rollout_step{n-1}.pt. Only steps logged by the current attempt count, so a rollout written
again after a resume is kept until its own step is logged.
"""

import ast
import os
import re
import sys

run, threshold = sys.argv[1], float(sys.argv[2])
norms: dict[int, float] = {}
for line in open(f"{run}/molt.log", errors="replace"):
    if line.startswith("[rkp] attempt"):
        norms.clear()
        continue
    found = re.search(r"Global step (\d+): (\{.*\})", line)
    if not found:
        continue
    try:
        metrics = ast.literal_eval(found.group(2))
    except (ValueError, SyntaxError):
        continue
    if "actor_grad_norm" in metrics:
        norms[int(found.group(1))] = float(metrics["actor_grad_norm"])
for step, norm in norms.items():
    path = f"{run}/dump/rollout_step{step - 1}.pt"
    if norm <= threshold and os.path.exists(path):
        os.remove(path)
