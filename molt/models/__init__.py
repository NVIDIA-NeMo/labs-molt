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

"""Model wrappers and loss functions used by Molt trainers."""

from .actor import Actor
from .critic import Critic
from .fipo import FIPOConfig, compute_discounted_future_kl, compute_fipo_influence
from .loss import (
    PolicyLoss,
    SFTLoss,
    ValueLoss,
    agg_loss,
)

__all__ = [
    "Actor",
    "Critic",
    "FIPOConfig",
    "compute_discounted_future_kl",
    "compute_fipo_influence",
    "SFTLoss",
    "PolicyLoss",
    "ValueLoss",
    "agg_loss",
]
