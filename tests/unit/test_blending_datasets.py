# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
from datasets import Dataset, DatasetDict

from molt.datasets.utils import blending_datasets


@pytest.mark.parametrize("split", ["train", "validation"])
def test_blend_local_file_with_named_split(tmp_path, split):
    saved = tmp_path / "saved"
    DatasetDict({name: Dataset.from_dict({"input": [name]}) for name in ("train", "validation")}).save_to_disk(saved)
    local = tmp_path / "extra.jsonl"
    local.write_text('{"input": "extra"}\n')

    rows = blending_datasets(f"{saved},{local}", strategy=Mock(), dataset_split=split)

    assert list(rows["input"]) == [split, "extra"]
