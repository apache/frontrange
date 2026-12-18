# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import importlib.util
import json
import math

import pytest

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
    pytest.skip("PyTorch/transformers are not installed in this environment", allow_module_level=True)

from frontrange.config import model_recipe
from frontrange.data import SequenceReader
from frontrange.prepare import prepare_splits
from frontrange.tokenizer import TinyWordLevelTokenizer
from frontrange.train import train

pytestmark = pytest.mark.acceptance


def test_metrics_log_the_scheduled_learning_rate(tmp_path):
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"text": " ".join(f"w{i % 29}" for i in range(256))}) + "\n", encoding="utf-8")
    validation = tmp_path / "validation.jsonl"
    validation.write_text(json.dumps({"text": " ".join(f"w{i % 29}" for i in range(64))}) + "\n", encoding="utf-8")
    result = prepare_splits(tmp_path / "prepared", train_path=source, validation_path=validation, tokenizer=TinyWordLevelTokenizer(), context_length=32)
    config = model_recipe("tiny", "llama")
    train(config, SequenceReader(result["train"].directory, split="train"), tokenizer=TinyWordLevelTokenizer(), checkpoint_dir=tmp_path / "run")
    rows = [json.loads(line) for line in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines() if line.strip()]
    t = config.training
    total = len(rows)
    assert total == 6
    for row in rows:
        step = row["step"] - 1  # the schedule index this update used
        progress = min(1.0, max(0.0, (step - t.warmup_steps) / max(1, total - t.warmup_steps)))
        factor = t.min_lr_ratio + (1.0 - t.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        assert row["learning_rate"] == pytest.approx(t.learning_rate * factor)
    assert rows[0]["learning_rate"] == pytest.approx(t.learning_rate)
    assert rows[-1]["learning_rate"] < rows[0]["learning_rate"]
