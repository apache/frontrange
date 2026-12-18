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

from __future__ import annotations

import math
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from frontrange.federation.evaluate import evaluate_federation
from frontrange.federation.runner import compare_baselines, make_demo_config, run_federation
from frontrange.evaluate import EvaluationResult


pytestmark = pytest.mark.acceptance


def test_federated_evaluation_reports_participant_and_weighted_metrics(tmp_path: Path):
    config, _ = make_demo_config(tmp_path / "fixture")
    run_federation(config, tmp_path / "run")
    report = evaluate_federation(tmp_path / "run", max_batches=1)
    assert report["round"] == 3
    assert report["tokens"] == sum(item["tokens"] for item in report["participants"].values())
    expected = sum(item["loss"] * item["tokens"] for item in report["participants"].values()) / report["tokens"]
    assert report["loss"] == pytest.approx(expected)
    assert report["perplexity"] is not None and math.isfinite(report["perplexity"])


def test_baseline_report_contains_actual_work_and_finite_metrics(tmp_path: Path):
    config, _ = make_demo_config(tmp_path / "fixture")
    run_federation(config, tmp_path / "run")
    report = compare_baselines(tmp_path / "run")
    names = {row["name"] for row in report["rows"]}
    assert names == {"local-only-alice", "local-only-bob", "pooled-synthetic"}
    assert all(row["targets"] > 0 and row["validation_tokens"] > 0 and math.isfinite(row["loss"]) for row in report["rows"])
    assert (tmp_path / "run" / "baseline-comparison.json").is_file()
