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

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from frontrange.federation.aggregate import aggregate_updates
from frontrange.federation.bundles import RoundBundle, UpdateBundle, load_round_bundle, load_update_bundle, write_round_bundle, write_update_bundle
from frontrange.federation.config import FederationConfig, ParticipantConfig
from frontrange.federation.runner import make_demo_config, run_federation
from frontrange.federation.provenance import export_federation
from frontrange.provenance import verify_bundle

pytestmark = pytest.mark.acceptance


def _round():
    state = {"weight": torch.tensor([[1.0, 2.0]]), "counter": torch.tensor([1], dtype=torch.int64)}
    return RoundBundle("fed", 0, "", "cfg", "model", "tok", ("a", "b"), 1, 6, state)


def test_bundles_round_trip_and_aggregate(tmp_path):
    round_bundle = _round()
    round_path = write_round_bundle(tmp_path / "round", round_bundle)
    assert torch.equal(load_round_bundle(round_path).state["weight"], round_bundle.state["weight"])
    first = UpdateBundle("fed", 0, "a", "", "cfg", "model", "tok", 1, 2, {"weight": torch.tensor([[2.0, 2.0]]), "counter": torch.tensor([1])})
    second = UpdateBundle("fed", 0, "b", "", "cfg", "model", "tok", 1, 6, {"weight": torch.tensor([[6.0, 6.0]]), "counter": torch.tensor([1])})
    first_path = write_update_bundle(tmp_path / "a", first)
    second_path = write_update_bundle(tmp_path / "b", second)
    aggregate, summary = aggregate_updates(round_bundle, [load_update_bundle(first_path), load_update_bundle(second_path)])
    assert torch.equal(aggregate["weight"], torch.tensor([[5.0, 5.0]]))
    assert summary["target_count"] == 8


def test_local_federation_demo_has_round_accounting(tmp_path):
    config, _ = make_demo_config(tmp_path / "fixture")
    summary = run_federation(config, tmp_path / "run")
    assert summary["current_round"] == 3
    assert summary["target_count"] == 1488
    assert len(summary["commits"]) == 3
    assert {item["participants"] == ["alice", "bob"] for item in summary["commits"]} == {True}
    events = [json.loads(line) for line in (tmp_path / "run" / "processes.jsonl").read_text().splitlines()]
    assert len({event["pid"] for event in events if event["event"] == "worker_started"}) == 6
    exported = export_federation(tmp_path / "run", tmp_path / "export")
    assert verify_bundle(exported).ok


def test_failed_participant_round_resumes_without_double_counting(tmp_path):
    config, _ = make_demo_config(tmp_path / "fixture")
    with pytest.raises(RuntimeError, match="incomplete"):
        run_federation(config, tmp_path / "run", fail_participant="alice", fail_after_steps=1)
    resumed = run_federation(config, tmp_path / "run", resume=True)
    assert resumed["current_round"] == 3
    assert resumed["target_count"] == 1488
    assert len(resumed["commits"]) == 3

