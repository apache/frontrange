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

import pytest

from frontrange.provenance import (
    DuplicateKeyError,
    ProvenanceError,
    build_bundle_manifest,
    canonical_bytes,
    inspect_bundle,
    load_bundle_manifest,
    make_record,
    parse_json,
    record_identity,
    verify_bundle,
)
from frontrange.provenance.exchange import to_sourcelume
from frontrange.provenance.policy import evaluate_policy, example_policy
from frontrange.provenance.signing import sign_manifest, verify_detached_signature
from frontrange.prepare import prepare_splits
from frontrange.tokenizer import TinyWordLevelTokenizer
from frontrange.data import SequenceReader
from frontrange.cli import main

pytestmark = pytest.mark.unit


def _records():
    source = make_record(
        "input",
        {
            "source_id": "synthetic:A",
            "content_sha256": "a" * 64,
            "source": "project-owned-fixture",
            "source_revision": "fixture-1",
            "selection": {"kind": "all-records"},
            "evidence_state": "observed",
        },
    )
    preparation = make_record(
        "preparation",
        {
            "split": "train",
            "tokenizer": {"name": "synthetic", "sha256": "b" * 64},
            "settings": {"context_length": 4},
            "sources": [source["id"]],
        },
    )
    run = make_record(
        "run",
        {
            "run_id": "run-synthetic",
            "status": "completed",
            "segments": [],
            "parents": [],
        },
    )
    return source, preparation, run


def test_canonical_json_is_key_order_independent_and_strict():
    assert canonical_bytes({"b": 2, "a": 1}) == b'{"a":1,"b":2}'
    with pytest.raises(DuplicateKeyError):
        parse_json('{"a": 1, "a": 2}')
    with pytest.raises(ValueError):
        parse_json('{"a": NaN}')


def test_bundle_detects_payload_and_nested_record_tampering(tmp_path):
    source, preparation, run = _records()
    (tmp_path / "config.json").write_text('{"model":"synthetic"}\n', encoding="utf-8")
    build_bundle_manifest(tmp_path, records=[source, preparation, run], artifact_type="synthetic-model")
    result = verify_bundle(tmp_path)
    assert result.ok
    assert result.signatures["status"] == "unsigned"
    assert inspect_bundle(tmp_path)["artifact_type"] == "synthetic-model"
    (tmp_path / "config.json").write_text('{"model":"tampered"}\n', encoding="utf-8")
    assert verify_bundle(tmp_path).integrity["status"] == "invalid"


def test_policy_and_sourcelume_mapping_are_explicit(tmp_path):
    source, preparation, run = _records()
    policy = example_policy(strict=False)
    decision = evaluate_policy([source, preparation, run], policy)
    assert decision["decision"] == "allow"
    strict = example_policy(strict=True)
    assert evaluate_policy([source, preparation, run], strict)["decision"] == "deny"
    mapped = to_sourcelume([source, preparation, run])
    assert mapped.payload["type"] == "ProvenanceRecord"
    assert "run" in mapped.unsupported_fields


def test_cli_inspect_and_verify_are_runtime_independent(tmp_path, capsys):
    source, preparation, run = _records()
    (tmp_path / "payload.bin").write_bytes(b"synthetic")
    build_bundle_manifest(tmp_path, records=[source, preparation, run], artifact_type="fixture")
    assert main(["provenance", "inspect", str(tmp_path), "--json"]) == 0
    assert main(["provenance", "verify", str(tmp_path), "--json"]) == 0
    output = capsys.readouterr().out
    assert '"integrity"' in output
    assert '"status": "unsigned"' in output


def test_detached_signature_requires_explicit_trust(tmp_path):
    cryptography = pytest.importorskip("cryptography")
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    source, preparation, run = _records()
    (tmp_path / "payload.bin").write_bytes(b"signed")
    build_bundle_manifest(tmp_path, records=[source, preparation, run], artifact_type="fixture")
    private = Ed25519PrivateKey.generate()
    sign_manifest(tmp_path, private, key_id="synthetic")
    public = private.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
    assert verify_detached_signature(tmp_path, trust={})["status"] == "untrusted"
    assert verify_detached_signature(tmp_path, trust={"synthetic": public})["status"] == "valid"


def test_preparation_records_mixed_source_target_attribution(tmp_path):
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    first.write_text(json.dumps({"text": "w0 w1 w2 w3 w4"}) + "\n", encoding="utf-8")
    second.write_text(json.dumps({"text": "w5 w6 w7 w8 w9"}) + "\n", encoding="utf-8")
    prepared = tmp_path / "prepared"
    prepare_splits(
        prepared,
        train_path=[first, second],
        tokenizer=TinyWordLevelTokenizer(),
        context_length=4,
        source_descriptors=[{"source_id": "A"}, {"source_id": "B"}],
    )
    reader = SequenceReader(prepared)
    counts = reader.target_source_counts([0, 1, 1])
    assert counts == {"A": 5, "B": 4}
    manifest = json.loads((prepared / "manifest.json").read_text(encoding="utf-8"))
    assert {record["type"] for record in manifest["provenance"]["records"]} == {"input", "preparation"}
    assert manifest["splits"]["train"]["source_target_counts"] == {"A": 4, "B": 5}


def _rewrite_manifest(bundle, mutate):
    """Change the manifest and re-seal it, so only the mutation is wrong."""
    path = bundle / "provenance-manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    mutate(manifest)
    unsigned = {key: value for key, value in manifest.items() if key != "artifact_id"}
    manifest["artifact_id"] = record_identity(unsigned)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_verify_rejects_a_manifest_that_is_not_an_object(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "provenance-manifest.json").write_text("[]", encoding="utf-8")

    result = verify_bundle(tmp_path)

    assert not result.ok
    assert result.schema["status"] == "invalid"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda manifest: manifest.pop("records"),
        lambda manifest: manifest.update(records="abc"),
        lambda manifest: manifest.update(records=["x"]),
        lambda manifest: manifest.update(records=[5]),
        lambda manifest: manifest.update(records=[{"id": 5}]),
    ],
    ids=["missing", "not-a-list", "string-entry", "number-entry", "non-string-id"],
)
def test_verify_rejects_unreadable_manifest_record_entries(tmp_path, mutate):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    run = make_record("run", {"run_id": "r1", "status": "completed", "segments": []})
    build_bundle_manifest(tmp_path, records=[run])
    _rewrite_manifest(tmp_path, mutate)

    result = verify_bundle(tmp_path)

    assert not result.ok
    assert result.schema["status"] == "invalid"


@pytest.mark.parametrize(
    "mutate",
    [
        lambda manifest: manifest.pop("files"),
        lambda manifest: manifest.update(files="abc"),
        lambda manifest: manifest.update(files=["x"]),
    ],
    ids=["missing", "not-a-list", "string-entry"],
)
def test_loading_rejects_unreadable_manifest_file_entries(tmp_path, mutate):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    build_bundle_manifest(tmp_path)
    _rewrite_manifest(tmp_path, mutate)

    with pytest.raises(ProvenanceError, match="manifest files must be a list"):
        load_bundle_manifest(tmp_path)


def test_verify_rejects_a_non_string_manifest_path(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "5").write_text("payload", encoding="utf-8")
    build_bundle_manifest(tmp_path)

    def mutate(manifest):
        for item in manifest["files"]:
            if item["path"] == "5":
                item["path"] = 5

    _rewrite_manifest(tmp_path, mutate)

    result = verify_bundle(tmp_path)

    assert not result.ok
    assert result.schema["status"] == "invalid"


def test_inspect_reports_a_manifest_without_schema_version(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    build_bundle_manifest(tmp_path)

    def mutate(manifest):
        manifest.pop("schema_version")

    _rewrite_manifest(tmp_path, mutate)

    assert inspect_bundle(tmp_path)["schema_version"] is None


def test_verify_and_inspect_keep_the_legacy_sidecar_contract(tmp_path):
    """A sidecar-only bundle is unsupported, not malformed."""
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    build_bundle_manifest(tmp_path)
    (tmp_path / "provenance-manifest.json").unlink()

    assert verify_bundle(tmp_path).schema["status"] == "unsupported"
    assert inspect_bundle(tmp_path)["legacy"] is True


def test_verify_rejects_a_sidecar_that_is_not_an_object(tmp_path, capsys):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "trashpanda-provenance.json").write_text("[]", encoding="utf-8")

    result = verify_bundle(tmp_path)

    assert not result.ok
    assert result.schema["status"] == "invalid"
    assert main(["provenance", "inspect", str(tmp_path)]) == 2
    assert "not a JSON object" in capsys.readouterr().err
