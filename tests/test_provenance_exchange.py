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

"""Unit tests for the optional Sourcelume exchange adapter."""
from __future__ import annotations

import hashlib
import json

import pytest

from frontrange.provenance import make_record, record_identity
from frontrange.provenance.exchange import (
    SOURCELUME_CONTEXT,
    SOURCELUME_VERSION,
    exchange_record,
    preview_public,
    publish,
    to_sourcelume,
    write_exchange,
)

pytestmark = pytest.mark.unit


def _sample_records():
    source = make_record(
        "input",
        {
            "source_id": "synthetic:corpus-a",
            "content_sha256": "a" * 64,
            "issuer": "example-curator",
            "acquired_at": "2026-11-02T00:00:00Z",
            "source_revision": "rev-1",
            "private_note": "do-not-leak",
        },
    )
    run = make_record(
        "run",
        {
            "run_id": "run-synthetic-1",
            "status": "completed",
            "segments": [],
            "parents": [],
        },
    )
    return source, run


def test_to_sourcelume_requires_input_record():
    _, run = _sample_records()
    with pytest.raises(ValueError, match="at least one input record"):
        to_sourcelume([])
    with pytest.raises(ValueError, match="at least one input record"):
        to_sourcelume([run])


def test_to_sourcelume_maps_fields_and_preserves_local_records():
    source, run = _sample_records()
    result = to_sourcelume(rec for rec in (run, source))
    payload = result.payload

    assert payload["@context"] == SOURCELUME_CONTEXT
    assert payload["@type"] == "ProvenanceRecord"
    assert payload["@id"] == f"urn:trashpanda:{record_identity(source)}"
    assert payload["creator"] == [
        {"@type": "schema:Organization", "name": "example-curator", "role": "curator"}
    ]
    assert payload["origin"] == "synthetic:corpus-a"
    assert payload["added"] == "2026-11-02T00:00:00Z"
    assert payload["distribution"] == [
        {"@type": "schema:DataDownload", "contentUrl": "withheld", "sha256": "a" * 64}
    ]
    assert payload["trashpanda"] == {
        "mapping_version": SOURCELUME_VERSION,
        "local_record_ids": [run["id"], source["id"]],
        "records": [run, source],
    }
    assert result.lossy_fields == ("source_revision", "selection", "rights", "private_evidence")
    assert result.unsupported_fields == ("run", "execution_segment", "policy_decision", "signature_trust")
    assert result.to_dict() == {
        "payload": payload,
        "lossy_fields": list(result.lossy_fields),
        "unsupported_fields": list(result.unsupported_fields),
    }


def test_to_sourcelume_uses_defaults_when_optional_input_fields_absent():
    minimal = {"type": "input"}
    result = to_sourcelume([minimal])
    payload = result.payload

    assert payload["creator"] == [
        {"@type": "schema:Organization", "name": "unknown producer", "role": "curator"}
    ]
    assert payload["origin"] == "unknown"
    assert payload["added"] is None
    assert payload["distribution"] == [
        {"@type": "schema:DataDownload", "contentUrl": "withheld", "sha256": None}
    ]
    assert payload["trashpanda"]["local_record_ids"] == []


def test_preview_public_projects_allowlisted_fields_only():
    source, run = _sample_records()
    projected = preview_public(
        [source, run],
        allowlist=["id", "type", "source_id", "content_sha256"],
    )

    assert projected.payload["origin"] == "synthetic:corpus-a"
    assert projected.payload["creator"][0]["name"] == "unknown producer"
    assert projected.payload["trashpanda"]["records"] == [
        {
            "id": source["id"],
            "type": "input",
            "source_id": "synthetic:corpus-a",
            "content_sha256": "a" * 64,
        },
        {"id": run["id"], "type": "run"},
    ]

    with pytest.raises(ValueError, match="at least one input record"):
        preview_public([source], allowlist=["id", "source_id"])


def test_write_exchange_writes_sorted_indented_json(tmp_path):
    source, run = _sample_records()
    out_file = tmp_path / "exchange.json"
    result = write_exchange([source, run], out_file)

    raw = out_file.read_text(encoding="utf-8")
    assert raw.endswith("\n")
    assert raw == json.dumps(result.payload, sort_keys=True, indent=2) + "\n"
    assert json.loads(raw) == result.payload


def test_publish_dry_run_previews_without_calling_transport(tmp_path):
    source, _ = _sample_records()
    exchange_file = tmp_path / "exchange.json"
    write_exchange([source], exchange_file)
    raw_bytes = exchange_file.read_bytes()

    called = False

    def fail_transport(endpoint, headers, body):
        nonlocal called
        called = True

    outcome = publish(
        exchange_file,
        endpoint="https://registry.example.invalid/records",
        token="secret-token",
        transport=fail_transport,
    )

    assert not called
    assert outcome["status"] == "preview"
    assert outcome["endpoint"] == "https://registry.example.invalid/records"
    assert outcome["identity"] == record_identity(json.loads(raw_bytes))
    assert outcome["payload_sha256"] == hashlib.sha256(raw_bytes).hexdigest()
    assert outcome["public_payload"] == json.loads(raw_bytes)


def test_publish_with_custom_transport_sends_headers_and_redacts_token(tmp_path):
    source, _ = _sample_records()
    exchange_file = tmp_path / "exchange.json"
    write_exchange([source], exchange_file)
    raw_bytes = exchange_file.read_bytes()
    expected_id = record_identity(json.loads(raw_bytes))

    calls = []

    def fake_transport(endpoint, headers, body):
        calls.append((endpoint, dict(headers), body))
        return {"accepted": True}

    no_token = publish(
        exchange_file,
        endpoint="https://registry.example.invalid/records",
        dry_run=False,
        transport=fake_transport,
    )
    with_token = publish(
        exchange_file,
        endpoint="https://registry.example.invalid/records",
        token="super-secret-token",
        dry_run=False,
        transport=fake_transport,
    )

    assert no_token["status"] == "published"
    assert no_token["response"] == {"accepted": True}
    assert calls[0] == (
        "https://registry.example.invalid/records",
        {"Content-Type": "application/json", "Idempotency-Key": expected_id},
        raw_bytes,
    )

    assert with_token["status"] == "published"
    assert calls[1][1] == {
        "Content-Type": "application/json",
        "Idempotency-Key": expected_id,
        "Authorization": "Bearer [redacted]",
    }


def test_publish_default_urlopen_sends_bearer_token_and_handles_empty_body(tmp_path, monkeypatch):
    source, _ = _sample_records()
    exchange_file = tmp_path / "exchange.json"
    write_exchange([source], exchange_file)
    raw_bytes = exchange_file.read_bytes()
    expected_id = record_identity(json.loads(raw_bytes))

    captured = []
    responses = iter([b'{"id": "rec-1"}', b""])

    class _FakeResponse:
        def __init__(self, body: bytes):
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

    def fake_urlopen(request, timeout=None):
        captured.append((request, timeout))
        return _FakeResponse(next(responses))

    monkeypatch.setattr("frontrange.provenance.exchange.urlopen", fake_urlopen)

    first = publish(
        exchange_file,
        endpoint="https://registry.example.invalid/records",
        token="real-bearer-token",
        dry_run=False,
    )
    second = publish(
        exchange_file,
        endpoint="https://registry.example.invalid/records",
        dry_run=False,
    )

    req1, timeout1 = captured[0]
    assert req1.full_url == "https://registry.example.invalid/records"
    assert req1.get_method() == "POST"
    assert req1.data == raw_bytes
    assert timeout1 == 30
    assert req1.get_header("Content-type") == "application/json"
    assert req1.get_header("Idempotency-key") == expected_id
    assert req1.get_header("Authorization") == "Bearer real-bearer-token"
    assert first["status"] == "published"
    assert first["response"] == {"id": "rec-1"}

    req2, _ = captured[1]
    assert req2.get_header("Authorization") is None
    assert second["status"] == "published"
    assert second["response"] is None


def test_exchange_record_captures_mapping_metadata():
    source, run = _sample_records()
    mapped = to_sourcelume([source, run])
    record = exchange_record(mapped)

    assert record["type"] == "exchange"
    assert record["mapping"] == "sourcelume"
    assert record["version"] == SOURCELUME_VERSION
    assert record["lossy_fields"] == list(mapped.lossy_fields)
    assert record["unsupported_fields"] == list(mapped.unsupported_fields)
