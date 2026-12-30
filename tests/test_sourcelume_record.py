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

"""The Sourcelume dataset record produced from a local input record.

``tests/data/sourcelume-0.0.1.schema.json`` is an unchanged copy of
``schema/0.0.1/sourcelume.schema.json`` from apache/sourcelume-spec at 81d30e8.
"""

import json
from pathlib import Path

import pytest

from frontrange.provenance.core import make_record
from frontrange.provenance.exchange import exchange_record, preview_public, to_sourcelume, write_exchange

pytestmark = pytest.mark.unit

SCHEMA = Path(__file__).parent / "data" / "sourcelume-0.0.1.schema.json"
METADATA = {
    "name": "Tiny corpus",
    "license": "https://spdx.org/licenses/CC-BY-4.0.html",
    "creator": [{"type": "schema:Organization", "name": "Example Org"}],
    "contentCreated": "2020-01-01T00:00:00Z",
    "added": "2026-01-02T00:00:00Z",
    "custodyChain": [{"agent": "https://example.org/", "action": "collected", "startTime": "2026-01-02T00:00:00Z"}],
}


def dataset(**fields):
    return make_record("input", {"source_id": "hf:org/data@v1", "source": "https://example.org/data",
                                 "content_sha256": "a" * 64, **fields})


def test_uses_sourcelume_keys_and_keeps_local_records_out():
    payload = to_sourcelume([dataset(private_note="do-not-leak")]).payload
    assert payload["type"] == "ProvenanceRecord"
    assert payload["id"].startswith("urn:frontrange:")
    assert not {"@id", "@type", "trashpanda"} & set(payload)
    assert "do-not-leak" not in json.dumps(payload)


def test_reports_missing_fields_and_invents_nothing():
    result = to_sourcelume([dataset(source="local-file")])
    assert result.missing_fields == ("name", "license", "creator", "added", "contentCreated", "origin", "custodyChain")
    assert not set(result.missing_fields) & set(result.payload)
    assert "distribution" not in result.payload
    assert "content_sha256" in result.lossy_fields


def test_complete_record_passes_sourcelume_schema():
    import jsonschema

    checker = jsonschema.Draft202012Validator.FORMAT_CHECKER
    assert {"uri", "date-time"} <= set(checker.checkers), "format checks would be skipped silently"
    result = to_sourcelume([dataset()], {**METADATA, "contentUrl": "https://example.org/data.jsonl"})
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()), format_checker=checker)
    assert [error.message for error in validator.iter_errors(result.payload)] == []
    assert result.missing_fields == ()
    assert result.payload["identifier"] == "hf:org/data@v1"
    assert result.payload["origin"] == "https://example.org/data"
    assert result.payload["distribution"] == [{"contentUrl": "https://example.org/data.jsonl", "sha256": "a" * 64}]


def test_added_defaults_to_the_recorded_acquisition_time():
    payload = to_sourcelume([dataset(acquired_at="2026-03-04T05:06:07+00:00")]).payload
    assert payload["added"] == "2026-03-04T05:06:07+00:00"


def test_record_id_follows_the_content_but_not_the_authoring_time():
    first = to_sourcelume([dataset()], {**METADATA, "created": "2026-01-01T00:00:00Z"}).payload
    later = to_sourcelume([dataset()], {**METADATA, "created": "2026-02-01T00:00:00Z"}).payload
    fixed = to_sourcelume([dataset()], {**METADATA, "license": "https://spdx.org/licenses/MIT.html"}).payload
    assert first["id"] == later["id"] != fixed["id"]


def test_metadata_mutation_does_not_change_the_exported_record():
    metadata = {**METADATA, "creator": [{"type": "schema:Organization", "name": "Before"}]}
    result = to_sourcelume([dataset()], metadata)
    before = json.dumps(result.payload, sort_keys=True)
    record_id = result.payload["id"]

    metadata["creator"][0]["name"] = "After"

    assert json.dumps(result.payload, sort_keys=True) == before
    assert result.payload["id"] == record_id


def test_unknown_metadata_key_is_rejected():
    with pytest.raises(ValueError, match="licence"):
        to_sourcelume([dataset()], {"licence": "typo"})


def test_one_record_describes_one_dataset():
    with pytest.raises(ValueError, match="exactly one"):
        to_sourcelume([dataset(), dataset(source_id="other")])


def test_an_imported_model_is_not_a_dataset():
    with pytest.raises(ValueError, match="at least one input record"):
        to_sourcelume([dataset(source_type="pretrained_model")])


def test_preview_and_file_export_take_the_same_metadata(tmp_path):
    preview = preview_public([dataset()], ["type", "content_sha256"], METADATA)
    assert preview.payload["name"] == "Tiny corpus"
    assert preview.missing_fields == ("identifier", "origin")
    write_exchange([dataset()], tmp_path / "record.jsonld", METADATA)
    assert json.loads((tmp_path / "record.jsonld").read_text())["license"] == METADATA["license"]


def test_a_content_derived_local_id_is_not_an_identifier():
    result = to_sourcelume([dataset(source_id="local:" + "a" * 64)])
    assert "identifier" in result.missing_fields
    assert "a" * 64 not in json.dumps(result.payload)


def test_preview_does_not_turn_an_imported_model_into_a_dataset():
    with pytest.raises(ValueError, match="at least one input record"):
        preview_public([dataset(source_type="pretrained_model")], ["type", "source_id"])


def test_exchange_record_keeps_the_missing_fields():
    result = to_sourcelume([dataset()])
    assert exchange_record(result)["missing_fields"] == list(result.missing_fields)


def test_a_content_url_without_a_hash_is_reported():
    result = preview_public([dataset()], ["type"], {"contentUrl": "https://example.org/data.jsonl"})
    assert "contentUrl" in result.lossy_fields
    assert "evidence_state" in result.lossy_fields


def test_language_and_derivation_are_part_of_the_dataset_record():
    import jsonschema

    metadata = {
        **METADATA,
        "contentUrl": "https://example.org/data.jsonl",
        "inLanguage": ["da", "de-AT"],
        "wasDerivedFrom": ["https://example.org/datasets/source"],
    }
    payload = to_sourcelume([dataset()], metadata).payload

    assert payload["inLanguage"] == ["da", "de-AT"]
    assert payload["wasDerivedFrom"] == ["https://example.org/datasets/source"]
    validator = jsonschema.Draft202012Validator(
        json.loads(SCHEMA.read_text()), format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
    )
    assert [error.message for error in validator.iter_errors(payload)] == []
