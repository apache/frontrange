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

"""Sourcelume training records produced from local run evidence.

The schema copy in tests/data is unchanged from apache/sourcelume-spec at
81d30e8.
"""

import json
from pathlib import Path

import pytest

from frontrange.provenance import exchange
from frontrange.provenance.core import make_record

pytestmark = pytest.mark.unit

SCHEMA = Path(__file__).parent / "data" / "sourcelume-training-0.0.1.schema.json"
DATASET_A = "urn:frontrange:" + "1" * 64
DATASET_B = "urn:frontrange:" + "2" * 64
MANIFEST = {
    "artifact_id": "b" * 64,
    "files": [
        {"path": "config.json", "size": 20, "sha256": "d" * 64},
        {"path": "model.safetensors", "size": 100, "sha256": "c" * 64},
    ],
}
METADATA = {
    "identifier": "https://example.org/models/tiny",
    "name": "Tiny model",
    "creator": [{"type": "schema:Organization", "name": "Example Org"}],
    "created": "2026-01-01T00:00:00Z",
    "disclosure": "complete",
    "trainingData": [
        {"source_id": "A", "dataset": DATASET_A, "phase": "pretraining", "share": 0.25},
        {"source_id": "B", "dataset": DATASET_B, "phase": "pretraining", "share": 0.75},
    ],
}


def dataset(source_id, **fields):
    return make_record("input", {
        "source_id": source_id,
        "source": "https://example.org/data",
        "content_sha256": "a" * 64,
        **fields,
    })


def run(inputs, counts, *, committed=None):
    return make_record("run", {
        "run_id": "run-1",
        "status": "completed",
        "segments": [],
        "input_records": [record["id"] for record in inputs],
        "actual_target_accounting": {
            "committed_targets": sum(counts.values()) if committed is None else committed,
            "source_target_counts": counts,
        },
    })


def records():
    inputs = [dataset("A", private_note="do-not-leak"), dataset("B")]
    return [*inputs, run(inputs, {"A": 25, "B": 75})]


def test_training_mapping_is_available():
    assert callable(exchange.to_sourcelume_training)


def test_complete_training_record_uses_run_counts_and_public_dataset_iris():
    result = exchange.to_sourcelume_training(records(), METADATA, manifest=MANIFEST)

    payload = result.payload
    assert payload.get("type") == "TrainingProvenanceRecord"
    assert payload["@context"] == exchange.SOURCELUME_CONTEXT
    assert payload["trainingData"] == [
        {"dataset": DATASET_A, "phase": "pretraining", "share": 0.25, "tokens": 25},
        {"dataset": DATASET_B, "phase": "pretraining", "share": 0.75, "tokens": 75},
    ]
    assert payload["id"].startswith("urn:frontrange:")
    assert result.missing_fields == ()
    assert "source_id" not in json.dumps(payload)
    assert "do-not-leak" not in json.dumps(payload)
    assert "trashpanda" not in json.dumps(payload)


def test_missing_model_metadata_and_training_data_are_explicit():
    result = exchange.to_sourcelume_training(records(), {"disclosure": "complete"}, manifest=MANIFEST)

    assert result.missing_fields == ("identifier", "name", "creator", "trainingData")
    assert not set(result.missing_fields) & set(result.payload)
    assert result.payload["disclosure"] == "complete"


def test_complete_rejects_an_unlisted_counted_source():
    metadata = {**METADATA, "trainingData": METADATA["trainingData"][:1]}
    with pytest.raises(ValueError, match="missing counted sources: B"):
        exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)


def test_complete_rejects_a_committed_target_mismatch():
    inputs = [dataset("A"), dataset("B")]
    local_records = [*inputs, run(inputs, {"A": 25, "B": 75}, committed=101)]
    with pytest.raises(ValueError, match="committed target mismatch"):
        exchange.to_sourcelume_training(local_records, METADATA, manifest=MANIFEST)


@pytest.mark.parametrize("disclosure", ["complete", "partial"])
def test_listed_training_source_without_a_count_is_rejected(disclosure):
    inputs = [dataset("A"), dataset("B")]
    local_records = [*inputs, run(inputs, {"B": 75})]
    entries = METADATA["trainingData"] if disclosure == "complete" else METADATA["trainingData"][:1]
    with pytest.raises(ValueError, match="no target count for source_id: A"):
        exchange.to_sourcelume_training(
            local_records,
            {**METADATA, "disclosure": disclosure, "trainingData": entries},
            manifest=MANIFEST,
        )


def test_complete_does_not_treat_uncounted_validation_input_as_training_data():
    inputs = [dataset("A"), dataset("B"), dataset("C")]
    preparation = make_record("preparation", {
        "split": "train+validation",
        "sources": [record["id"] for record in inputs],
        "tokenizer": {"tokenizer_sha256": "t" * 64},
        "settings": {"context_length": 32},
        "splits": {
            "train": {"source_target_counts": {"A": 25, "B": 75}},
            "validation": {"source_target_counts": {"C": 10}},
        },
    })
    local_records = [*inputs, preparation, run(inputs, {"A": 25, "B": 75})]

    result = exchange.to_sourcelume_training(local_records, METADATA, manifest=MANIFEST)

    assert [entry["dataset"] for entry in result.payload["trainingData"]] == [DATASET_A, DATASET_B]


def test_partial_reports_unlisted_counted_sources():
    metadata = {**METADATA, "disclosure": "partial", "trainingData": METADATA["trainingData"][:1]}
    result = exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)

    assert result.payload["trainingData"] == [
        {"dataset": DATASET_A, "phase": "pretraining", "share": 0.25, "tokens": 25},
    ]
    assert "trainingData:B" in result.lossy_fields
    assert result.missing_fields == ()


def test_distribution_uses_manifest_hashes_and_supplied_urls():
    metadata = {
        **METADATA,
        "contentUrls": {"model.safetensors": "https://example.org/model.safetensors"},
    }
    result = exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)

    assert result.payload["distribution"] == [
        {"contentUrl": "https://example.org/model.safetensors", "sha256": "c" * 64},
    ]
    assert "contentUrl:config.json" in result.lossy_fields
    assert "contentUrl:model.safetensors" not in result.lossy_fields


def test_distribution_rejects_an_unknown_manifest_path():
    metadata = {**METADATA, "contentUrls": {"other.bin": "https://example.org/other.bin"}}
    with pytest.raises(ValueError, match="unknown manifest file: other.bin"):
        exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)


def test_undisclosed_omits_training_data_and_reports_withheld_counts():
    metadata = {
        **{key: value for key, value in METADATA.items() if key != "trainingData"},
        "disclosure": "undisclosed",
    }
    result = exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)

    assert "trainingData" not in result.payload
    assert {"trainingData:A", "trainingData:B"} <= set(result.lossy_fields)
    assert result.missing_fields == ()


def test_unknown_training_metadata_key_is_rejected():
    with pytest.raises(ValueError, match="unknown Sourcelume training metadata: licence"):
        exchange.to_sourcelume_training(records(), {**METADATA, "licence": "typo"}, manifest=MANIFEST)


def test_training_data_tokens_are_derived_not_supplied():
    entries = [
        {**METADATA["trainingData"][0], "tokens": 999},
        METADATA["trainingData"][1],
    ]
    with pytest.raises(ValueError, match="tokens are derived"):
        exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": entries}, manifest=MANIFEST)


def test_metadata_mutation_does_not_change_the_exported_training_record():
    metadata = json.loads(json.dumps(METADATA))
    result = exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)
    before = json.dumps(result.payload, sort_keys=True)
    record_id = result.payload["id"]

    metadata["creator"][0]["name"] = "After"
    metadata["trainingData"][0]["dataset"] = "urn:frontrange:changed"

    assert json.dumps(result.payload, sort_keys=True) == before
    assert result.payload["id"] == record_id


def test_training_entry_requires_a_public_dataset_iri():
    entries = [
        {"source_id": "A", "phase": "pretraining"},
        METADATA["trainingData"][1],
    ]
    with pytest.raises(ValueError, match="dataset must be a non-empty IRI string"):
        exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": entries}, manifest=MANIFEST)


def test_duplicate_training_source_id_is_rejected():
    entries = [METADATA["trainingData"][0], METADATA["trainingData"][0]]
    with pytest.raises(ValueError, match="duplicate source_id: A"):
        exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": entries}, manifest=MANIFEST)


def test_duplicate_local_source_ids_are_resolved_by_run_reference_not_record_order():
    referenced = dataset("A", content_sha256="1" * 64)
    other_split = dataset("A", content_sha256="2" * 64)
    input_b = dataset("B")
    inputs = [referenced, input_b, other_split]
    local_records = [*inputs, run([referenced, input_b], {"A": 25, "B": 75})]

    result = exchange.to_sourcelume_training(local_records, METADATA, manifest=MANIFEST)

    assert [entry["tokens"] for entry in result.payload["trainingData"]] == [25, 75]


def test_unknown_training_source_id_is_rejected():
    entries = [
        METADATA["trainingData"][0],
        {"source_id": "C", "dataset": "urn:frontrange:" + "3" * 64},
    ]
    with pytest.raises(ValueError, match="unknown source_id: C"):
        exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": entries}, manifest=MANIFEST)


def test_pretrained_model_input_is_not_a_training_dataset():
    inputs = [dataset("A"), dataset("B", source_type="pretrained_model")]
    local_records = [*inputs, run(inputs, {"A": 25, "B": 75})]
    with pytest.raises(ValueError, match="pretrained model source_id is not a dataset: B"):
        exchange.to_sourcelume_training(local_records, METADATA, manifest=MANIFEST)


def test_training_source_must_be_referenced_by_the_run():
    inputs = [dataset("A"), dataset("B"), dataset("C")]
    local_records = [*inputs, run(inputs[:2], {"A": 25, "B": 75, "C": 10}, committed=110)]
    entries = [
        *METADATA["trainingData"],
        {"source_id": "C", "dataset": "urn:frontrange:" + "3" * 64},
    ]
    with pytest.raises(ValueError, match="source_id not referenced by run: C"):
        exchange.to_sourcelume_training(local_records, {**METADATA, "trainingData": entries}, manifest=MANIFEST)


def test_training_mapping_requires_exactly_one_run():
    inputs = [dataset("A"), dataset("B")]
    with pytest.raises(ValueError, match="exactly one run record"):
        exchange.to_sourcelume_training(inputs, METADATA, manifest=MANIFEST)
    with pytest.raises(ValueError, match="exactly one run record"):
        exchange.to_sourcelume_training(records() + [run(inputs, {"A": 25, "B": 75})], METADATA, manifest=MANIFEST)


def test_invalid_local_target_counts_are_rejected():
    for bad_count in (-1, 25.5, True):
        inputs = [dataset("A"), dataset("B")]
        counts = {"A": bad_count, "B": 100 - bad_count}
        local_records = [*inputs, run(inputs, counts, committed=100)]
        with pytest.raises(ValueError, match="invalid target count for A"):
            exchange.to_sourcelume_training(local_records, METADATA, manifest=MANIFEST)


def test_undisclosed_rejects_supplied_training_data():
    with pytest.raises(ValueError, match="undisclosed disclosure must omit trainingData"):
        exchange.to_sourcelume_training(records(), {**METADATA, "disclosure": "undisclosed"}, manifest=MANIFEST)


def test_distribution_rejects_a_caller_supplied_hash_object():
    metadata = {
        **METADATA,
        "contentUrls": {
            "model.safetensors": {
                "contentUrl": "https://example.org/model.safetensors",
                "sha256": "f" * 64,
            },
        },
    }
    with pytest.raises(ValueError, match="contentUrls.model.safetensors must be a URL string"):
        exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)


def bare_run(inputs):
    return make_record("run", {
        "run_id": "bare-run",
        "status": "completed",
        "segments": [],
        "input_records": [record["id"] for record in inputs],
    })


def test_complete_without_target_counts_reports_missing_training_data():
    inputs = [dataset("A"), dataset("B")]
    metadata = {key: value for key, value in METADATA.items() if key != "trainingData"}
    result = exchange.to_sourcelume_training([*inputs, bare_run(inputs)], metadata, manifest=MANIFEST)

    assert result.missing_fields == ("trainingData",)
    assert "trainingData" not in result.payload


def test_undisclosed_does_not_require_target_counts():
    inputs = [dataset("A"), dataset("B")]
    metadata = {
        **{key: value for key, value in METADATA.items() if key != "trainingData"},
        "disclosure": "undisclosed",
    }
    result = exchange.to_sourcelume_training([*inputs, bare_run(inputs)], metadata, manifest=MANIFEST)

    assert result.missing_fields == ()
    assert "trainingData" not in result.payload


def test_training_data_without_target_counts_is_rejected():
    inputs = [dataset("A"), dataset("B")]
    with pytest.raises(ValueError, match="no source target counts"):
        exchange.to_sourcelume_training([*inputs, bare_run(inputs)], METADATA, manifest=MANIFEST)


def test_training_mapping_reports_unmapped_local_evidence():
    result = exchange.to_sourcelume_training(records(), METADATA, manifest=MANIFEST)

    assert {
        "local_record_ids",
        "run_status",
        "cumulative_counters",
        "committed_targets",
        "requested_budget",
        "software",
        "config_sha256",
        "evidence_state",
    } <= set(result.lossy_fields)
    assert {
        "preparation",
        "execution_segment",
        "policy_decision",
        "signature_trust",
    } <= set(result.unsupported_fields)


def test_training_mapping_is_part_of_the_public_exchange_api():
    assert "to_sourcelume_training" in exchange.__all__


def test_complete_training_record_passes_sourcelume_schema():
    import jsonschema

    checker = jsonschema.Draft202012Validator.FORMAT_CHECKER
    assert {"uri", "date-time"} <= set(checker.checkers), "format checks would be skipped silently"
    metadata = {
        **METADATA,
        "version": "v1",
        "note": "Tokens are consumed prediction targets.",
        "contentUrls": {"model.safetensors": "https://example.org/model.safetensors"},
    }
    result = exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)
    validator = jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text()), format_checker=checker)

    assert [error.message for error in validator.iter_errors(result.payload)] == []
    assert result.missing_fields == ()


def test_training_record_id_follows_content_but_not_authoring_time():
    first = exchange.to_sourcelume_training(
        records(), {**METADATA, "created": "2026-01-01T00:00:00Z"}, manifest=MANIFEST,
    ).payload
    later = exchange.to_sourcelume_training(
        records(), {**METADATA, "created": "2026-02-01T00:00:00Z"}, manifest=MANIFEST,
    ).payload
    changed = exchange.to_sourcelume_training(
        records(), {**METADATA, "name": "Changed model"}, manifest=MANIFEST,
    ).payload

    assert first["id"] == later["id"] != changed["id"]


def test_training_data_order_does_not_change_the_record_identity():
    forward = exchange.to_sourcelume_training(records(), METADATA, manifest=MANIFEST).payload
    reversed_metadata = {**METADATA, "trainingData": list(reversed(METADATA["trainingData"]))}

    reversed_payload = exchange.to_sourcelume_training(records(), reversed_metadata, manifest=MANIFEST).payload

    assert reversed_payload["trainingData"] == forward["trainingData"]
    assert reversed_payload["id"] == forward["id"]


def test_exchange_record_keeps_training_missing_fields():
    result = exchange.to_sourcelume_training(records(), {"disclosure": "partial"}, manifest=MANIFEST)
    assert exchange.exchange_record(result)["missing_fields"] == list(result.missing_fields)


def test_a_training_entry_can_name_the_languages_of_its_slice():
    import jsonschema

    entries = [{**METADATA["trainingData"][0], "inLanguage": ["da"]}, METADATA["trainingData"][1]]
    result = exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": entries}, manifest=MANIFEST)

    assert [entry.get("inLanguage") for entry in result.payload["trainingData"]] == [["da"], None]
    validator = jsonschema.Draft202012Validator(
        json.loads(SCHEMA.read_text()), format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
    )
    assert [error.message for error in validator.iter_errors(result.payload)] == []


def test_empty_optional_entry_values_are_omitted():
    import jsonschema

    bare = [{key: entry[key] for key in ("source_id", "dataset")} for entry in METADATA["trainingData"]]
    empty = [{**bare[0], "phase": None, "share": "", "inLanguage": []}, bare[1]]

    result = exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": empty}, manifest=MANIFEST)

    assert result.payload["trainingData"] == [
        {"dataset": DATASET_A, "tokens": 25},
        {"dataset": DATASET_B, "tokens": 75},
    ]
    omitted = exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": bare}, manifest=MANIFEST)
    assert result.payload["id"] == omitted.payload["id"]
    validator = jsonschema.Draft202012Validator(
        json.loads(SCHEMA.read_text()), format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
    )
    assert [error.message for error in validator.iter_errors(result.payload)] == []


def test_a_zero_share_is_a_statement_and_is_kept():
    entries = [{**METADATA["trainingData"][0], "share": 0}, METADATA["trainingData"][1]]

    result = exchange.to_sourcelume_training(records(), {**METADATA, "trainingData": entries}, manifest=MANIFEST)

    assert result.payload["trainingData"][0]["share"] == 0


@pytest.mark.parametrize("empty", [None, "", []])
def test_empty_training_data_and_content_urls_mean_not_stated(empty):
    metadata = {**METADATA, "disclosure": "undisclosed", "trainingData": empty, "contentUrls": empty}

    result = exchange.to_sourcelume_training(records(), metadata, manifest=MANIFEST)

    assert result.missing_fields == ()
    assert "trainingData" not in result.payload
    assert "distribution" not in result.payload
