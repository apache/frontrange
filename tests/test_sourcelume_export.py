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

"""``frontrange provenance sourcelume``: Sourcelume records from an exported bundle."""

import hashlib
import json
import shutil
import socket
from pathlib import Path

import pytest

from frontrange.cli import main
from frontrange.config import model_recipe
from frontrange.data import SequenceReader
from frontrange.export import export_checkpoint
from frontrange.prepare import prepare_splits
from frontrange.provenance import build_bundle_manifest, make_record
from frontrange.tokenizer import TinyWordLevelTokenizer
from frontrange.train import train

pytestmark = pytest.mark.acceptance

SCHEMAS = Path(__file__).parent / "data"
CREATOR = [{"type": "schema:Organization", "name": "Example Org"}]
MODEL = {
    "identifier": "https://example.org/models/tiny",
    "name": "Tiny model",
    "creator": CREATOR,
    "disclosure": "complete",
}
DATASET = {
    "name": "Tiny corpus",
    "license": "https://spdx.org/licenses/CC-BY-4.0.html",
    "creator": CREATOR,
    "contentCreated": "2020-01-01T00:00:00Z",
    "added": "2026-01-02T00:00:00Z",
    "custodyChain": [{"agent": "https://example.org/", "action": "collected", "startTime": "2026-01-02T00:00:00Z"}],
}


def _corpus(path, shift):
    path.write_text("".join(
        json.dumps({"text": " ".join(f"w{(i + row + shift) % 29}" for i in range(256))}) + "\n" for row in range(8)
    ), encoding="utf-8")
    return path


def _exported_bundle(root, source_ids, *, validation_shifts=(13,)):
    """Train a tiny model on two files with separate validation inputs and export it."""
    prepare_splits(
        root / "prepared",
        train_path=[_corpus(root / "a.jsonl", 0), _corpus(root / "b.jsonl", 7)],
        validation_path=[_corpus(root / f"v{i}.jsonl", shift) for i, shift in enumerate(validation_shifts)],
        tokenizer=TinyWordLevelTokenizer(),
        context_length=32,
        source_descriptors=[{"source_id": name, "source": f"https://example.org/{name}"} for name in source_ids],
    )
    result = train(model_recipe("tiny", "llama"), SequenceReader(root / "prepared"), checkpoint_dir=root / "run", max_steps=6)
    return export_checkpoint(result.checkpoint, root / "export")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    return _exported_bundle(tmp_path_factory.mktemp("distinct"), ["fx:a", "fx:b", "fx:v"])


def _json_file(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def _dataset_file(tmp_path, name, source_id, **overrides):
    content = {**DATASET, "source_id": source_id, **overrides}
    return _json_file(tmp_path / f"{name}.json", {key: value for key, value in content.items() if value is not None})


def _export(bundle, tmp_path, datasets, *, output=None, **model):
    arguments = ["provenance", "sourcelume", str(bundle), "--output", str(output or tmp_path / "records")]
    arguments += ["--model", str(_json_file(tmp_path / "model.json", {**MODEL, **model}))]
    for dataset in datasets:
        arguments += ["--dataset", str(dataset)]
    return main(arguments)


def _record(tmp_path, name):
    return json.loads((tmp_path / "records" / f"{name}.jsonld").read_text(encoding="utf-8"))


def _schema_errors(payload, schema):
    import jsonschema

    validator = jsonschema.Draft202012Validator(
        json.loads((SCHEMAS / schema).read_text()), format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER,
    )
    return [error.message for error in validator.iter_errors(payload)]


def _both_datasets(tmp_path):
    return [_dataset_file(tmp_path, "corpus-a", "fx:a"), _dataset_file(tmp_path, "corpus-b", "fx:b")]


def test_writes_linked_valid_records_without_network(bundle, tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("the export must not open a socket")

    monkeypatch.setattr(socket, "socket", no_network)

    assert _export(bundle, tmp_path, _both_datasets(tmp_path)) == 0

    training = _record(tmp_path, "model")
    datasets = [_record(tmp_path, "corpus-a"), _record(tmp_path, "corpus-b")]
    assert [_schema_errors(record, "sourcelume-0.0.1.schema.json") for record in datasets] == [[], []]
    assert _schema_errors(training, "sourcelume-training-0.0.1.schema.json") == []
    assert {entry["dataset"] for entry in training["trainingData"]} == {record["id"] for record in datasets}
    assert [entry["tokens"] for entry in training["trainingData"]] == [372, 372]


def test_reports_a_missing_field_and_writes_nothing(bundle, tmp_path, capsys):
    datasets = [_dataset_file(tmp_path, "corpus-a", "fx:a", license=None), _dataset_file(tmp_path, "corpus-b", "fx:b")]

    assert _export(bundle, tmp_path, datasets) == 2

    assert "corpus-a.json: missing license" in capsys.readouterr().err
    assert not (tmp_path / "records").exists()


def test_complete_lists_counted_sources_without_a_dataset_file(bundle, tmp_path, capsys):
    assert _export(bundle, tmp_path, []) == 2

    error = capsys.readouterr().err
    assert "no dataset file for fx:a (372 tokens)" in error
    assert "no dataset file for fx:b (372 tokens)" in error
    assert "fx:v" not in error
    assert not (tmp_path / "records").exists()


def test_partial_accepts_a_subset(bundle, tmp_path):
    datasets = [_dataset_file(tmp_path, "corpus-a", "fx:a")]

    assert _export(bundle, tmp_path, datasets, disclosure="partial") == 0

    assert [entry["tokens"] for entry in _record(tmp_path, "model")["trainingData"]] == [372]


def test_undisclosed_omits_training_data(bundle, tmp_path):
    assert _export(bundle, tmp_path, [], disclosure="undisclosed") == 0

    assert "trainingData" not in _record(tmp_path, "model")


def test_undisclosed_still_writes_the_dataset_records_it_was_given(bundle, tmp_path):
    assert _export(bundle, tmp_path, _both_datasets(tmp_path), disclosure="undisclosed") == 0

    assert "trainingData" not in _record(tmp_path, "model")
    assert _record(tmp_path, "corpus-a")["name"] == "Tiny corpus"


def test_an_uncounted_source_gets_a_record_but_no_training_entry(bundle, tmp_path):
    datasets = [*_both_datasets(tmp_path), _dataset_file(tmp_path, "held-out", "fx:v")]

    assert _export(bundle, tmp_path, datasets) == 0

    held_out = _record(tmp_path, "held-out")["id"]
    assert held_out not in [entry["dataset"] for entry in _record(tmp_path, "model")["trainingData"]]


def test_repeated_validation_input_stays_out_of_training_data(tmp_path):
    bundle = _exported_bundle(tmp_path, ["fx:a", "fx:a", "fx:v", "fx:v"], validation_shifts=(13, 13))
    datasets = [_dataset_file(tmp_path, "train", "fx:a"), _dataset_file(tmp_path, "held-out", "fx:v")]

    assert _export(bundle, tmp_path, datasets) == 0
    assert _record(tmp_path, "held-out")["identifier"] == "fx:v"
    train_id = _record(tmp_path, "train")["id"]
    assert _record(tmp_path, "model")["trainingData"] == [{"dataset": train_id, "tokens": 744}]


@pytest.mark.parametrize("overrides, message", [
    ({"source_id": "fx:unknown"}, "fx:unknown"),
    ({"source_id": None}, "source_id"),
])
def test_rejects_a_dataset_file_that_names_no_input(bundle, tmp_path, capsys, overrides, message):
    content = {**DATASET, "source_id": "fx:a", **overrides}
    path = _json_file(tmp_path / "corpus.json", {key: value for key, value in content.items() if value is not None})

    assert _export(bundle, tmp_path, [path], disclosure="partial") == 2

    assert message in capsys.readouterr().err


def test_rejects_training_data_written_into_the_model_file(bundle, tmp_path, capsys):
    entries = [{"source_id": "fx:a", "dataset": "https://example.org/data"}]

    assert _export(bundle, tmp_path, _both_datasets(tmp_path), trainingData=entries) == 2

    assert "model.json: trainingData is built from the dataset files" in capsys.readouterr().err


def test_names_the_dataset_file_with_an_unknown_key(bundle, tmp_path, capsys):
    datasets = [_dataset_file(tmp_path, "corpus-a", "fx:a", licence="typo")]

    assert _export(bundle, tmp_path, datasets, disclosure="partial") == 2

    assert "corpus-a.json: unknown Sourcelume metadata: licence" in capsys.readouterr().err


def test_sharded_dataset_has_one_training_entry_and_one_digest_per_file(tmp_path):
    bundle = _exported_bundle(tmp_path, ["fx:corpus", "fx:corpus", "fx:v"])
    urls = {
        hashlib.sha256((tmp_path / name).read_bytes()).hexdigest(): f"https://example.org/{name}"
        for name in ("a.jsonl", "b.jsonl")
    }
    dataset = _dataset_file(tmp_path, "corpus", "fx:corpus", contentUrls=urls)
    assert _export(bundle, tmp_path, [dataset]) == 0

    corpus = _record(tmp_path, "corpus")
    training = _record(tmp_path, "model")
    assert _schema_errors(corpus, "sourcelume-0.0.1.schema.json") == []
    assert _schema_errors(training, "sourcelume-training-0.0.1.schema.json") == []
    assert corpus["distribution"] == [
        {"sha256": digest, "contentUrl": urls[digest]} for digest in sorted(urls)
    ]
    assert training["trainingData"] == [{"dataset": corpus["id"], "tokens": 744}]


@pytest.mark.parametrize("validation_shift", [13, 0], ids=["distinct-files", "identical-files"])
def test_rejects_a_source_id_shared_by_training_and_validation(tmp_path, capsys, validation_shift):
    shared = _exported_bundle(tmp_path, ["fx:a", "fx:b", "fx:a"], validation_shifts=(validation_shift,))

    assert _export(shared, tmp_path, _both_datasets(tmp_path)) == 2

    assert "cannot identify source_id fx:a as training-only shards" in capsys.readouterr().err
    assert not (tmp_path / "records").exists()


@pytest.mark.parametrize("validation", [
    None, {}, {"source_document_counts": {}},
    {"source_document_counts": {"fx:v": 1}, "source_target_counts": {"fx:a": 1}},
])
def test_missing_or_conflicting_validation_evidence_rejects_grouping(tmp_path, capsys, validation):
    inputs = [make_record("input", {"source_id": "fx:a", "content_sha256": c * 64}) for c in "ab"]
    prep = make_record("preparation", {
        "sources": [item["id"] for item in inputs], "tokenizer": {}, "settings": {},
        "split": "train+validation",
        "splits": {"train": {"source_document_counts": {"fx:a": 2}}, "validation": validation},
    })
    run = make_record("run", {
        "run_id": "run", "status": "completed", "segments": [],
        "input_records": [r["id"] for r in [*inputs, prep]],
        "actual_target_accounting": {"source_target_counts": {"fx:a": 2}},
    })
    build_bundle_manifest(tmp_path / "bundle", records=[*inputs, prep, run])
    dataset = _dataset_file(tmp_path, "corpus", "fx:a", origin="https://example.org/a")
    assert _export(tmp_path / "bundle", tmp_path, [dataset]) == 2
    assert "training-only" in capsys.readouterr().err
    assert not (tmp_path / "records").exists()


def test_rejects_a_modified_bundle(bundle, tmp_path, capsys):
    modified = Path(shutil.copytree(bundle, tmp_path / "modified"))
    with (modified / "config.json").open("a", encoding="utf-8") as config:
        config.write(" ")

    assert _export(modified, tmp_path, _both_datasets(tmp_path)) == 2

    assert "config.json" in capsys.readouterr().err
    assert not (tmp_path / "records").exists()


def test_refuses_an_existing_output_directory(bundle, tmp_path, capsys):
    (tmp_path / "records").mkdir()

    assert _export(bundle, tmp_path, _both_datasets(tmp_path)) == 2

    assert "already exists" in capsys.readouterr().err
    assert list((tmp_path / "records").iterdir()) == []


def test_refuses_two_input_files_with_the_same_stem(bundle, tmp_path, capsys):
    (tmp_path / "other").mkdir()
    datasets = [_dataset_file(tmp_path / "other", "model", "fx:a")]

    assert _export(bundle, tmp_path, datasets, disclosure="partial") == 2

    assert "model.jsonld" in capsys.readouterr().err


@pytest.mark.parametrize("disclosure", ["Complete", ["complete"]])
def test_rejects_an_unknown_disclosure(bundle, tmp_path, capsys, disclosure):
    assert _export(bundle, tmp_path, [], disclosure=disclosure) == 2

    assert "model.json: disclosure must be one of" in capsys.readouterr().err


def test_rejects_content_urls_that_are_not_an_object(bundle, tmp_path, capsys):
    assert _export(bundle, tmp_path, _both_datasets(tmp_path), contentUrls=["config.json"]) == 2

    assert "model.json: contentUrls must be an object" in capsys.readouterr().err


@pytest.mark.parametrize("source_id, disclosure", [("fx:a", "undisclosed"), ("fx:v", "partial")])
def test_rejects_a_phase_that_would_be_dropped(bundle, tmp_path, capsys, source_id, disclosure):
    datasets = [_dataset_file(tmp_path, "corpus", source_id, phase="evaluation")]
    if source_id != "fx:a":
        datasets.append(_dataset_file(tmp_path, "trained-on", "fx:a"))

    assert _export(bundle, tmp_path, datasets, disclosure=disclosure) == 2

    assert "corpus.json: phase would be lost" in capsys.readouterr().err


def test_reports_what_the_records_leave_out(bundle, tmp_path, capsys):
    assert _export(bundle, tmp_path, _both_datasets(tmp_path)) == 0

    records = {record["file"]: record for record in json.loads(capsys.readouterr().out)["records"]}
    assert "source_revision" in records["corpus-a.jsonld"]["lossy_fields"]
    assert "policy_decision" in records["model.jsonld"]["unsupported_fields"]


def test_rejects_two_dataset_files_for_one_source(bundle, tmp_path, capsys):
    datasets = [_dataset_file(tmp_path, "first", "fx:v"), _dataset_file(tmp_path, "second", "fx:v")]
    datasets.append(_dataset_file(tmp_path, "trained-on", "fx:a"))

    assert _export(bundle, tmp_path, datasets, disclosure="partial") == 2

    assert "first.json and second.json both name the source_id fx:v" in capsys.readouterr().err


def test_refuses_names_that_differ_only_in_case(bundle, tmp_path, capsys):
    (tmp_path / "other").mkdir()
    datasets = [_dataset_file(tmp_path / "other", "Model", "fx:a")]

    assert _export(bundle, tmp_path, datasets, disclosure="partial") == 2

    assert "two input files would write" in capsys.readouterr().err


def test_leaves_nothing_behind_when_a_write_fails(bundle, tmp_path):
    too_long_once_renamed = "x" * 250
    datasets = [_dataset_file(tmp_path, "corpus-a", "fx:a"), _dataset_file(tmp_path, too_long_once_renamed, "fx:b")]

    assert _export(bundle, tmp_path, datasets) == 2

    assert not (tmp_path / "records").exists()
    assert not [path for path in tmp_path.iterdir() if path.is_dir()]


def test_refuses_an_output_inside_the_bundle(bundle, tmp_path, capsys):
    copy = Path(shutil.copytree(bundle, tmp_path / "copy"))

    assert _export(copy, tmp_path, _both_datasets(tmp_path), output=copy / "records") == 2

    assert "inside the bundle" in capsys.readouterr().err
    assert not (copy / "records").exists()


def test_names_the_model_file_with_an_unknown_key(bundle, tmp_path, capsys):
    assert _export(bundle, tmp_path, _both_datasets(tmp_path), disclosur="complete") == 2

    assert "model.json: unknown Sourcelume training metadata: disclosur" in capsys.readouterr().err


def test_names_the_file_with_invalid_json(bundle, tmp_path, capsys):
    broken = tmp_path / "corpus.json"
    broken.write_text("{", encoding="utf-8")

    assert _export(bundle, tmp_path, [broken], disclosure="partial") == 2

    assert "corpus.json: invalid JSON" in capsys.readouterr().err


def test_explains_that_a_bundle_without_a_training_run_cannot_be_exported(tmp_path, capsys):
    imported = tmp_path / "imported"
    imported.mkdir()
    (imported / "config.json").write_text("{}", encoding="utf-8")
    build_bundle_manifest(imported, records=[])

    assert _export(imported, tmp_path, []) == 2

    assert "the bundle has no training run" in capsys.readouterr().err


def test_refuses_an_output_inside_the_bundle_spelled_differently(bundle, tmp_path, capsys):
    copy = Path(shutil.copytree(bundle, tmp_path / "copy"))
    if not (tmp_path / "COPY").exists():
        pytest.skip("needs a case-insensitive file system")

    assert _export(copy, tmp_path, _both_datasets(tmp_path), output=tmp_path / "COPY" / "records") == 2

    assert "inside the bundle" in capsys.readouterr().err
    assert not (copy / "records").exists()


def test_never_lets_one_record_replace_another(bundle, tmp_path, capsys):
    # The same letter composed and decomposed: one file on some file systems, two on others.
    datasets = []
    for folder, stem, source_id in [("one", "corpus-\u00e9", "fx:a"), ("two", "corpus-e\u0301", "fx:b")]:
        (tmp_path / folder).mkdir()
        datasets.append(_dataset_file(tmp_path / folder, stem, source_id))

    code = _export(bundle, tmp_path, datasets)

    if code == 0:
        assert len(list((tmp_path / "records").iterdir())) == 3
    else:
        assert "two input files would write" in capsys.readouterr().err
        assert not (tmp_path / "records").exists()


@pytest.mark.parametrize("phase", [False, 0])
def test_rejects_a_phase_that_would_be_dropped_whatever_its_type(bundle, tmp_path, capsys, phase):
    datasets = [_dataset_file(tmp_path, "corpus", "fx:v", phase=phase), _dataset_file(tmp_path, "trained-on", "fx:a")]

    assert _export(bundle, tmp_path, datasets, disclosure="partial") == 2

    assert "corpus.json: phase would be lost" in capsys.readouterr().err


def test_rejects_false_content_urls(bundle, tmp_path, capsys):
    assert _export(bundle, tmp_path, _both_datasets(tmp_path), contentUrls=False) == 2

    assert "model.json: contentUrls must be an object" in capsys.readouterr().err


@pytest.mark.parametrize(
    "accounting, message",
    [
        (None, "actual_target_accounting must be an object"),
        ([], "actual_target_accounting must be an object"),
        ({"source_target_counts": None}, "source_target_counts must be an object"),
    ],
)
def test_rejects_unreadable_token_accounting(tmp_path, capsys, accounting, message):
    handmade = tmp_path / "handmade"
    handmade.mkdir()
    (handmade / "config.json").write_text("{}", encoding="utf-8")
    run = {"run_id": "r1", "status": "completed", "segments": [], "actual_target_accounting": accounting}
    build_bundle_manifest(handmade, records=[make_record("run", run)])

    assert _export(handmade, tmp_path, []) == 2

    assert message in capsys.readouterr().err
    assert not (tmp_path / "records").exists()


@pytest.mark.parametrize("input_records", [None, 5, [["nested"]]])
def test_rejects_unreadable_input_references(tmp_path, capsys, input_records):
    handmade = tmp_path / "handmade"
    handmade.mkdir()
    (handmade / "config.json").write_text("{}", encoding="utf-8")
    run = {"run_id": "r1", "status": "completed", "segments": [], "input_records": input_records}
    build_bundle_manifest(handmade, records=[make_record("run", run)])

    assert _export(handmade, tmp_path, []) == 2

    assert "input_records must be a list of record IDs" in capsys.readouterr().err
    assert not (tmp_path / "records").exists()


@pytest.mark.parametrize("input_records", [None, 5, [["nested"]]])
def test_blames_unreadable_input_references_on_the_bundle(tmp_path, capsys, input_records):
    handmade = tmp_path / "handmade"
    handmade.mkdir()
    (handmade / "config.json").write_text("{}", encoding="utf-8")
    corpus = make_record("input", {"source_id": "fx:a", "content_sha256": "a" * 64})
    run = {"run_id": "r1", "status": "completed", "segments": [], "input_records": input_records}
    build_bundle_manifest(handmade, records=[corpus, make_record("run", run)])
    dataset = _dataset_file(tmp_path, "corpus", "fx:a", origin="https://example.org/a")

    assert _export(handmade, tmp_path, [dataset], disclosure="partial") == 2

    assert capsys.readouterr().err == "frontrange: error: input_records must be a list of record IDs\n"


def test_treats_an_empty_content_urls_object_as_not_stated(bundle, tmp_path):
    datasets = [_dataset_file(tmp_path, "corpus", "fx:a", contentUrls={})]

    assert _export(bundle, tmp_path, datasets, disclosure="partial") == 0

    assert "distribution" not in _record(tmp_path, "corpus")
