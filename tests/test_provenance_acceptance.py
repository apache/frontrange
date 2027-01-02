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

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from frontrange.checkpoint import list_checkpoints
from frontrange.cli import main
from frontrange.config import model_recipe
from frontrange.data import SequenceReader
from frontrange.evaluate import evaluate
from frontrange.export import export_checkpoint
from frontrange.prepare import prepare_splits
from frontrange.provenance import inspect_bundle, validate_record, verify_bundle
from frontrange.tokenizer import TinyWordLevelTokenizer
from frontrange.train import train

from .conftest import run_cli
from .helpers import make_prepared_fixture


pytestmark = pytest.mark.acceptance


@pytest.fixture
def evaluation_run(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "train.jsonl"
    source.write_text(json.dumps({"text": "w1 " * 256}) + "\n", encoding="utf-8")
    data = tmp_path / "training"
    prepare_splits(data, train_path=source)
    result = train(
        model_recipe("tiny", "llama"), SequenceReader(data), checkpoint_dir=tmp_path / "run", max_steps=1
    )
    assert result.checkpoint is not None
    return result.checkpoint, data


def test_cli_evaluation_writes_provenance_without_changing_metrics(tmp_path: Path, evaluation_run):
    checkpoint, _ = evaluation_run
    eval_data = make_prepared_fixture(tmp_path / "evaluation", offset=7)
    command = (
        "evaluate", "--checkpoint", checkpoint, "--data", eval_data,
        "--batch-size", "2", "--max-batches", "1", "--device", "cpu",
    )

    original = run_cli(*command)
    output = tmp_path / "results" / "evaluation.json"
    recorded = run_cli(*command, "--provenance-output", output)

    assert recorded.stdout == original.stdout
    metrics = json.loads(original.stdout)
    assert set(metrics) == {"loss", "perplexity", "perplexity_overflow", "tokens", "batches"}
    assert metrics["tokens"] == 62
    assert metrics["batches"] == 1

    record = validate_record(json.loads(output.read_text(encoding="utf-8")), expected_type="evaluation")
    assert record["model_identity"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest = json.loads((eval_data / "manifest.json").read_text(encoding="utf-8"))
    assert record["input_identity"] == manifest["identity"]
    assert record["split"] == "validation"
    assert record["settings"] == {"batch_size": 2, "max_batches": 1, "device": "cpu"}
    assert record["counts"] == {"tokens": metrics["tokens"], "batches": metrics["batches"]}
    assert record["metrics"] == {key: metrics[key] for key in ("loss", "perplexity", "perplexity_overflow")}


def test_cli_evaluation_records_train_fallback_without_manifest_identity(tmp_path: Path, evaluation_run):
    checkpoint, data = evaluation_run
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_identity = manifest.pop("identity")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    output = tmp_path / "evaluation.json"
    run_cli(
        "evaluate", "--checkpoint", checkpoint, "--data", data,
        "--split", "validation", "--provenance-output", output,
    )

    record = validate_record(json.loads(output.read_text(encoding="utf-8")), expected_type="evaluation")
    assert record["split"] == "train"
    assert record["input_identity"] == expected_identity


@pytest.mark.parametrize("target", ["checkpoint", "existing_record"])
def test_cli_evaluation_refuses_to_overwrite_files(tmp_path: Path, evaluation_run, target, capsys):
    checkpoint, data = evaluation_run
    output = checkpoint
    if target == "existing_record":
        output = tmp_path / "evaluation.json"
        output.write_bytes(b'{"existing":true}\n')
    original = output.read_bytes()

    status = main([
        "evaluate", "--checkpoint", str(checkpoint), "--data", str(data),
        "--provenance-output", str(output),
    ])

    captured = capsys.readouterr()
    assert status == 2
    assert captured.out == ""
    assert str(output) in captured.err
    assert output.read_bytes() == original
    assert not list(output.parent.glob(f".{output.name}.tmp-*"))


def test_cli_evaluation_rejects_replaced_checkpoint(tmp_path: Path, evaluation_run, monkeypatch, capsys):
    checkpoint, data = evaluation_run
    output = tmp_path / "evaluation.json"

    def evaluate_and_replace(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(b"different checkpoint")
        replacement.replace(checkpoint)
        return result

    monkeypatch.setattr("frontrange.evaluate.evaluate", evaluate_and_replace)
    status = main([
        "evaluate", "--checkpoint", str(checkpoint), "--data", str(data),
        "--provenance-output", str(output),
    ])

    captured = capsys.readouterr()
    assert status == 2
    assert captured.out == ""
    assert "checkpoint changed during evaluation" in captured.err
    assert not output.exists()


def test_real_training_export_contains_reconciled_lineage_and_detects_each_corruption(tmp_path: Path):
    prepared = make_prepared_fixture(tmp_path / "input")
    config = model_recipe("tiny", "llama")
    result = train(config, SequenceReader(prepared), checkpoint_dir=tmp_path / "run", max_steps=3)
    assert result.checkpoint is not None
    exported = export_checkpoint(result.checkpoint, tmp_path / "export")
    valid = verify_bundle(exported)
    assert valid.ok
    manifest = json.loads((exported / "provenance-manifest.json").read_text(encoding="utf-8"))
    records = [json.loads((exported / "provenance" / "records" / f"{item['id']}.json").read_text(encoding="utf-8")) for item in manifest["records"]]
    kinds = {record["type"] for record in records}
    assert {"input", "preparation", "execution_segment", "run", "artifact"} <= kinds
    run = next(record for record in records if record["type"] == "run")
    assert run["actual_target_accounting"]["committed_targets"] == result.state.consumed_tokens
    assert sum(run["actual_target_accounting"]["source_target_counts"].values()) == result.state.consumed_tokens

    cases = {
        "payload": lambda: (exported / "config.json").write_text('{"tampered":true}\n', encoding="utf-8"),
        "record": lambda: (next((exported / "provenance" / "records").glob("*.json"))).write_text("{}\n", encoding="utf-8"),
        "missing": lambda: (exported / "provenance" / "records" / "missing.json").unlink(missing_ok=True),
    }
    for name, mutate in cases.items():
        fresh = tmp_path / name
        import shutil
        shutil.copytree(exported, fresh)
        if name == "missing":
            manifest = json.loads((fresh / "provenance-manifest.json").read_text(encoding="utf-8"))
            reference = manifest["records"][0]
            (fresh / "provenance" / "records" / f"{reference['id']}.json").unlink()
        else:
            mutate_path = (fresh / "config.json") if name == "payload" else next((fresh / "provenance" / "records").glob("*.json"))
            mutate_path.write_text("{}\n", encoding="utf-8")
        assert not verify_bundle(fresh).ok, name


def test_export_relocates_without_training_files(tmp_path: Path):
    prepared = make_prepared_fixture(tmp_path / "input")
    result = train(model_recipe("tiny", "gpt2"), SequenceReader(prepared), checkpoint_dir=tmp_path / "run", max_steps=3)
    exported = export_checkpoint(result.checkpoint, tmp_path / "export")
    relocated = tmp_path / "relocated"
    import shutil
    shutil.copytree(exported, relocated)
    shutil.rmtree(tmp_path / "input")
    shutil.rmtree(tmp_path / "run")
    assert verify_bundle(relocated).ok
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(relocated, local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(relocated, local_files_only=True, trust_remote_code=False)
    assert model.config.model_type == "gpt2"
    assert tokenizer.vocab_size == 32
