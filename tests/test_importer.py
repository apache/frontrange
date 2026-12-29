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

"""Offline import and scoring contracts for native Hugging Face models."""
from fnmatch import fnmatchcase
import json
import shutil

import pytest

from frontrange.bench.scoring import load_scorer
from frontrange.cli import main
from frontrange.config import model_recipe
from frontrange.importer import import_model
from frontrange.model import build_model
from frontrange.provenance import build_bundle_manifest, sha256_file, verify_bundle
from frontrange.tokenizer import TinyWordLevelTokenizer

pytestmark = pytest.mark.acceptance


def make_model(root, arch="llama", sharded=False):
    model = build_model(model_recipe("tiny", arch).model, seed=17).eval()
    model.save_pretrained(root, safe_serialization=True, max_shard_size="5KB" if sharded else "1GB")
    TinyWordLevelTokenizer().save_pretrained(root)
    return model


@pytest.fixture
def source(tmp_path):
    src = tmp_path / "source"
    make_model(src)
    return src


def add_versioned_config(source, filename="config.4.0.0.json", **overrides):
    config = source / "config.json"
    fields = json.loads(config.read_text())
    versioned = source / filename
    versioned.write_text(json.dumps({**fields, **overrides}))
    config.write_text(json.dumps({**fields, "configuration_files": [versioned.name]}))
    return versioned


def records(root):
    files = (root / "provenance/records").glob("*.json")
    return {r["type"]: r for r in (json.loads(path.read_text()) for path in files)}


@pytest.mark.parametrize("arch", ["llama", "gpt2", "gpt2-legacy", "qwen3"])
def test_portable_import(tmp_path, arch, monkeypatch):
    import torch
    from transformers import AutoTokenizer

    monkeypatch.chdir(tmp_path)
    (tmp_path / "models").symlink_to(tmp_path, target_is_directory=True)
    src, out = tmp_path / "source", tmp_path / "bundle"
    model = make_model(src, arch.removesuffix("-legacy"), sharded=arch == "qwen3")
    if arch == "gpt2-legacy":
        from safetensors.torch import load_file, save_file

        weights = src / "model.safetensors"
        tensors = {k.removeprefix("transformer."): v for k, v in load_file(weights).items()}
        n = model.config.n_positions
        for i in range(model.config.n_layer):
            tensors[f"h.{i}.attn.bias"] = torch.ones(1, 1, n, n, dtype=torch.uint8).tril()
        save_file(tensors, weights, metadata={"format": "pt"})
    original = AutoTokenizer.from_pretrained(src)
    (src / "unrelated.py").write_text("raise AssertionError")
    assert main(["import", "--model", str(src), "--output", "models/bundle", "--offline"]) == 0
    assert not (out / "unrelated.py").exists()
    for path in src.glob("*.safetensors"):
        assert sha256_file(path) == sha256_file(out / path.name)

    shutil.rmtree(src)
    out = out.rename(tmp_path / "moved")
    evidence = records(out)
    assert evidence["input"]["upstream_training_data"] == "unknown"
    assert evidence["artifact"]["input_records"] == [evidence["input"]["id"]]
    assert evidence["artifact"]["validation"] == "structural"
    scorer = load_scorer(f"hf:{out}")
    assert scorer.identity["provenance"] == verify_bundle(out).artifact_id
    assert scorer.prefix_token == original.bos_token_id
    ids = original("w1 w2 w3", return_tensors="pt").input_ids
    with torch.inference_mode():
        torch.testing.assert_close(model(ids).logits, scorer.model(ids).logits, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("case, message", [
    ("ambiguous", "ambiguous layout"),
    ("missing", "missing model file"),
    ("invalid-index", "invalid shard name"),
    ("missing-metadata", "metadata"),
])
def test_invalid_shards(tmp_path, case, message):
    src = tmp_path / "source"
    make_model(src, sharded=True)
    shard = next(src.glob("*.safetensors"))
    if case == "ambiguous":
        shutil.copyfile(shard, src / "model.safetensors")
    elif case == "missing":
        shard.unlink()
    else:
        index = src / "model.safetensors.index.json"
        fields = json.loads(index.read_text())
        if case == "missing-metadata":
            del fields["metadata"]
        else:
            fields["weight_map"]["x"] = "../other.safetensors"
        index.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match=message):
        import_model(str(src), tmp_path / "out")
    assert set(tmp_path.iterdir()) == {src}


@pytest.mark.parametrize("case, message", [
    ("corrupt", "invalid weights"),
    ("shape", "unexpected tensor"),
    ("dtype", "unsupported dtype I8"),
    ("missing-key", "missing model tensor"),
    ("metadata", "safetensors metadata"),
])
def test_invalid_weights(source, tmp_path, case, message):
    import torch
    from safetensors.torch import load_file, save_file

    weights = source / "model.safetensors"
    if case == "corrupt":
        weights.write_bytes(b"invalid")
    else:
        tensors = load_file(weights)
        key = "model.layers.0.input_layernorm.weight"
        if case == "shape":
            tensors[key] = tensors[key][:1]
        elif case == "dtype":
            tensors[key] = tensors[key].to(torch.int8)
        elif case == "missing-key":
            del tensors[key]
        save_file(tensors, weights, metadata={"format": "invalid"} if case == "metadata" else None)
    with pytest.raises(ValueError, match=message):
        import_model(str(source), tmp_path / "out")
    assert set(tmp_path.iterdir()) == {source}


@pytest.mark.parametrize("fields, message", [
    ({"model_type": "unknown"}, "unsupported model type"),
    ({"architectures": "LlamaForCausalLM"}, "architectures must be a list"),
    ({"architectures": ["GPT2LMHeadModel"]}, "architecture conflicts"),
    ({"configuration_files": ["model.safetensors"]}, "invalid configuration filename"),
    ({"num_key_value_heads": 3}, "num_key_value_heads"),
])
def test_invalid_config(source, tmp_path, fields, message):
    config = source / "config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), **fields}))
    with pytest.raises(ValueError, match=message):
        import_model(str(source), tmp_path / "out")


@pytest.mark.parametrize("missing", [False, True])
def test_invalid_tokenizer_cli_error(tmp_path, capsys, missing):
    source = tmp_path / "source"
    make_model(source, "qwen3")
    if missing:
        for path in source.glob("*token*"):
            path.unlink()
    else:
        (source / "tokenizer.json").write_text("{}")
    out = tmp_path / "out"
    assert main(["import", "--model", str(source), "--output", str(out)]) == 2
    assert "invalid tokenizer" in capsys.readouterr().err
    assert not out.exists()


def test_existing_output_is_untouched(source, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep").write_text("original")
    with pytest.raises(FileExistsError):
        import_model(str(source), out)
    assert (out / "keep").read_text() == "original"


def test_copy_must_match_source(source, tmp_path, monkeypatch):
    from frontrange.importer import _copy_file

    (source / "README.md").write_text("original")

    def bad_copy(src, dest, cache_digest):
        digest = _copy_file(src, dest, cache_digest)
        if dest.name == "README.md":
            dest.write_text("modified")
        return digest

    monkeypatch.setattr("frontrange.importer._copy_file", bad_copy)
    with pytest.raises(ValueError, match="copied files do not match"):
        import_model(str(source), tmp_path / "out")
    assert set(tmp_path.iterdir()) == {source}


@pytest.mark.parametrize("filename", ["adapter_config.json", "adapter_model.safetensors"])
def test_mixed_adapter_directory_is_rejected(source, tmp_path, filename):
    (source / filename).touch()
    with pytest.raises(ValueError, match="adapter"):
        import_model(str(source), tmp_path / "out")


def test_hub_revision_and_lineage(source, tmp_path, monkeypatch):
    import huggingface_hub
    from huggingface_hub.utils import filter_repo_objects

    versioned = add_versioned_config(source, rms_norm_eps=0.1)
    snapshot = tmp_path / ("a" * 40)

    def download(repo_id, *, revision, local_files_only, allow_patterns):
        assert (repo_id, revision, local_files_only) == ("org/model", "v1", True)
        assert {"provenance-manifest.json", "trashpanda-provenance.json", "adapter_config.json"} <= set(allow_patterns)
        assert any(fnmatchcase("tokenizer.4.0.0.json", pattern) for pattern in allow_patterns)
        snapshot.mkdir()
        for path in filter_repo_objects(source.iterdir(), allow_patterns=allow_patterns, key=lambda p: p.name):
            shutil.copyfile(path, snapshot / path.name)
        return str(snapshot)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    out = tmp_path / "out"
    assert main(["import", "--model", "org/model", "--revision", "v1", "--offline", "--output", str(out)]) == 0
    assert (out / versioned.name).read_bytes() == versioned.read_bytes()
    record = records(out)["input"]
    assert record["source_id"] == "hf:org/model"
    assert record["requested_revision"] == "v1"
    assert record["resolved_revision"] == snapshot.name
    assert str(tmp_path) not in json.dumps(record)


def test_wrong_pinned_commit(tmp_path, monkeypatch):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda **kwargs: str(tmp_path / ("b" * 40)))
    with pytest.raises(ValueError, match="does not match requested commit"):
        import_model("org/model", tmp_path / "out", revision="a" * 40, offline=True)


def test_export_already_has_lineage(tmp_path):
    from frontrange.export import export_hf

    src = tmp_path / "export"
    config = model_recipe("tiny", "llama")
    export_hf(build_model(config.model), src, config=config)
    with pytest.raises(ValueError, match="Front Range evidence"):
        import_model(str(src), tmp_path / "out")
    assert verify_bundle(src).ok


@pytest.mark.parametrize("change", ["weights", "manifest", "record"])
def test_bench_checks_bundle_before_loading(tmp_path, monkeypatch, change):
    from transformers import AutoModelForCausalLM

    src, out = tmp_path / "src", tmp_path / "out"
    model = make_model(src)
    import_model(str(src), out)
    if change == "weights":
        model.get_input_embeddings().weight.detach().add_(1)
        model.save_pretrained(out)
    elif change == "manifest":
        (out / "provenance-manifest.json").unlink()
    else:
        next((out / "provenance/records").glob("*.json")).unlink()

    def unexpected_load(*args, **kwargs):
        pytest.fail("attempted to load an invalid bundle")

    monkeypatch.setattr(AutoModelForCausalLM, "from_pretrained", unexpected_load)
    with pytest.raises(ValueError, match="bundle"):
        load_scorer(f"hf:{out}")


def test_named_templates_and_tokenization(source, tmp_path):
    from transformers import AutoTokenizer

    original = AutoTokenizer.from_pretrained(source)
    original.chat_template = {"default": "default", "tool_use": "tools"}
    original.save_pretrained(source)
    result = import_model(str(source), tmp_path / "out")
    loaded = AutoTokenizer.from_pretrained(result.path, local_files_only=True)
    assert loaded.chat_template == original.chat_template
    assert loaded.encode("w1 w3 w8") == original.encode("w1 w3 w8")


def test_versioned_tokenizer_survives_move(source, tmp_path):
    from transformers import AutoTokenizer

    versioned = source / "tokenizer.4.0.0.json"
    tokenizer = json.loads((source / "tokenizer.json").read_text())
    vocab = tokenizer["model"]["vocab"]
    vocab["w1"], vocab["w2"] = vocab["w2"], vocab["w1"]
    versioned.write_text(json.dumps(tokenizer))
    config = source / "tokenizer_config.json"
    config.write_text(json.dumps({**json.loads(config.read_text()), "fast_tokenizer_files": [versioned.name]}))
    expected = AutoTokenizer.from_pretrained(source).encode("w1 w2")
    assert expected == [5, 4]

    bundle = import_model(str(source), tmp_path / "out")
    shutil.rmtree(source)
    moved = bundle.path.rename(tmp_path / "moved")
    assert AutoTokenizer.from_pretrained(moved, local_files_only=True).encode("w1 w2") == expected


def test_versioned_config_survives_move(source, tmp_path):
    import torch

    versioned = add_versioned_config(source, rms_norm_eps=0.1)

    def predict(scorer):
        assert scorer.model.config.rms_norm_eps == 0.1
        ids = scorer.tokenizer("w1 w2 w3", return_tensors="pt").input_ids
        with torch.inference_mode():
            return ids, scorer.model(ids).logits

    expected = predict(load_scorer(f"hf:{source}"))
    bundle = import_model(str(source), tmp_path / "out", offline=True)
    shutil.rmtree(source)
    moved = bundle.path.rename(tmp_path / "moved")
    scorer = load_scorer(f"hf:{moved}")
    assert scorer.identity["provenance"] == bundle.artifact_id
    torch.testing.assert_close(predict(scorer), expected, atol=1e-6, rtol=1e-5)
    (moved / versioned.name).write_text("{}")
    assert not verify_bundle(moved).ok


@pytest.mark.parametrize("filename, fields, message", [
    ("config.4.0.0.json", {"architectures": ["GPT2LMHeadModel"]}, "architecture conflicts"),
    ("config.99.0.0.json", {"architectures": ["GPT2LMHeadModel"]}, "architecture conflicts"),
    ("config.99.0.0.json", {"model_type": "gpt2"}, "model_type"),
])
def test_versioned_config_declarations_are_checked(source, tmp_path, filename, fields, message):
    add_versioned_config(source, filename, **fields)
    with pytest.raises(ValueError, match=message):
        import_model(str(source), tmp_path / "out")


def test_local_cache_snapshot(tmp_path):
    repo = tmp_path / "models--org--model"
    src = repo / "snapshots" / ("a" * 40)
    make_model(src)
    (repo / "blobs").mkdir()
    weights = src / "model.safetensors"
    blob = weights.rename(repo / "blobs" / sha256_file(weights))
    weights.symlink_to(blob)
    out = tmp_path / "out"
    import_model(str(src), out, offline=True)
    assert not (out / weights.name).is_symlink()
    assert records(out)["input"]["source"] == "local"
    assert records(out)["input"]["cache_digests_checked"] == 1
    assert sha256_file(blob) == sha256_file(out / weights.name)
    data = bytearray(blob.read_bytes())
    data[-1] ^= 1
    blob.write_bytes(data)
    with pytest.raises(ValueError, match="cache digest"):
        import_model(str(src), tmp_path / "modified")
    weights.unlink()
    weights.symlink_to(out / weights.name)
    with pytest.raises(ValueError, match="external model file"):
        import_model(str(src), tmp_path / "external")


def test_inferred_architecture_and_stable_local_identity(source, tmp_path):
    config = source / "config.json"
    fields = json.loads(config.read_text())
    del fields["architectures"]
    config.write_text(json.dumps(fields))
    a = import_model(str(source), tmp_path / "out-a")
    b = import_model(str(source.rename(tmp_path / "second")), tmp_path / "out-b")
    assert a.architecture == "LlamaForCausalLM"
    assert a.artifact_id == b.artifact_id


def test_added_token_requires_embedding_row(source, tmp_path):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(source)
    tokenizer.add_tokens(["extra-word"])
    tokenizer.save_pretrained(source)
    with pytest.raises(ValueError, match="embedding"):
        import_model(str(source), tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("filename, changes, error", [
    # Transformers 4 detects this at tensor validation, 5 at config construction.
    ("config.json", {"num_attention_heads": 3}, ("invalid model configuration", "unexpected tensor")),
    ("generation_config.json", {"num_beams": 1, "do_sample": False, "num_return_sequences": 3},
     ("invalid generation configuration",)),
])
def test_invalid_settings_cli(source, tmp_path, capsys, filename, changes, error):
    path = source / filename
    path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))
    out = tmp_path / "out"
    assert main(["import", "--model", str(source), "--output", str(out)]) == 2
    assert capsys.readouterr().err.startswith(tuple(f"frontrange: error: {msg}" for msg in error))
    assert not out.exists()


def test_generic_manifest_preserves_bos(source):
    manifest = build_bundle_manifest(source)
    scorer = load_scorer(f"hf:{source}")
    assert scorer.identity["provenance"] == manifest["artifact_id"]
    assert scorer.prefix_token == scorer.tokenizer.bos_token_id


def test_bench_prefers_literal_local_path_with_at(source, tmp_path):
    requested = import_model(str(source), tmp_path / "source@v2")
    scorer = load_scorer(f"hf:{requested.path}")
    assert scorer.identity["provenance"] == requested.artifact_id
    with pytest.raises(ValueError, match="does not exist"):
        load_scorer(f"hf:{source}@missing")


def test_bench_cannot_write_into_bundle(source, tmp_path):
    from frontrange.bench.runner import run

    root = import_model(str(source), tmp_path / "model").path
    external = tmp_path / "external"
    external.mkdir()
    (external / "items").symlink_to(root, target_is_directory=True)
    for output in (root, root / "results", external):
        with pytest.raises(ValueError, match="outside"):
            run(f"hf:{root}", ["probes"], output, limit=1)
    assert not (root / "items").exists() and not (root / "results").exists()
    assert verify_bundle(root).ok


def test_bench_replaces_hardlinked_outputs(source, tmp_path):
    from frontrange.bench.runner import load_items, load_result, run

    bundle = import_model(str(source), tmp_path / "model")
    output = tmp_path / "results"
    (output / "items").mkdir(parents=True)
    (output / "result.json").hardlink_to(bundle.path / "config.json")
    (output / "items/probes.jsonl").hardlink_to(bundle.path / "tokenizer.json")

    run(f"hf:{bundle.path}", ["probes"], output, options={"max_new_tokens": 1})
    assert verify_bundle(bundle.path).ok
    assert load_result(output)["model"]["provenance"] == bundle.artifact_id
    assert load_items(output, "probes")
