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

"""Import native Hugging Face snapshots without reserializing their weights."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Iterator

from safetensors import SafetensorError, safe_open

from .config import MODEL_ARCHITECTURES
from .provenance import (
    COMPAT_MANIFEST_NAME, MANIFEST_NAME, SIGNATURE_NAME,
    build_bundle_manifest, make_record, parse_json, record_identity, verify_bundle,
)

if TYPE_CHECKING:
    from transformers import PreTrainedModel

_INDEX = "model.safetensors.index.json"
_FILE_PATTERNS = (
    # Keep version selection in Transformers, including on a different host.
    "config.[0-9]*.json", "config.[vV][0-9]*.json",
    "tokenizer.[0-9]*.json", "tokenizer.[vV][0-9]*.json",
    "additional_chat_templates/*.jinja", "chat_templates/*.jinja",
)
_MARKERS = (MANIFEST_NAME, COMPAT_MANIFEST_NAME, SIGNATURE_NAME)
_ADAPTERS = ("adapter_config.json", "adapter_model.safetensors", "adapter_model.bin")
_FILES = (
    "vocab.txt", "spiece.model", "sentencepiece.bpe.model",
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "tokenizer.model", "vocab.json", "merges.txt",
    "added_tokens.json", "chat_template.jinja", "README.md", "LICENSE", "LICENSE.md",
    "LICENSE.txt", "NOTICE", "USE_POLICY.md",
)


class ModelImportError(ValueError):
    """The source cannot be imported as a standalone model."""


@dataclass(frozen=True)
class ImportResult:
    path: Path
    model_id: str
    architecture: str
    revision: str | None
    artifact_id: str
    total_bytes: int


def import_model(model: str, output_dir: Path, *, revision: str | None = None, offline: bool = False) -> ImportResult:
    """Copy selected files into a new, independently verifiable directory."""
    output = Path(output_dir)
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")

    root, commit = _snapshot(model, revision, offline)
    if any(os.path.lexists(root / name) for name in _ADAPTERS):
        raise ModelImportError("unmerged adapter detected; merge it into the base model before import")
    if any(os.path.lexists(root / marker) for marker in _MARKERS) or (root / "provenance/records").exists():
        raise ModelImportError("source already contains Front Range evidence; verify and use the original bundle")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".import-") as temp:
        stage = Path(temp).resolve()

        shards, hashes, checked_blob_count = _copy_snapshot(root, stage)
        configs = _load_model_configs(stage)
        meta_model = _build_meta_model(stage, configs)
        _validate_generation_config(stage)
        _validate_tokenizer(stage, meta_model)
        _validate_weights(stage, shards, meta_model)

        architecture = type(meta_model).__name__
        source_id, manifest = _write_provenance(
            stage, hashes, checked_blob_count, model=model, revision=revision, commit=commit, architecture=architecture,
        )
        if os.path.lexists(output):
            raise FileExistsError(f"output already exists: {output}")
        stage.rename(output)
    return ImportResult(output, source_id, architecture, commit, manifest["artifact_id"],
                        sum(item["size"] for item in manifest["files"]))


def _snapshot(model: str, revision: str | None, offline: bool) -> tuple[Path, str | None]:
    source = Path(model).expanduser()
    if source.is_dir():
        if revision is not None:
            raise ModelImportError("--revision only applies to Hub models")
        return source, None
    if source.exists() or source.is_absolute() or model.startswith("."):
        raise ModelImportError(f"expected a local model directory: {model}")

    from huggingface_hub import snapshot_download

    # The Hub resolves branches to one commit and pins every file to it.
    try:
        root = Path(snapshot_download(
            repo_id=model, revision=revision or "main", local_files_only=offline,
            allow_patterns=[*_FILES, *_MARKERS, *_FILE_PATTERNS, "adapter_config.json",
                            _INDEX, "model.safetensors", "model-*.safetensors"],
        ))
    except (OSError, ValueError, RuntimeError) as exc:
        raise ModelImportError(f"cannot obtain Hub snapshot for {model}: {exc}") from exc
    if not re.fullmatch(r"[0-9a-f]{40}", root.name):
        raise ModelImportError("Hub snapshot does not identify a commit")
    if revision and re.fullmatch(r"[0-9a-f]{40}", revision) and revision != root.name:
        raise ModelImportError("Hub snapshot does not match requested commit")
    return root, root.name


def _object(path: Path) -> dict:
    value = parse_json(path.read_bytes())
    if not isinstance(value, dict):
        raise ModelImportError(f"expected JSON object in {path.name}")
    return value


def _copy_file(source: Path, target: Path, cache_digest: str | None = None) -> str:
    """Hash the exact bytes read during the copy, with bounded memory."""
    digest = hashlib.sha256()
    # Hub uses Git blob IDs for regular files and raw SHA-256 for LFS files.
    git = None
    if cache_digest and len(cache_digest) == 40:
        git = hashlib.sha1(f"blob {source.stat().st_size}\0".encode(), usedforsecurity=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as src, target.open("xb") as dst:
        while chunk := src.read(1024 * 1024):
            digest.update(chunk)
            if git is not None:
                git.update(chunk)
            dst.write(chunk)
    if cache_digest and (git or digest).hexdigest() != cache_digest:
        raise ModelImportError(f"Hub cache digest mismatch: {target.name}")
    return digest.hexdigest()


def _source_file(root: Path, name: str) -> Path:
    path = (root / name).resolve()
    if not path.is_file():
        raise ModelImportError(f"missing model file: {name}")
    if path.is_relative_to(root):
        return path
    # Hub snapshots link to content-addressed blobs in the same repo cache.
    repo = root.parent.parent
    if (
        root.parent.name == "snapshots" and re.fullmatch(r"[0-9a-f]{40}", root.name)
        and repo.name.startswith("models--") and path.parent == repo / "blobs"
        and re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", path.name)
    ):
        return path
    raise ModelImportError(f"external model file: {name}")


def _weight_layout(root: Path) -> dict[str, set[str]]:
    if not (root / _INDEX).exists():
        return {"model.safetensors": set()}
    if (root / "model.safetensors").exists():
        raise ModelImportError("ambiguous layout: both single-file and sharded weights exist")
    index = _object(_source_file(root, _INDEX))
    if not isinstance(index.get("metadata"), dict):
        raise ModelImportError("invalid or missing shard metadata")
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ModelImportError("invalid weight_map")
    shards: dict[str, set[str]] = {}
    for key, name in mapping.items():
        if not isinstance(name, str) or not re.fullmatch(r"model-[\w.-]+\.safetensors", name):
            raise ModelImportError("invalid shard name in weight_map")
        shards.setdefault(name, set()).add(key)
    return shards


def _copy_snapshot(root: Path, stage: Path) -> tuple[dict[str, set[str]], dict[str, str], int]:
    root = root.resolve()
    shards = _weight_layout(root)
    names = [name for name in _FILES if (root / name).is_file()]
    for pattern in _FILE_PATTERNS:
        names.extend(path.relative_to(root).as_posix() for path in root.glob(pattern))
    if (root / _INDEX).exists():
        names.append(_INDEX)
    hashes = {}
    checked_blob_count = 0
    for name in [*names, *shards]:
        path = _source_file(root, name)
        cache_digest = None if path.is_relative_to(root) else path.name
        hashes[name] = _copy_file(path, stage / name, cache_digest)
        checked_blob_count += cache_digest is not None
    if _weight_layout(stage) != shards:
        raise ModelImportError("weight layout changed during import")
    return shards, hashes, checked_blob_count


def _load_model_configs(stage: Path) -> dict[str, dict]:
    """Read all listed configs and check the one Transformers will load."""
    raw = _object(stage / "config.json")
    configs = {"config.json": raw}
    if "configuration_files" in raw:
        from transformers.configuration_utils import get_configuration_file

        listed = raw["configuration_files"]
        if not isinstance(listed, list):
            raise ModelImportError("configuration_files must be a list of filenames")
        available = {path.name: path for path in stage.glob("config*.json")}
        try:
            for name in listed:
                if not isinstance(name, str) or name not in available:
                    raise ModelImportError(f"invalid configuration filename: {name}")
                configs[name] = _object(available[name])
            raw = configs[get_configuration_file(listed)]
        except (OSError, ValueError) as exc:
            raise ModelImportError(f"invalid model configuration: {exc}") from exc
    if raw.get("model_type") not in MODEL_ARCHITECTURES:
        raise ModelImportError(f"unsupported model type, choose from {MODEL_ARCHITECTURES}")
    declared = raw.get("architectures")
    if declared is not None and not isinstance(declared, list):
        raise ModelImportError("architectures must be a list")
    return configs


def _build_meta_model(stage: Path, configs: dict[str, dict]) -> PreTrainedModel:
    """Resolve the architecture without allocating weight storage or running inference."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    # Transformers also raises version-specific dataclass validation errors.
    try:
        config = AutoConfig.from_pretrained(stage, local_files_only=True, trust_remote_code=False)
        if config.model_type in ("llama", "qwen3"):
            kv_heads = config.num_key_value_heads
            if kv_heads <= 0 or config.num_attention_heads % kv_heads:
                raise ValueError("num_key_value_heads must be a positive divisor of num_attention_heads")
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    except Exception as exc:
        raise ModelImportError(f"invalid model configuration: {exc}") from exc
    architecture = type(model).__name__
    # Another Transformers version may select a different config from the same bundle.
    for name, candidate in configs.items():
        if name == "config.json" and "model_type" not in candidate and "architectures" not in candidate:
            continue
        if candidate.get("model_type") != config.model_type:
            raise ModelImportError(f"{name}: model_type conflicts with {config.model_type}")
        declared = candidate.get("architectures")
        if declared is not None and declared != [architecture]:
            raise ModelImportError(f"{name}: model architecture conflicts with {architecture}")
    return model


def _validate_generation_config(stage: Path) -> None:
    if not (stage / "generation_config.json").is_file():
        return
    from transformers import GenerationConfig

    try:
        GenerationConfig.from_pretrained(stage, local_files_only=True)
    except Exception as exc:
        raise ModelImportError(f"invalid generation configuration: {exc}") from exc


def _validate_tokenizer(stage: Path, model: PreTrainedModel) -> None:
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(stage, local_files_only=True, trust_remote_code=False)
        # Some tokenizers initialize with only special tokens when vocab files are absent.
        if not tokenizer.encode("Hello world", add_special_tokens=False):
            raise ValueError("sample text encoded to no tokens")
        token_ids = set(tokenizer.get_vocab().values()) | set(tokenizer.all_special_ids)
    except Exception as exc:
        raise ModelImportError(f"invalid tokenizer: {exc}") from exc
    # Padded embedding tables may have more rows than the tokenizer needs.
    rows = model.get_input_embeddings().weight.shape[0]
    if not token_ids or min(token_ids) < 0 or max(token_ids) >= rows:
        raise ModelImportError(f"tokenizer IDs must fit the model's {rows} embedding rows")


def _tensor_metadata(stage: Path, shards: dict[str, set[str]]) -> Iterator[tuple[str, str, tuple[int, ...], str]]:
    for name, expected in shards.items():
        try:
            with safe_open(stage / name, framework="pt", device="cpu") as weights:
                metadata = weights.metadata()
                if metadata is not None and metadata.get("format") not in ("pt", "mlx"):
                    raise ModelImportError(f"incompatible safetensors metadata: {name}")
                keys = set(weights.keys())
                if not keys or (expected and keys != expected):
                    raise ModelImportError(f"unexpected tensor keys in {name}")
                for key in keys:
                    tensor = weights.get_slice(key)
                    yield name, key, tuple(tensor.get_shape()), tensor.get_dtype()
        except SafetensorError as exc:
            raise ModelImportError(f"invalid weights: {name}") from exc


def _validate_weights(stage: Path, shards: dict[str, set[str]], model: PreTrainedModel) -> None:
    gpt2 = type(model).__name__ == "GPT2LMHeadModel"
    # Safetensors can store a tied embedding and output projection only once.
    shapes = {}
    aliases: dict[int, set[str]] = {}
    for name, tensor in model.state_dict(keep_vars=True).items():
        shapes[name] = tuple(tensor.shape)
        aliases.setdefault(id(tensor), set()).add(name)
    if gpt2:
        config = model.config
        # Older checkpoints persist these masks. Validate them only when present.
        for i in range(config.n_layer):
            shapes[f"transformer.h.{i}.attn.bias"] = (1, 1, config.n_positions, config.n_positions)

    seen: set[str] = set()
    legacy_gpt2 = None
    for name, raw_key, shape, dtype in _tensor_metadata(stage, shards):
        key = raw_key
        if gpt2 and key != "lm_head.weight":
            # Original GPT-2 uses bare backbone keys throughout.
            bare = not key.startswith("transformer.")
            if legacy_gpt2 is not None and bare != legacy_gpt2:
                raise ModelImportError("mixed GPT-2 weight prefixes")
            legacy_gpt2 = bare
            if bare:
                key = "transformer." + key
        if shapes.get(key) != shape:
            raise ModelImportError(f"unexpected tensor {raw_key} with shape {shape} in {name}")
        mask = gpt2 and key.endswith(".attn.bias")
        if dtype not in ("F16", "BF16", "F32", "F64") and not (mask and dtype in ("BOOL", "U8")):
            raise ModelImportError(f"unsupported dtype {dtype} for {raw_key} in {name}")
        seen.add(key)
    for group in aliases.values():
        if seen.isdisjoint(group):
            raise ModelImportError(f"missing model tensor: {sorted(group)[0]}")


def _write_provenance(
    stage: Path, hashes: dict[str, str], checked_blob_count: int, *,
    model: str, revision: str | None, commit: str | None, architecture: str,
) -> tuple[str, dict]:
    digest = record_identity(hashes)
    source_id = f"hf:{model}" if commit else f"local:{digest}"
    source = make_record("input", {
        "source_id": source_id, "source_type": "pretrained_model",
        "source": "huggingface" if commit else "local",
        "requested_revision": (revision or "main") if commit else None,
        "resolved_revision": commit, "content_sha256": digest,
        "cache_digests_checked": checked_blob_count,
        "upstream_training_data": "unknown", "evidence_state": "observed",
    })
    artifact = make_record("artifact", {
        "artifact_type": "hf-import", "architecture": architecture,
        "input_records": [source["id"]], "derived_by": "import", "validation": "structural",
    })
    manifest = build_bundle_manifest(stage, records=[source, artifact], artifact_type="hf-import")
    # The manifest also covers the two new provenance records.
    copied = {item["path"]: item["sha256"] for item in manifest["files"] if item["path"] in hashes}
    if copied != hashes:
        raise ModelImportError("copied files do not match the source snapshot")
    check = verify_bundle(stage)
    if not check.ok or check.completeness["status"] != "complete":
        raise ModelImportError(f"import verification failed: {check.to_dict()}")
    return source_id, manifest
