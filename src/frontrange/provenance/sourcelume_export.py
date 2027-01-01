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

"""Write Sourcelume records for an exported bundle and the producer's claims.

Offline: the bundle supplies the local evidence, one JSON file per model and per
dataset supplies the claims.  Nothing is published, nothing is guessed, and a
claim that would not end up in a record is an error.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence

from .core import load_bundle_manifest, parse_json, verify_bundle
from .exchange import (
    MappingResult,
    run_input_references,
    source_target_counts,
    to_sourcelume,
    to_sourcelume_training,
)


_DISCLOSURES = ("complete", "partial", "undisclosed")


@dataclass(frozen=True)
class _DatasetClaim:
    """One dataset file: which input it describes and what it claims."""

    path: Path
    source_id: str
    phase: str | None
    metadata: dict[str, Any]


def export_sourcelume(
    bundle: Path, model_file: Path, dataset_files: Sequence[Path], output: Path,
) -> dict[Path, MappingResult]:
    """Write one record per claim file into the new directory ``output``.

    Returns every written file with its mapping, which also names what the record
    leaves out.
    """
    _check_output(bundle, output, [model_file, *dataset_files])
    manifest, records = _load_bundle(bundle)
    counts = _token_counts(records)
    # Read the references now, so that broken ones are not blamed on a claim file.
    run_input_references(_run_record(records))
    model_claim = _read_model_claim(model_file)
    claims = [_read_dataset_claim(path) for path in dataset_files]
    _check_one_claim_per_source(claims)

    disclosure = model_claim.get("disclosure")
    uncovered = _uncovered_sources(counts, claims) if disclosure == "complete" else []

    results = {claim.path: _dataset_record(records, claim) for claim in claims}
    _check_phases_are_used(claims, disclosure, counts)
    # No entries when the producer discloses none.  With sources uncovered the
    # mapper would stop at the first gap; withholding the entries lets it still
    # report what the model file itself lacks.
    listed = [] if disclosure == "undisclosed" or uncovered else _training_data(claims, results, counts)
    try:
        results[model_file] = to_sourcelume_training(
            records, {**model_claim, "trainingData": listed}, manifest=manifest,
        )
    except ValueError as error:
        raise ValueError(f"{model_file.name}: {error}") from error
    _require_complete(results, model_file, uncovered, counts)
    return _write(output, results)


def _record_name(claim_file: Path) -> str:
    return f"{claim_file.stem}.jsonld"


def _check_output(bundle: Path, output: Path, claim_files: Sequence[Path]) -> None:
    if output.exists():
        raise ValueError(f"output {output} already exists; refusing to overwrite")
    if _is_inside(output, bundle):
        raise ValueError(f"output {output} is inside the bundle, which would no longer verify")
    names: set[str] = set()
    for claim_file in claim_files:
        name = _record_name(claim_file)
        # Some file systems treat names that differ only in case as one file.
        if name.casefold() in names:
            raise ValueError(f"two input files would write {name}; rename one of them")
        names.add(name.casefold())


def _is_inside(path: Path, directory: Path) -> bool:
    """Compare the directories themselves, so another spelling does not hide it."""
    return directory.is_dir() and any(
        parent.exists() and parent.samefile(directory) for parent in path.resolve().parents
    )


def _load_bundle(bundle: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Read the manifest and records of a bundle that verifies completely."""
    check = verify_bundle(bundle)
    if not check.ok or check.completeness["status"] != "complete":
        layers = (check.schema, check.integrity, check.completeness)
        reasons = [str(reason.get("message") or reason) for layer in layers for reason in layer.get("reasons", [])]
        raise ValueError("bundle does not verify: " + "; ".join(dict.fromkeys(reasons)))
    manifest = load_bundle_manifest(bundle)
    records_dir = bundle / "provenance" / "records"
    records = [parse_json((records_dir / f"{ref['id']}.json").read_bytes()) for ref in manifest["records"]]
    return manifest, records


def _token_counts(records: Sequence[Mapping[str, Any]]) -> Mapping[str, int]:
    """Consumed prediction targets per source."""
    return source_target_counts(_run_record(records)) or {}


def _run_record(records: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    for record in records:
        if record.get("type") == "run":
            return record
    raise ValueError("the bundle has no training run; only a trained export can be described")


def _read_object(path: Path) -> dict[str, Any]:
    try:
        value = parse_json(path.read_bytes())
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def _read_model_claim(path: Path) -> dict[str, Any]:
    """Read the model file and check the values the export itself relies on."""
    claim = _read_object(path)
    if "trainingData" in claim:
        raise ValueError(f"{path.name}: trainingData is built from the dataset files")
    if claim.get("disclosure") not in (None, "", *_DISCLOSURES):
        raise ValueError(f"{path.name}: disclosure must be one of {', '.join(_DISCLOSURES)}")
    if claim.get("contentUrls") not in (None, "", []) and not isinstance(claim["contentUrls"], dict):
        raise ValueError(f"{path.name}: contentUrls must be an object of bundle file to URL")
    return claim


def _read_dataset_claim(path: Path) -> _DatasetClaim:
    metadata = _read_object(path)
    source_id = metadata.pop("source_id", None)
    if not isinstance(source_id, str) or not source_id:
        raise ValueError(f"{path.name}: source_id is required")
    return _DatasetClaim(path, source_id, metadata.pop("phase", None), metadata)


def _check_one_claim_per_source(claims: Sequence[_DatasetClaim]) -> None:
    claimed_by: dict[str, str] = {}
    for claim in claims:
        if claim.source_id in claimed_by:
            first = claimed_by[claim.source_id]
            raise ValueError(f"{first} and {claim.path.name} both name the source_id {claim.source_id}")
        claimed_by[claim.source_id] = claim.path.name


def _can_group_inputs(records: Sequence[Mapping[str, Any]], inputs: Sequence[Mapping[str, Any]]) -> bool:
    """Group training shards or repeated references to one validation input."""
    refs = run_input_references(_run_record(records))
    # Identical inputs share a stored record but the run retains both references.
    if len(inputs) == 1 and refs.count(inputs[0]["id"]) <= 1:
        return True

    preparations = [r for r in records if r["type"] == "preparation" and r["id"] in refs]
    if len(preparations) != 1:
        return False
    prep = preparations[0]
    sources = prep.get("sources")
    if not isinstance(sources, list) or not all(isinstance(ref, str) for ref in sources):
        return False
    input_ids = {r["id"] for r in inputs}
    if not input_ids.issubset(refs) or not input_ids.issubset(sources):
        return False
    source_id = inputs[0]["source_id"]
    splits = _source_splits(prep, source_id)
    if splits == {"validation"}:
        return len(inputs) == 1 and source_id not in _token_counts(records)
    return splits == {"train"}


def _source_splits(prep: Mapping[str, Any], source_id: str) -> set[str]:
    """Return no splits if the preparation evidence is incomplete or inconsistent."""
    splits = prep.get("splits")
    if not isinstance(splits, dict) or prep["split"] not in ("train", "train+validation"):
        return set()
    if splits.keys() != set(prep["split"].split("+")):
        return set()

    used_in = set()
    for split, info in splits.items():
        if not isinstance(info, dict):
            return set()
        documents = info.get("source_document_counts")
        targets = info.get("source_target_counts", {})
        if not isinstance(documents, dict) or not documents:
            return set()
        # Dropping an incomplete tail can leave a document source without targets.
        if not isinstance(targets, dict) or not targets.keys() <= documents.keys():
            return set()
        if source_id in documents:
            used_in.add(split)
    return used_in


def _dataset_record(records: Sequence[Mapping[str, Any]], claim: _DatasetClaim) -> MappingResult:
    matches = [r for r in records if r.get("type") == "input" and r.get("source_id") == claim.source_id]
    if not matches:
        raise ValueError(f"{claim.path.name}: the bundle has no input with source_id {claim.source_id}")
    if not _can_group_inputs(records, matches):
        raise ValueError(
            f"{claim.path.name}: cannot identify source_id {claim.source_id} as training-only shards; "
            "it is also used outside the training split or the preparation evidence is incomplete"
        )
    try:
        return to_sourcelume(matches, claim.metadata)
    except ValueError as error:
        raise ValueError(f"{claim.path.name}: {error}") from error


def _check_phases_are_used(
    claims: Sequence[_DatasetClaim], disclosure: str | None, counts: Mapping[str, int],
) -> None:
    """A phase is part of a training data entry; without one it would be lost."""
    for claim in claims:
        if claim.phase not in (None, "", []) and (disclosure == "undisclosed" or claim.source_id not in counts):
            raise ValueError(
                f"{claim.path.name}: phase would be lost, the model record does not list {claim.source_id}"
            )


def _uncovered_sources(counts: Mapping[str, int], claims: Sequence[_DatasetClaim]) -> list[str]:
    return sorted(set(counts) - {claim.source_id for claim in claims})


def _training_data(
    claims: Sequence[_DatasetClaim], results: Mapping[Path, MappingResult], counts: Mapping[str, int],
) -> list[dict[str, Any]]:
    """Link the model to the dataset records of the sources it was trained on.

    A claim for a source without a count, such as validation data, still gets
    its dataset record but is not training data.
    """
    return [
        {"source_id": claim.source_id, "dataset": results[claim.path].payload["id"], "phase": claim.phase}
        for claim in claims
        if claim.source_id in counts
    ]


def _require_complete(
    results: Mapping[Path, MappingResult], model_file: Path, uncovered: Sequence[str], counts: Mapping[str, int],
) -> None:
    """Name every gap at once, per input file, before anything is written."""
    gaps = [f"{model_file.name}: no dataset file for {source} ({counts[source]} tokens)" for source in uncovered]
    for claim_file, result in results.items():
        missing = [field for field in result.missing_fields if not (uncovered and field == "trainingData")]
        if missing:
            gaps.append(f"{claim_file.name}: missing {', '.join(missing)}")
    if gaps:
        raise ValueError("\n".join(["nothing written, records are incomplete", *gaps]))


def _write(output: Path, results: Mapping[Path, MappingResult]) -> dict[Path, MappingResult]:
    """Create ``output`` with every record in it, or not at all."""
    output.parent.mkdir(parents=True, exist_ok=True)
    written = {}
    with tempfile.TemporaryDirectory(dir=output.parent) as scratch:
        staging = Path(scratch) / "records"
        staging.mkdir()
        for claim_file, result in results.items():
            name = _record_name(claim_file)
            record = json.dumps(result.payload, sort_keys=True, indent=2) + "\n"
            try:
                with (staging / name).open("x", encoding="utf-8") as file:
                    file.write(record)
            except FileExistsError as error:
                raise ValueError(f"two input files would write {name}; rename one of them") from error
            written[output / name] = result
        staging.rename(output)
    return written
