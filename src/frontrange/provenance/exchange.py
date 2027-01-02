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

"""Optional, explicitly invoked exchange/publication adapters.

The local Front Range contract remains authoritative.  The adapter targets the
versioned Apache Sourcelume 0.0.1 dataset and training records.  Local records
are not embedded in them, and values Front Range does not know are never guessed.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .core import SCHEMA_VERSION, canonical_bytes, make_record, parse_json, record_identity


SOURCELUME_VERSION = "0.0.1"
SOURCELUME_CONTEXT = "https://sourcelume.apache.org/context/0.0.1/sourcelume.jsonld"

_REQUIRED = ("identifier", "name", "license", "creator", "created", "added", "contentCreated", "origin", "custodyChain")
_OPTIONAL = (
    "version", "licenseScope", "licenseNote", "licenseCategory", "licenseHistory", "contentCreatedEnd", "contentUrl",
    "contentUrls", "inLanguage", "wasDerivedFrom",
)
_TRAINING_REQUIRED = ("identifier", "name", "creator", "created", "disclosure")
_TRAINING_OPTIONAL = ("version", "note", "trainingData", "contentUrls")
_TRAINING_ENTRY_KEYS = {"source_id", "dataset", "phase", "share", "inLanguage"}
_TRAINING_PUBLIC_ENTRY_KEYS = {"dataset", "phase", "share", "inLanguage"}
_TRAINING_LOSSY = (
    "local_record_ids", "run_status", "cumulative_counters", "committed_targets",
    "requested_budget", "software", "config_sha256", "evidence_state",
)
_TRAINING_UNSUPPORTED = ("preparation", "execution_segment", "policy_decision", "signature_trust")


@dataclass(frozen=True)
class MappingResult:
    payload: dict[str, Any]
    lossy_fields: tuple[str, ...]
    unsupported_fields: tuple[str, ...]
    missing_fields: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"payload": self.payload, "lossy_fields": list(self.lossy_fields), "unsupported_fields": list(self.unsupported_fields), "missing_fields": list(self.missing_fields)}


def _is_model(record: Mapping[str, Any]) -> bool:
    return record.get("source_type") == "pretrained_model"


def _without_empty(values: Mapping[str, Any]) -> dict[str, Any]:
    """Drop fields nobody stated: Sourcelume omits them rather than accepting an empty value."""
    return {key: value for key, value in values.items() if value not in (None, "", [], {})}


def _shard_distribution(inputs: list[Mapping[str, Any]], urls: Any) -> list[dict[str, str]]:
    """Bind URLs to recorded bytes without relying on the order of input records."""
    if not all(isinstance(item.get("content_sha256"), str) for item in inputs):
        raise ValueError("each recorded content_sha256 must be a string")
    digests = {item["content_sha256"] for item in inputs}
    if not isinstance(urls, dict) or set(urls) != digests:
        raise ValueError("contentUrls must map each recorded content_sha256 to a URL")
    if not all(isinstance(url, str) and url.strip() for url in urls.values()) or len(set(urls.values())) != len(urls):
        raise ValueError("contentUrls must contain distinct, non-empty URLs")
    return [{"contentUrl": urls[digest], "sha256": digest} for digest in sorted(digests)]


def _token_accounting(run_record: Mapping[str, Any]) -> Mapping[str, Any]:
    accounting = run_record.get("actual_target_accounting", {})
    if not isinstance(accounting, Mapping):
        raise ValueError("actual_target_accounting must be an object")
    return accounting


def source_target_counts(run_record: Mapping[str, Any]) -> dict[str, int] | None:
    """Consumed prediction targets per source, or ``None`` if the run records none."""
    accounting = _token_accounting(run_record)
    if "source_target_counts" not in accounting:
        return None
    counts = accounting["source_target_counts"]
    if not isinstance(counts, Mapping):
        raise ValueError("source_target_counts must be an object")
    for source, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid target count for {source}: {value!r}")
    return dict(counts)


def run_input_references(run_record: Mapping[str, Any]) -> list[str]:
    """The records a run names as inputs; one record can be named more than once."""
    references = run_record.get("input_records", [])
    if not isinstance(references, list) or not all(isinstance(item, str) for item in references):
        raise ValueError("input_records must be a list of record IDs")
    return references


def to_sourcelume(records: Iterable[Mapping[str, Any]], metadata: Mapping[str, Any] | None = None) -> MappingResult:
    """Describe one logical dataset, including any shards sharing its source ID.

    Metadata may supply a single ``contentUrl`` or a ``contentUrls`` map keyed by
    the recorded file digests. Required fields without a value are left out
    and listed in ``missing_fields``.
    """
    supplied = deepcopy(dict(metadata or {}))
    unknown = sorted(set(supplied) - set(_REQUIRED) - set(_OPTIONAL))
    if unknown:
        raise ValueError(f"unknown Sourcelume metadata: {', '.join(unknown)}")
    datasets = [r for r in records if r.get("type") == "input" and not _is_model(r)]
    if not datasets:
        raise ValueError("Sourcelume dataset mapping requires at least one input record")

    def shared(key: str) -> Any:
        value = datasets[0].get(key)
        return value if all(item.get(key) == value for item in datasets) else None

    source_id = shared("source_id")
    if len(datasets) > 1 and not source_id:
        raise ValueError("Sourcelume dataset mapping needs exactly one source_id")
    source = shared("source")
    values = _without_empty({
        # "local:<content hash>" is what prepare_splits assigns without a descriptor.
        "identifier": None if str(source_id).startswith("local:") else source_id,
        # "local-file" is the placeholder of prepare_splits, not an origin.
        "origin": None if source == "local-file" else source,
        "added": shared("acquired_at"),
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        **supplied,
    })
    content_url = values.pop("contentUrl", None)
    content_urls = values.pop("contentUrls", None)
    if content_url and (len(datasets) > 1 or content_urls is not None):
        raise ValueError("contentUrl is for one file only and cannot be combined with contentUrls")
    payload: dict[str, Any] = {"@context": SOURCELUME_CONTEXT, "type": "ProvenanceRecord"}
    payload.update(values)
    lossy = ["source_revision", "selection", "terms", "rights", "evidence_state", "private_evidence"]
    if content_urls is not None:
        payload["distribution"] = _shard_distribution(datasets, content_urls)
    elif content_url and datasets[0].get("content_sha256"):
        payload["distribution"] = [{"contentUrl": content_url, "sha256": datasets[0]["content_sha256"]}]
    else:
        lossy.append("content_sha256")
        if content_url:
            lossy.append("contentUrl")
    # Corrected claims get a new IRI; re-exporting the same claims keeps it.
    payload["id"] = f"urn:frontrange:{record_identity({k: v for k, v in payload.items() if k != 'created'})}"
    unsupported = ("run", "execution_segment", "policy_decision", "signature_trust")
    missing = tuple(key for key in _REQUIRED if key not in payload)
    return MappingResult(payload, tuple(lossy), unsupported, missing)


def to_sourcelume_training(
    records: Iterable[Mapping[str, Any]],
    metadata: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any],
) -> MappingResult:
    """Describe one model run as a Sourcelume ``TrainingProvenanceRecord``.

    ``metadata`` supplies the model claims.  Each ``trainingData`` entry maps a
    local ``source_id`` to a public dataset IRI; token counts come only from the
    run record.  ``contentUrls`` maps verified manifest paths to fetch URLs.
    Missing required values are reported, never guessed.  The caller supplies
    ``disclosure``; consistency checks use actual target counts.  Run inputs can
    also describe validation data, so an uncounted input is not automatically a
    training dataset.
    """
    supplied = deepcopy(dict(metadata))
    unknown = sorted(set(supplied) - set(_TRAINING_REQUIRED) - set(_TRAINING_OPTIONAL))
    if unknown:
        raise ValueError(f"unknown Sourcelume training metadata: {', '.join(unknown)}")
    disclosure = supplied.get("disclosure")
    training_data = supplied.pop("trainingData", None) or []
    if disclosure == "undisclosed" and training_data:
        raise ValueError("undisclosed disclosure must omit trainingData")
    content_urls = supplied.pop("contentUrls", None) or {}
    local_records = list(records)
    runs = [record for record in local_records if record.get("type") == "run"]
    if len(runs) != 1:
        raise ValueError(f"Sourcelume training mapping needs exactly one run record, got {len(runs)}")
    run_record = runs[0]
    counts = source_target_counts(run_record)
    if counts is None:
        if training_data:
            raise ValueError("run record has no source target counts")
        counts = {}
    inputs = [record for record in local_records if record.get("type") == "input"]
    run_input_ids = set(run_input_references(run_record))
    entries = []
    seen_sources = set()
    for item in training_data:
        if "tokens" in item:
            raise ValueError("trainingData tokens are derived from the run record")
        unknown_entry = sorted(set(item) - _TRAINING_ENTRY_KEYS)
        if unknown_entry:
            raise ValueError(f"unknown trainingData metadata: {', '.join(unknown_entry)}")
        dataset_iri = item.get("dataset")
        if not isinstance(dataset_iri, str) or not dataset_iri:
            raise ValueError("trainingData dataset must be a non-empty IRI string")
        source_id = item.get("source_id")
        if source_id in seen_sources:
            raise ValueError(f"duplicate source_id: {source_id}")
        seen_sources.add(source_id)
        candidates = [record for record in inputs if record.get("source_id") == source_id]
        if not candidates:
            raise ValueError(f"unknown source_id: {source_id}")
        dataset_records = [record for record in candidates if not _is_model(record)]
        if not dataset_records:
            raise ValueError(f"pretrained model source_id is not a dataset: {source_id}")
        if not any(record.get("id") in run_input_ids for record in dataset_records):
            raise ValueError(f"source_id not referenced by run: {source_id}")
        if source_id not in counts:
            raise ValueError(f"no target count for source_id: {source_id}")
        entry = _without_empty({key: value for key, value in item.items() if key in _TRAINING_PUBLIC_ENTRY_KEYS})
        entry["tokens"] = counts[source_id]
        entries.append(entry)
    entries.sort(key=canonical_bytes)
    if entries and disclosure == "complete":
        missing_sources = sorted(set(counts) - seen_sources)
        if missing_sources:
            raise ValueError(f"complete disclosure missing counted sources: {', '.join(missing_sources)}")
        committed = _token_accounting(run_record).get("committed_targets")
        actual = sum(entry["tokens"] for entry in entries)
        if committed is not None and actual != committed:
            raise ValueError(f"complete disclosure committed target mismatch: {actual} != {committed}")
    lossy = list(_TRAINING_LOSSY)
    if disclosure == "undisclosed":
        lossy.extend(f"trainingData:{source}" for source in sorted(counts))
        entries = []
    elif disclosure == "partial":
        lossy.extend(f"trainingData:{source}" for source in sorted(set(counts) - seen_sources))
    values = {
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        **supplied,
    }
    payload: dict[str, Any] = {"@context": SOURCELUME_CONTEXT, "type": "TrainingProvenanceRecord"}
    payload.update(_without_empty(values))
    files = {item["path"]: item for item in manifest.get("files", [])}
    unknown_files = sorted(set(content_urls) - set(files))
    if unknown_files:
        raise ValueError(f"unknown manifest file: {', '.join(unknown_files)}")
    distribution = []
    for path in sorted(files):
        url = content_urls.get(path)
        if url is not None and not isinstance(url, str):
            raise ValueError(f"contentUrls.{path} must be a URL string")
        if url:
            distribution.append({"contentUrl": url, "sha256": files[path]["sha256"]})
        else:
            lossy.append(f"contentUrl:{path}")
    if distribution:
        payload["distribution"] = distribution
    if entries:
        payload["trainingData"] = entries
    payload["id"] = f"urn:frontrange:{record_identity({k: v for k, v in payload.items() if k != 'created'})}"
    missing = tuple(key for key in _TRAINING_REQUIRED if key not in payload)
    if disclosure in {"complete", "partial"} and not entries:
        missing += ("trainingData",)
    return MappingResult(payload, tuple(lossy), _TRAINING_UNSUPPORTED, missing)


def preview_public(records: Iterable[Mapping[str, Any]], allowlist: Iterable[str], metadata: Mapping[str, Any] | None = None) -> MappingResult:
    allowed = set(allowlist)
    projected = [{key: value for key, value in record.items() if key in allowed} for record in records if not _is_model(record)]
    return to_sourcelume(projected, metadata)


def write_exchange(records: Iterable[Mapping[str, Any]], output: str | Path, metadata: Mapping[str, Any] | None = None) -> MappingResult:
    result = to_sourcelume(records, metadata)
    Path(output).write_text(json.dumps(result.payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


class _RefuseRedirects(HTTPRedirectHandler):
    """A followed redirect drops the record and hands the token to another address."""

    def redirect_request(self, *args: Any) -> None:
        return None


def urlopen(request: Request, timeout: float) -> Any:
    """Like ``urllib.request.urlopen``, but without following redirects."""
    return build_opener(_RefuseRedirects).open(request, timeout=timeout)


def publish(
    exchange_path: str | Path,
    *,
    endpoint: str,
    token: str | None = None,
    dry_run: bool = True,
    transport: Callable[[str, Mapping[str, str], bytes], Any] | None = None,
) -> dict[str, Any]:
    """Preview by default. Only a VALIDATED registry response confirms publication.

    ``registered`` means the registry already holds a VALIDATED record under this
    id and keeps it unchanged. An HTTP error adds ``http_status``.
    """
    payload = Path(exchange_path).read_bytes()
    identity = record_identity(json.loads(payload))
    result = {"status": "preview" if dry_run else "pending", "endpoint": endpoint, "identity": identity, "payload_sha256": hashlib.sha256(payload).hexdigest()}
    if dry_run:
        result["public_payload"] = json.loads(payload)
        return result
    headers = {"Content-Type": "application/json", "Idempotency-Key": identity}
    if token:
        headers["Authorization"] = "Bearer [redacted]"
    if transport is not None:
        response = transport(endpoint, headers, payload)
    else:
        request = Request(endpoint, data=payload, headers={**headers, "Authorization": f"Bearer {token}"} if token else headers, method="POST")
        try:
            with urlopen(request, timeout=30) as reply:  # nosec B310 - endpoint is adopter-supplied and explicit
                body = reply.read()
                response = parse_json(body) if body else None
                if reply.status not in (200, 201):
                    return {**result, "status": "failed", "response": response}
        except HTTPError as error:
            return {**result, **_refusal(error)}
    # The registry can store an INCOMPLETE record even on HTTP 201.
    validated = isinstance(response, Mapping) and response.get("recordStatus") == "VALIDATED"
    return {**result, "status": "published" if validated else "failed", "response": response}


def _refusal(error: HTTPError) -> dict[str, Any]:
    """Describe an HTTP error answer, whose body may or may not be JSON."""
    with error:
        body = error.read()
    try:
        response = parse_json(body) if body else None
    except ValueError:
        response = body.decode("utf-8", errors="replace")
    # The registry never changes a VALIDATED record; other conflicts are failures.
    registered = error.code == 409 and isinstance(response, Mapping) and response.get("recordStatus") == "VALIDATED"
    return {"status": "registered" if registered else "failed", "http_status": error.code, "response": response}


def exchange_record(result: MappingResult) -> dict[str, Any]:
    return make_record(
        "exchange",
        {"mapping": "sourcelume", "version": SOURCELUME_VERSION, "lossy_fields": list(result.lossy_fields), "unsupported_fields": list(result.unsupported_fields), "missing_fields": list(result.missing_fields)},
    )


__all__ = [
    "MappingResult",
    "SOURCELUME_CONTEXT",
    "SOURCELUME_VERSION",
    "exchange_record",
    "preview_public",
    "publish",
    "to_sourcelume",
    "to_sourcelume_training",
    "write_exchange",
]
