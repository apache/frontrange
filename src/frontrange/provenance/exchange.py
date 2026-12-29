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
versioned Apache Sourcelume 0.0.1 dataset record.  Local records are not
embedded in it, and values Front Range does not know are never guessed.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping
from urllib.request import Request, urlopen

from .core import SCHEMA_VERSION, canonical_bytes, make_record, record_identity


SOURCELUME_VERSION = "0.0.1"
SOURCELUME_CONTEXT = "https://sourcelume.apache.org/context/0.0.1/sourcelume.jsonld"

_REQUIRED = ("identifier", "name", "license", "creator", "created", "added", "contentCreated", "origin", "custodyChain")
_OPTIONAL = ("version", "licenseScope", "licenseNote", "licenseCategory", "licenseHistory", "contentCreatedEnd", "contentUrl")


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


def to_sourcelume(records: Iterable[Mapping[str, Any]], metadata: Mapping[str, Any] | None = None) -> MappingResult:
    """Describe the one input dataset in ``records`` as a Sourcelume ``ProvenanceRecord``.

    ``metadata`` supplies Sourcelume fields that the local evidence cannot, plus
    ``contentUrl``, the address the dataset file can be fetched from.  Values are
    passed through unchecked.  Required fields without a value are left out and
    listed in ``missing_fields``; such a record does not validate.
    """
    supplied = deepcopy(dict(metadata or {}))
    unknown = sorted(set(supplied) - set(_REQUIRED) - set(_OPTIONAL))
    if unknown:
        raise ValueError(f"unknown Sourcelume metadata: {', '.join(unknown)}")
    datasets = [r for r in records if r.get("type") == "input" and not _is_model(r)]
    if not datasets:
        raise ValueError("Sourcelume dataset mapping requires at least one input record")
    if len(datasets) > 1:
        raise ValueError(f"Sourcelume dataset mapping needs exactly one input dataset record, got {len(datasets)}")
    record = datasets[0]
    source = record.get("source")
    source_id = record.get("source_id")
    values = {
        # "local:<content hash>" is what prepare_splits assigns without a descriptor.
        "identifier": None if str(source_id).startswith("local:") else source_id,
        # "local-file" is the placeholder of prepare_splits, not an origin.
        "origin": None if source == "local-file" else source,
        "added": record.get("acquired_at"),
        "created": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        **supplied,
    }
    content_url = values.pop("contentUrl", None)
    payload: dict[str, Any] = {"@context": SOURCELUME_CONTEXT, "type": "ProvenanceRecord"}
    payload.update({key: value for key, value in values.items() if value not in (None, "", [])})
    lossy = ["source_revision", "selection", "terms", "rights", "evidence_state", "private_evidence"]
    if content_url and record.get("content_sha256"):
        payload["distribution"] = [{"contentUrl": content_url, "sha256": record["content_sha256"]}]
    else:
        lossy.append("content_sha256")
        if content_url:
            lossy.append("contentUrl")
    # Corrected claims get a new IRI; re-exporting the same claims keeps it.
    payload["id"] = f"urn:frontrange:{record_identity({k: v for k, v in payload.items() if k != 'created'})}"
    unsupported = ("run", "execution_segment", "policy_decision", "signature_trust")
    missing = tuple(key for key in _REQUIRED if key not in payload)
    return MappingResult(payload, tuple(lossy), unsupported, missing)


def preview_public(records: Iterable[Mapping[str, Any]], allowlist: Iterable[str], metadata: Mapping[str, Any] | None = None) -> MappingResult:
    allowed = set(allowlist)
    projected = [{key: value for key, value in record.items() if key in allowed} for record in records if not _is_model(record)]
    return to_sourcelume(projected, metadata)


def write_exchange(records: Iterable[Mapping[str, Any]], output: str | Path, metadata: Mapping[str, Any] | None = None) -> MappingResult:
    result = to_sourcelume(records, metadata)
    Path(output).write_text(json.dumps(result.payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


def publish(
    exchange_path: str | Path,
    *,
    endpoint: str,
    token: str | None = None,
    dry_run: bool = True,
    transport: Callable[[str, Mapping[str, str], bytes], Any] | None = None,
) -> dict[str, Any]:
    """Publish only when explicitly called; dry-run is the safe default."""
    payload = Path(exchange_path).read_bytes()
    identity = record_identity(json.loads(payload))
    result = {"status": "preview" if dry_run else "pending", "endpoint": endpoint, "identity": identity, "payload_sha256": hashlib.sha256(payload).hexdigest()}
    if dry_run:
        result["public_payload"] = json.loads(payload)
        return result
    headers = {"Content-Type": "application/json", "Idempotency-Key": identity}
    if token:
        headers["Authorization"] = "Bearer [redacted]"
    sender = transport
    if sender is None:
        request = Request(endpoint, data=payload, headers={**headers, "Authorization": f"Bearer {token}"} if token else headers, method="POST")
        with urlopen(request, timeout=30) as response:  # nosec B310 - endpoint is adopter-supplied and explicit
            body = response.read()
        return {**result, "status": "published", "response": json.loads(body) if body else None}
    response = sender(endpoint, headers, payload)
    return {**result, "status": "published", "response": response}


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
    "write_exchange",
]
