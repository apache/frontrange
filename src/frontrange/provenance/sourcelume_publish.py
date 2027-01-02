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

"""Send the records written by the Sourcelume export to a registry.

Datasets go first, because the model refers to them and the registry does not
check that they exist. Nothing is sent without ``send``.
"""
from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPException
from ipaddress import ip_address
import json
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlsplit

from .core import parse_json, record_identity
from .exchange import publish

_DATASET = "ProvenanceRecord"
_MODEL = "TrainingProvenanceRecord"
_ACCEPTED = ("preview", "published", "registered")


@dataclass(frozen=True)
class _Record:
    path: Path
    id: str
    type: str


def publish_directory(directory: Path, *, endpoint: str, token: str | None = None, send: bool = False) -> dict[str, Any]:
    """Publish every ``.jsonld`` record in ``directory``, or preview doing so.

    All files are checked before the first request. The model is held back if a
    dataset was not accepted, and nothing further is tried once the registry
    cannot be reached. A token goes only to an https endpoint or a loopback
    address.
    """
    parts = urlsplit(endpoint)
    if parts.scheme not in ("http", "https"):
        raise ValueError(f"endpoint must be an http or https URL, got {endpoint!r}")
    if send and token and parts.scheme == "http" and not _is_loopback(parts.hostname):
        raise ValueError(
            f"refusing to send a token over plain http to {endpoint}; "
            "use an https endpoint or a loopback address such as localhost"
        )
    records = _read_records(directory)
    entries = []
    blocked = unreachable = False
    for record in records:
        entry = {"file": record.path.name, "id": record.id}
        if unreachable or (blocked and record.type == _MODEL):
            entry["status"] = "not sent"
        else:
            try:
                entry.update(_verdict(publish(record.path, endpoint=endpoint, token=token, dry_run=not send)))
            except ValueError:
                entry.update(status="failed", reason="the answer is not valid JSON")
            except (OSError, HTTPException) as error:
                entry.update(status="failed", reason=f"could not reach the registry: {error}")
                unreachable = True
            blocked = blocked or entry["status"] not in _ACCEPTED
        entries.append(entry)
    return {"endpoint": endpoint, "sent": send, "records": entries}


def all_accepted(report: Mapping[str, Any]) -> bool:
    return all(entry["status"] in _ACCEPTED for entry in report["records"])


def _is_loopback(host: str | None) -> bool:
    """Loopback hosts keep a token on this machine, even on plain http."""
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False


def _read_records(directory: Path) -> list[_Record]:
    """Read and check every record, datasets before models."""
    paths = sorted(directory.glob("*.jsonld"))
    if not paths:
        raise ValueError(f"{directory}: no .jsonld records")
    return sorted((_read_record(path) for path in paths), key=lambda record: record.type == _MODEL)


def _read_record(path: Path) -> _Record:
    try:
        payload = parse_json(path.read_bytes())
        # Fails here, before anything is sent, on values that publish() cannot digest.
        record_identity(payload)
    except ValueError as error:
        raise ValueError(f"{path.name}: {error}") from error
    if not isinstance(payload, dict) or payload.get("type") not in (_DATASET, _MODEL):
        raise ValueError(f"{path.name}: not a Sourcelume record")
    if not isinstance(payload.get("id"), str) or not payload["id"]:
        raise ValueError(f"{path.name}: a record needs an id")
    return _Record(path, payload["id"], payload["type"])


def _verdict(result: Mapping[str, Any]) -> dict[str, Any]:
    """Keep what a person needs to act on from the result of ``publish``."""
    status = result["status"]
    verdict: dict[str, Any] = {"status": status}
    if status in ("preview", "published"):
        return verdict
    response = result.get("response")
    answer = response if isinstance(response, Mapping) else {}
    if "http_status" in result:
        verdict["http_status"] = result["http_status"]
    if answer.get("recordStatus"):
        verdict["record_status"] = answer["recordStatus"]
    if answer.get("validationIssues"):
        verdict["issues"] = _issues(answer["validationIssues"])
    reason = answer.get("reason") or answer.get("message")
    if not reason and "http_status" in result:
        reason = f"HTTP {result['http_status']}"
    verdict["reason"] = reason or "the registry did not confirm VALIDATED"
    return verdict


def _issues(text: Any) -> list[str]:
    """The registry sends the issues as a JSON list packed into one string."""
    try:
        return [f"{issue['path']}: {issue['message']}" for issue in json.loads(text)]
    except (ValueError, TypeError, KeyError):
        return [str(text)]
