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

"""Publishing records to a registry, against a scripted registry on localhost."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from frontrange.cli import main
from frontrange.provenance.exchange import publish

pytestmark = pytest.mark.unit

TOKEN_ENV = "FRONTRANGE_REGISTRY_TOKEN"


class Registry:
    """Answer each record id with a scripted status and body, and keep what arrived."""

    def __init__(self):
        self.answers = {}
        self.requests = []
        registry = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                record = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                registry.requests.append(("POST", record["id"], self.headers.get("Authorization")))
                status, body, headers = registry.answers.get(record["id"], (201, {"recordStatus": "VALIDATED"}, {}))
                self._answer(status, body, headers)

            def do_GET(self):
                registry.requests.append(("GET", self.path, self.headers.get("Authorization")))
                self._answer(200, {"recordStatus": "VALIDATED"}, {})

            def _answer(self, status, body, headers):
                data = body.encode() if isinstance(body, str) else json.dumps(body).encode()
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(data))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/records"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def answer(self, record_id, status, body, headers=None):
        self.answers[record_id] = (status, body, headers or {})

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def registry(monkeypatch):
    # A proxy from the environment must not see requests to localhost.
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    registry = Registry()
    yield registry
    registry.close()


def test_publish_uses_a_proxy_configured_after_import(tmp_path, registry, monkeypatch):
    monkeypatch.setenv("http_proxy", registry.url)
    path = _record_file(tmp_path, "r", "urn:x")
    assert publish(path, endpoint="http://registry.invalid/records", dry_run=False)["status"] == "published"


def _record_file(directory, name, record_id, record_type="ProvenanceRecord"):
    path = directory / f"{name}.jsonld"
    path.write_text(json.dumps({"id": record_id, "type": record_type}), encoding="utf-8")
    return path


@pytest.mark.parametrize(("status", "body", "expected"), [
    (409, {"recordStatus": "VALIDATED", "reason": "never changes"}, "registered"),
    (409, {"recordStatus": "INCOMPLETE", "reason": "another type"}, "failed"),
    (409, {"message": "Record changed during submission"}, "failed"),
    (400, {"message": "no usable id"}, "failed"),
    (404, "<h1>Resource not found</h1>", "failed"),
])
def test_publish_reports_an_http_error(tmp_path, registry, status, body, expected):
    registry.answer("urn:x", status, body)
    result = publish(_record_file(tmp_path, "r", "urn:x"), endpoint=registry.url, dry_run=False)
    assert (result["status"], result["http_status"], result["response"]) == (expected, status, body)


def test_publish_does_not_follow_a_redirect(tmp_path, registry):
    registry.answer("urn:x", 302, "", {"Location": registry.url + "/elsewhere"})
    result = publish(_record_file(tmp_path, "r", "urn:x"), endpoint=registry.url, token="secret", dry_run=False)
    assert (result["status"], result["http_status"]) == ("failed", 302)
    assert [method for method, *_ in registry.requests] == ["POST"]


@pytest.fixture
def records(tmp_path, monkeypatch):
    """One model and two datasets; the model file sorts first by name."""
    monkeypatch.delenv(TOKEN_ENV, raising=False)
    directory = tmp_path / "records"
    directory.mkdir()
    _record_file(directory, "a-model", "urn:model", "TrainingProvenanceRecord")
    _record_file(directory, "b-data", "urn:b")
    _record_file(directory, "c-data", "urn:c")
    return directory


def _run(capsys, directory, endpoint, *options):
    code = main(["provenance", "publish", str(directory), "--endpoint", endpoint, *options])
    output = capsys.readouterr()
    report = json.loads(output.out) if output.out else {"records": []}
    return code, report["records"], output.out + output.err


def _statuses(entries):
    return [(entry["file"], entry["status"]) for entry in entries]


def _all_three(first, second, model):
    return [("b-data.jsonld", first), ("c-data.jsonld", second), ("a-model.jsonld", model)]


def test_command_previews_without_sending(records, registry, capsys):
    code, entries, _ = _run(capsys, records, registry.url)
    assert (code, _statuses(entries)) == (0, _all_three("preview", "preview", "preview"))
    assert [entry["id"] for entry in entries] == ["urn:b", "urn:c", "urn:model"]
    assert registry.requests == []


def test_command_sends_datasets_before_the_model(records, registry, capsys, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, "secret-token\n")
    code, entries, printed = _run(capsys, records, registry.url, "--send")
    assert (code, _statuses(entries)) == (0, _all_three("published", "published", "published"))
    assert registry.requests == [("POST", name, "Bearer secret-token") for name in ("urn:b", "urn:c", "urn:model")]
    assert "secret-token" not in printed


def test_command_sends_no_token_when_none_is_set(records, registry, capsys):
    code, _, _ = _run(capsys, records, registry.url, "--send")
    assert code == 0
    assert [authorization for *_, authorization in registry.requests] == [None, None, None]


def test_command_shows_validation_issues_and_holds_back_the_model(records, registry, capsys):
    issues = [{"severity": "VIOLATION", "path": "/", "message": "required property 'license' not found"}]
    registry.answer("urn:b", 201, {"recordStatus": "INCOMPLETE", "validationIssues": json.dumps(issues)})
    code, entries, _ = _run(capsys, records, registry.url, "--send")
    assert (code, _statuses(entries)) == (2, _all_three("failed", "published", "not sent"))
    assert entries[0]["record_status"] == "INCOMPLETE"
    assert entries[0]["issues"] == ["/: required property 'license' not found"]
    assert [record_id for _, record_id, _ in registry.requests] == ["urn:b", "urn:c"]


def test_command_continues_past_an_already_registered_record(records, registry, capsys):
    registry.answer("urn:b", 409, {"recordStatus": "VALIDATED", "reason": "never changes"})
    code, entries, _ = _run(capsys, records, registry.url, "--send")
    assert (code, _statuses(entries)) == (0, _all_three("registered", "published", "published"))
    assert entries[0]["reason"] == "never changes"


@pytest.mark.parametrize(("status", "body", "reason"), [
    (400, {"message": "no usable id"}, "no usable id"),
    (404, "<h1>Resource not found</h1>", "HTTP 404"),
    (200, "<h1>Sign in</h1>", "the answer is not valid JSON"),
    (201, {}, "the registry did not confirm VALIDATED"),
])
def test_command_explains_a_failed_record(records, registry, capsys, status, body, reason):
    registry.answer("urn:b", status, body)
    code, entries, printed = _run(capsys, records, registry.url, "--send")
    assert (code, _statuses(entries)) == (2, _all_three("failed", "published", "not sent"))
    assert entries[0]["reason"] == reason
    assert "Traceback" not in printed


def test_command_stops_when_the_registry_is_not_reachable(records, registry, capsys):
    registry.close()
    code, entries, _ = _run(capsys, records, registry.url, "--send")
    assert (code, _statuses(entries)) == (2, _all_three("failed", "not sent", "not sent"))
    assert entries[0]["reason"].startswith("could not reach the registry: ")


def test_command_does_not_print_an_unusable_token(records, registry, capsys, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, "secret\ntoken")
    code, _, printed = _run(capsys, records, registry.url, "--send")
    assert code == 2
    assert TOKEN_ENV in printed and "secret" not in printed
    assert registry.requests == []


@pytest.mark.parametrize(("content", "message"), [
    ("not json", "z.jsonld"),
    ('{"type": "ProvenanceRecord"}', "z.jsonld: a record needs an id"),
    ('{"id": "urn:z", "type": "Other"}', "z.jsonld: not a Sourcelume record"),
    ('{"id": "urn:z", "type": "ProvenanceRecord", "tokens": 9007199254740993}', "z.jsonld: "),
])
def test_command_sends_nothing_when_one_file_is_unusable(records, registry, capsys, content, message):
    (records / "z.jsonld").write_text(content, encoding="utf-8")
    code, _, printed = _run(capsys, records, registry.url, "--send")
    assert code == 2 and message in printed
    assert registry.requests == []


@pytest.mark.parametrize("endpoint", ["localhost:8082/records", "file:///tmp/records"])
def test_command_requires_an_http_endpoint(records, registry, capsys, endpoint):
    code, _, printed = _run(capsys, records, endpoint, "--send")
    assert code == 2 and "http" in printed


def test_command_rejects_a_directory_without_records(tmp_path, registry, capsys):
    code, _, printed = _run(capsys, tmp_path, registry.url, "--send")
    assert code == 2 and "no .jsonld records" in printed



def _no_proxies(monkeypatch):
    """A proxy from the environment must not answer for a .invalid name."""
    for name in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.delenv(name, raising=False)


def test_command_refuses_a_token_over_plain_http(records, capsys, monkeypatch):
    """A bearer token must not cross the network in cleartext."""
    _no_proxies(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "secret-token")
    code, entries, printed = _run(capsys, records, "http://registry.invalid/records", "--send")
    assert code == 2
    assert entries == []
    assert "plain http" in printed and "https" in printed
    assert "secret-token" not in printed


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_command_allows_a_token_on_a_loopback_address(records, registry, capsys, monkeypatch, host):
    _no_proxies(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "secret-token")
    endpoint = f"http://{host}:{registry.server.server_port}/records"
    code, entries, _ = _run(capsys, records, endpoint, "--send")
    assert (code, _statuses(entries)) == (0, _all_three("published", "published", "published"))
    assert [authorization for *_, authorization in registry.requests] == ["Bearer secret-token"] * 3


def test_command_previews_over_plain_http_without_sending(records, capsys, monkeypatch):
    _no_proxies(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "secret-token")
    code, entries, printed = _run(capsys, records, "http://registry.invalid/records")
    assert (code, _statuses(entries)) == (0, _all_three("preview", "preview", "preview"))
    assert "plain http" not in printed


def test_command_does_not_refuse_https(records, capsys, monkeypatch):
    _no_proxies(monkeypatch)
    monkeypatch.setenv(TOKEN_ENV, "secret-token")
    code, _, printed = _run(capsys, records, "https://registry.invalid/records", "--send")
    assert code == 2
    assert "could not reach the registry" in printed
    assert "plain http" not in printed
