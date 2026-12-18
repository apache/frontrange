#!/usr/bin/env python3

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

"""Bounded smoke test for an installed Front Range distribution.

The script intentionally runs outside the source checkout in release CI. It
uses only generated text and validates all model adapters plus federation.
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run(*args: str, cwd: Path) -> str:
    result = subprocess.run([sys.executable, "-m", "frontrange", *args], cwd=cwd, text=True, capture_output=True, timeout=180)
    if result.returncode:
        raise SystemExit(f"failed: {' '.join(args)}\nstdout={result.stdout}\nstderr={result.stderr}")
    return result.stdout


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="frontrange-release-smoke-") as temporary:
        root = Path(temporary)
        train = root / "train.jsonl"
        validation = root / "validation.jsonl"
        train.write_text("".join(json.dumps({"text": " ".join(f"w{i % 29}" for i in range(256))}) + "\n" for _ in range(8)), encoding="utf-8")
        validation.write_text(json.dumps({"text": " ".join(f"w{i % 29}" for i in range(128))}) + "\n", encoding="utf-8")
        for architecture in ("llama", "gpt2", "qwen3"):
            prepared = root / f"prepared-{architecture}"
            run("prepare", "--model", architecture, "--recipe", "tiny", "--train", str(train), "--validation", str(validation), "--output", str(prepared), cwd=root)
            run_dir = root / f"run-{architecture}"
            run("train", "--model", architecture, "--recipe", "tiny", "--data", str(prepared), "--output", str(run_dir), "--tokens", "744", cwd=root)
            checkpoint = run_dir / "checkpoint-00000006.pt"
            run("evaluate", "--checkpoint", str(checkpoint), "--data", str(prepared), "--max-batches", "1", cwd=root)
            exported = root / f"export-{architecture}"
            run("export", "--checkpoint", str(checkpoint), "--output", str(exported), cwd=root)
            run("provenance", "verify", str(exported), "--json", cwd=root)
        federation = root / "federation"
        run("federate", "demo", "--output", str(federation), cwd=root)
        run("federate", "export", "--run", str(federation / "run"), "--output", str(root / "federated-export"), cwd=root)
        run("provenance", "verify", str(root / "federated-export"), "--json", cwd=root)
    print("release smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
