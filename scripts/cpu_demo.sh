#!/usr/bin/env bash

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

# cpu_demo.sh: the CPU quickstart (docs/getting-started.md) in one command.
# Install first, then run from anywhere:
#   bash scripts/cpu_demo.sh            # llama
#   bash scripts/cpu_demo.sh gpt2
# Set PYTHON to use a particular interpreter.

# "sh cpu_demo.sh" on Linux may use dash, which lacks pipefail.
[ -n "${BASH_VERSION:-}" ] || exec bash "$0" "$@"

set -euo pipefail

MODEL="${1:-llama}"
case "$MODEL" in llama|gpt2) ;; *) echo "usage: $0 [llama|gpt2]" >&2; exit 2 ;; esac
PYTHON="${PYTHON:-python}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
"$PYTHON" -c 'import frontrange, torch' || {
  echo "Install first: see docs/getting-started.md" >&2; exit 1; }

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export DEMO="$(mktemp -d)"
step() { printf '\n==> %s\n' "$*"; }
note() { printf '    %s\n' "$@"; }
fr() { "$PYTHON" -m frontrange "$@"; }

step "Generating synthetic data in $DEMO"
note "Made-up 'words' w0 to w28. This tests the pipeline, not language quality."
"$PYTHON" - <<'PY'
import json, os
from pathlib import Path

root = Path(os.environ["DEMO"])
for name, documents, words, offset in (("train", 8, 128, 0), ("validation", 4, 96, 13)):
    with (root / f"{name}.jsonl").open("w", encoding="utf-8") as handle:
        for document in range(documents):
            text = " ".join(f"w{(i + document + offset) % 29}" for i in range(words))
            handle.write(json.dumps({"text": text}) + "\n")
PY

step "Prepare"
note "Turns the text into token files and records counts and hashes."
fr prepare --model "$MODEL" --recipe tiny --train "$DEMO/train.jsonl" \
  --validation "$DEMO/validation.jsonl" --output "$DEMO/prepared"
step "Train to step 3"
note "Stops halfway on purpose and saves a checkpoint."
fr train --model "$MODEL" --recipe tiny --data "$DEMO/prepared" \
  --output "$DEMO/run" --max-steps 3
step "Resume to step 6"
note "Restarts from that checkpoint. update_step should go from 3 to 6."
fr train --data "$DEMO/prepared" --output "$DEMO/run" \
  --resume "$DEMO/run/checkpoint-00000003.pt"
CKPT="$DEMO/run/checkpoint-00000006.pt"
step "Evaluate"
note "Loss on held-out data (lower is better). Random guessing over 32 tokens" \
  "is about 3.47, so expect only a little better than that."
fr evaluate --checkpoint "$CKPT" --data "$DEMO/prepared" --max-batches 2
step "Sample"
note "Expect word salad: six training steps are far too few to learn the pattern."
fr sample --checkpoint "$CKPT" --prompt 'w0 w1' --max-new-tokens 8 --seed 42
step "Export and check against the checkpoint"
note "Saves a Hugging Face model folder and reloads it. Success looks like" \
  "'greedy tokens identical: True'. The text after '--- w0 w1' is also word salad."
fr export --checkpoint "$CKPT" --output "$DEMO/export"
"$PYTHON" "$ROOT/scripts/run_export.py" "$DEMO/export" --prompt 'w0 w1' --max-new-tokens 8 --check "$CKPT"

step "Done: the whole pipeline ran"
note "You prepared data, trained, resumed, evaluated, sampled and exported a model," \
  "and the export matched its checkpoint." \
  "Checkpoints:    $DEMO/run" \
  "Exported model: $DEMO/export  (model.safetensors)"