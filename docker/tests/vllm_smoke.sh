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

# Serve a frontrange export with vLLM and call it the way the LLM gateway does
# (OpenAI-compatible /v1/models and /v1/completions).
#
#   docker/tests/vllm_smoke.sh /path/to/export
#   docker/tests/vllm_smoke.sh ata-systems/trashpanda-40m-titanx     # published model, pulled from Hugging Face
#
# Needs a GPU with compute capability >= 7.0 (vLLM does not run on Pascal),
# Docker with the NVIDIA Container Toolkit, curl and python3 on the host.
# Use an export of a real recipe (e.g. 40m-titanx): the tiny recipe's
# 8-wide attention heads are below what vLLM's kernels support.
#
# Settings (environment):
#   VLLM_IMAGE  image to test with; pin it to the version the gateway runs
#   GPU         GPU index to use (default 0)
#   PORT        host port, bound to 127.0.0.1 only (default 18000)
#   DTYPE       vLLM --dtype (default auto: FP16 for an FP32 export)
#   GPU_UTIL    vLLM --gpu-memory-utilization (default 0.30)
#   MAX_LEN     vLLM --max-model-len (default 512, the small recipes' context)
#   HF_HOME     Hugging Face cache with the token, for a private repo id
#               (default ~/.cache/huggingface); HF_TOKEN, if set, wins
set -euo pipefail

MODEL=${1:?usage: vllm_smoke.sh EXPORT_DIR|REPO_ID}
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.31.0}
GPU=${GPU:-0}
PORT=${PORT:-18000}
DTYPE=${DTYPE:-auto}
GPU_UTIL=${GPU_UTIL:-0.30}
MAX_LEN=${MAX_LEN:-512}
NAME="tp-vllm-smoke-$$"
SERVED="frontrange-smoke"
BASE="http://127.0.0.1:${PORT}"

if [[ -d "$MODEL" ]]; then
  EXPORT=$(realpath "$MODEL")
  [[ -f "$EXPORT/config.json" && -f "$EXPORT/model.safetensors" ]] || { echo "FAIL: $EXPORT is not a frontrange export"; exit 1; }
  SOURCE=(-v "$EXPORT:/models/tp:ro")
  TARGET=/models/tp
else
  # A Hugging Face repo id: vLLM downloads it, using the token for private repos.
  HF_CACHE=${HF_HOME:-$HOME/.cache/huggingface}
  if [[ -z "${HF_TOKEN:-}" && -r "$HF_CACHE/token" ]]; then HF_TOKEN=$(<"$HF_CACHE/token"); fi
  export HF_TOKEN
  SOURCE=(-v "$HF_CACHE:/root/.cache/huggingface" -e HF_TOKEN)
  TARGET=$MODEL
fi

cap=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader -i "$GPU" | tr -d ' ')
if awk -v c="$cap" 'BEGIN { exit !(c < 7.0) }'; then
  echo "SKIP: GPU $GPU is compute capability $cap; vLLM needs 7.0 or newer (use Ollama or llama.cpp on this host)"
  exit 2
fi

cleanup() {
  status=$?
  if [[ $status -ne 0 ]]; then
    echo "--- last vLLM log lines ---" >&2
    docker logs --tail 60 "$NAME" >&2 2>/dev/null || true
  fi
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  exit $status
}
trap cleanup EXIT

echo "[start] $VLLM_IMAGE on GPU $GPU (compute $cap), model $MODEL"
# The image's entrypoint is `vllm serve`, so the model path is the first argument.
docker run -d --name "$NAME" --gpus "device=$GPU" --ipc=host \
  -p "127.0.0.1:${PORT}:8000" \
  "${SOURCE[@]}" \
  "$VLLM_IMAGE" "$TARGET" \
  --served-model-name "$SERVED" \
  --max-model-len "$MAX_LEN" \
  --dtype "$DTYPE" \
  --gpu-memory-utilization "$GPU_UTIL" \
  --enforce-eager >/dev/null

echo "[wait] for $BASE/health (up to 5 minutes)"
for _ in $(seq 1 150); do
  if curl -fsS "$BASE/health" >/dev/null 2>&1; then break; fi
  if ! docker ps -q --filter "name=^${NAME}$" | grep -q .; then echo "FAIL: vLLM exited during startup"; exit 1; fi
  sleep 2
done
curl -fsS "$BASE/health" >/dev/null || { echo "FAIL: vLLM never became healthy"; exit 1; }

echo "[models]"
curl -fsS "$BASE/v1/models" | python3 -c "
import json, sys
ids = [m['id'] for m in json.load(sys.stdin)['data']]
assert '$SERVED' in ids, ids
print('  served:', ids)"

echo "[completion]"
curl -fsS "$BASE/v1/completions" -H 'Content-Type: application/json' \
  -d "{\"model\": \"$SERVED\", \"prompt\": \"The water cycle\", \"max_tokens\": 24, \"temperature\": 0}" \
  | python3 -c "
import json, sys
r = json.load(sys.stdin)
text = r['choices'][0]['text']
used = r['usage']['completion_tokens']
assert used > 0 and text.strip(), r
print('  tokens:', used)
print('  text  :', repr(text))"

echo "PASS: vLLM served $MODEL through the OpenAI API"
