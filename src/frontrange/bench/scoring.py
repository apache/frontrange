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

"""Log-likelihood scoring for frontrange checkpoints and Hugging Face models.

Every task reduces to two questions a causal LM can answer:

* how likely is CONTINUATION after CONTEXT (multiple choice, minimal pairs,
  bits per byte of a gold answer), and
* how many bits does the model need for a whole TEXT (held-out bits per byte).

Both are computed the same way for our checkpoints and for public baselines
(GPT-2, Pythia, SmolLM2, or a frontrange export), so scores are comparable.
Cross-tokenizer comparisons use bits per byte of UTF-8 text, never per token.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore

LN2 = math.log(2)


@dataclass(frozen=True)
class Score:
    logprob: float  # natural-log probability of the continuation, summed
    tokens: int     # continuation tokens scored
    greedy: bool    # every continuation token was the argmax


class Scorer:
    """A causal LM plus its tokenizer. Build with :func:`load_scorer`."""

    def __init__(self, model: Any, tokenizer: Any, *, max_length: int, prefix_token: int, device: str, identity: dict, batch_size: int = 32):
        if torch is None:
            raise RuntimeError("scoring requires PyTorch")
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.max_length = int(max_length)
        self.prefix_token = int(prefix_token)
        self.device = device
        self.identity = identity
        self.batch_size = batch_size

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def split(self, context: str, continuation: str) -> tuple[list[int], list[int]]:
        """Tokenize so the continuation's tokens are exactly those added after
        the context (lm-eval-harness convention: a trailing space moves to the
        continuation)."""
        if context.endswith(" ") and continuation and not continuation.startswith(" "):
            context, continuation = context[:-1], " " + continuation
        if not context:
            return [self.prefix_token], self.encode(continuation)
        context_ids = self.encode(context)
        whole = self.encode(context + continuation)
        if whole[: len(context_ids)] != context_ids:
            # Tokenization merged across the boundary; fall back to separate encoding.
            return [self.prefix_token] + context_ids, self.encode(continuation)
        return [self.prefix_token] + context_ids, whole[len(context_ids):]

    def loglikelihood(self, requests: Sequence[tuple[str, str]]) -> list[Score]:
        return self.loglikelihood_ids([self.split(c, x) for c, x in requests])

    def loglikelihood_ids(self, requests: Sequence[tuple[list[int], list[int]]]) -> list[Score]:
        results: list[Score | None] = [None] * len(requests)
        order = sorted(range(len(requests)), key=lambda i: -(len(requests[i][0]) + len(requests[i][1])))
        with torch.no_grad():
            for start in range(0, len(order), self.batch_size):
                chunk = order[start:start + self.batch_size]
                rows, spans = [], []
                for i in chunk:
                    context, continuation = requests[i]
                    if not continuation:
                        raise ValueError("empty continuation")
                    full = (list(context) + list(continuation))[-(self.max_length + 1):]
                    n_cont = min(len(continuation), len(full) - 1)
                    rows.append(full)
                    spans.append(n_cont)
                width = max(len(r) for r in rows) - 1
                inputs = torch.zeros((len(rows), width), dtype=torch.long)
                for r, row in enumerate(rows):
                    inputs[r, : len(row) - 1] = torch.tensor(row[:-1])
                logits = self.model(input_ids=inputs.to(self.device)).logits
                for r, (row, n_cont) in enumerate(zip(rows, spans)):
                    length = len(row) - 1
                    # Normalize only the positions we score: a full-batch
                    # log-softmax over a 50k vocabulary does not fit on 12 GB.
                    logprobs = F.log_softmax(logits[r, length - n_cont:length].float(), dim=-1)
                    targets = torch.tensor(row[-n_cont:], device=logprobs.device)
                    picked = logprobs.gather(1, targets[:, None]).squeeze(1)
                    greedy = bool((logprobs.argmax(-1) == targets).all().item())
                    results[chunk[r]] = Score(float(picked.sum().item()), n_cont, greedy)
                del logits
        return [r for r in results if r is not None]

    def text_nll(self, texts: Sequence[str]) -> list[tuple[float, int]]:
        """Total negative log-likelihood (nats) and token count of each text,
        predicted from a document start, in disjoint windows of max_length."""
        requests, owners = [], []
        for t, text in enumerate(texts):
            ids = [self.prefix_token] + self.encode(text)
            step = self.max_length
            for start in range(0, len(ids) - 1, step):
                window = ids[start:start + step + 1]
                if len(window) < 2:
                    continue
                requests.append(([window[0]], window[1:]) if start == 0 else (window[:1], window[1:]))
                owners.append(t)
        scores = self.loglikelihood_ids(requests)
        totals = [[0.0, 0] for _ in texts]
        for owner, score in zip(owners, scores):
            totals[owner][0] -= score.logprob
            totals[owner][1] += score.tokens
        return [(nll, n) for nll, n in totals]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_scorer(spec: str, *, device: str = "cpu", batch_size: int = 32, hash_weights: bool = True) -> Scorer:
    """``spec`` is a frontrange checkpoint (file, or run folder = newest),
    ``hf:REPO_OR_FOLDER[@REVISION]`` for any causal LM (a frontrange export
    folder included)."""
    if spec.startswith("hf:"):
        return _load_hf(spec[3:], device=device, batch_size=batch_size)
    from ..cli import _checkpoint_model, _latest_checkpoint

    path = _latest_checkpoint(Path(spec))
    config, model, tokenizer = _checkpoint_model(path)
    eos = getattr(tokenizer, "eos_token_id", None)
    identity = {
        "kind": "trashpanda-checkpoint",
        "path": str(path),
        "sha256": _sha256_file(path) if hash_weights else None,
        "recipe": getattr(config, "name", None),
        "parameters": sum(p.numel() for p in model.parameters()),
        "context_length": config.model.context_length,
        "tokenizer": config.data.tokenizer_name,
    }
    try:
        import torch as _torch
        state = _torch.load(path, map_location="cpu", weights_only=False).get("state", {})
        identity["update_step"] = state.get("update_step")
        identity["consumed_tokens"] = state.get("consumed_tokens")
    except Exception:  # pragma: no cover - identity is best-effort
        pass
    return Scorer(model, tokenizer, max_length=config.model.context_length, prefix_token=eos if eos is not None else 2, device=device, identity=identity, batch_size=batch_size)


def _local_bundle_identity(root: Path) -> dict[str, str]:
    """Bind benchmark results only to a complete, verified local artifact."""
    from ..provenance import COMPAT_MANIFEST_NAME, MANIFEST_NAME, load_bundle_manifest, parse_json, verify_bundle

    sidecar = root / COMPAT_MANIFEST_NAME
    if (root / MANIFEST_NAME).is_file():
        check = verify_bundle(root)
        if not check.ok or check.completeness["status"] != "complete":
            raise ValueError(f"invalid model bundle: {check.integrity}, {check.completeness}")
        manifest = load_bundle_manifest(root)
        if manifest.get("artifact_id") != check.artifact_id:
            raise ValueError("model bundle changed during verification")
        kind = {
            "hf-import": "hf-import",
            "hf-export": "trashpanda-export",
            "federated-hf-export": "trashpanda-export",
        }.get(manifest.get("artifact_type"), "huggingface")
        return {"kind": kind, "provenance": check.artifact_id}
    if (root / "provenance/records").exists():
        raise ValueError("missing model bundle manifest")
    if sidecar.is_file():
        # Legacy exports used EOS as prefix but have no verifiable artifact ID.
        metadata = parse_json(sidecar.read_bytes())
        if not isinstance(metadata, Mapping):
            raise ValueError("legacy sidecar is not a JSON object")
        if metadata.get("manifest") or metadata.get("artifact_id"):
            raise ValueError("missing model bundle manifest")
        return {"kind": "trashpanda-export"}
    return {}


def resolve_hf_target(target: str) -> tuple[str, str | None]:
    """Prefer literal local paths, including directories containing '@'."""
    if Path(target).is_dir():
        return target, None
    name, separator, revision = target.partition("@")
    if separator and Path(name).is_dir():
        raise ValueError(f"local model directory does not exist: {target}")
    return name, revision or None


def _load_hf(target: str, *, device: str, batch_size: int) -> Scorer:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name, revision = resolve_hf_target(target)
    local = Path(name).is_dir()
    bundle = _local_bundle_identity(Path(name)) if local else {}
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision).float()
    config = model.config
    max_length = getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", None) or getattr(config, "context_length", 1024)
    max_length = min(int(max_length), 2048)
    prefix = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
    resolved = revision
    commit = getattr(config, "_commit_hash", None)
    identity = {
        "kind": "huggingface",
        "name": name,
        "revision": commit or resolved or ("local" if local else None),
        "parameters": sum(p.numel() for p in model.parameters()),
        "context_length": max_length,
    }
    identity.update(bundle)
    if identity["kind"] == "trashpanda-export":
        # Front Range training uses EOS between documents and no BOS.
        prefix = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else prefix
    return Scorer(model, tokenizer, max_length=max_length, prefix_token=prefix if prefix is not None else 0, device=device, identity=identity, batch_size=batch_size)


def bits_per_byte(nll_nats: float, text: str) -> float:
    n_bytes = len(text.encode("utf-8"))
    return nll_nats / LN2 / n_bytes if n_bytes else float("nan")
