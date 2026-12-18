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

"""Load a frontrange export with Hugging Face transformers and generate text.

An export (``frontrange export``) is a standard Hugging Face model folder, so
this script needs only torch and transformers, the same as anyone you hand the
model to. ``--check`` also needs frontrange: it rebuilds the model from the
training checkpoint and confirms the export gives the same logits and the same
greedy tokens (``frontrange.export.compare_export``).

  python scripts/run_export.py /data/runs/40m-titanx-export
  python scripts/run_export.py ata-systems/trashpanda-40m-titanx          # from Hugging Face
  python scripts/run_export.py /data/runs/40m-titanx-export --prompt "Photosynthesis is" --greedy
  python scripts/run_export.py /data/runs/40m-titanx-export \\
      --check /data/runs/40m-titanx/checkpoint-00012231.pt
"""
import argparse
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_PROMPTS = ["The water cycle", "In 1905, Albert Einstein", "Photosynthesis is"]


def dtype_kwargs(dtype):
    # transformers renamed torch_dtype to dtype in 4.56
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("export", help="folder written by `frontrange export`, or a Hugging Face repo id")
    parser.add_argument("--revision", help="branch, tag or commit when EXPORT is a repo id")
    parser.add_argument("--prompt", action="append", help="repeatable; default: three sample prompts")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--greedy", action="store_true", help="always take the most likely token")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--check", metavar="CHECKPOINT", help="confirm the export matches this frontrange checkpoint")
    args = parser.parse_args()
    prompts = args.prompt or DEFAULT_PROMPTS
    if not Path(args.export).is_dir():
        from huggingface_hub import snapshot_download

        local = snapshot_download(args.export, repo_type="model", revision=args.revision)
        print(f"downloaded {args.export}{'@' + args.revision if args.revision else ''} to {local}")
        args.export = local

    tokenizer = AutoTokenizer.from_pretrained(args.export, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.export, local_files_only=True, **dtype_kwargs(torch.float32))
    model = model.to(args.device).eval()
    parameters = sum(t.numel() for t in model.parameters())
    print(f"loaded {model.config.architectures[0]}: {parameters / 1e6:.1f}M parameters, "
          f"context {model.config.max_position_embeddings} tokens, on {args.device}")

    if args.check:
        from frontrange.export import compare_export

        report = compare_export(args.check, args.export, prompt=prompts[0], device=args.device)
        print(f"check: max logit difference {report['max_abs_logit_diff']:.2e}, "
              f"greedy tokens identical: {report['greedy_match']}")
        if not report["ok"]:
            raise SystemExit("export does NOT match the checkpoint: " + "; ".join(report["problems"]))

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for prompt in prompts:
        torch.manual_seed(args.seed)
        ids = tokenizer(prompt, return_tensors="pt").to(args.device)
        sampling = {} if args.greedy else {"do_sample": True, "temperature": args.temperature, "top_k": args.top_k}
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=args.max_new_tokens, pad_token_id=pad,
                                 **({"do_sample": False} if args.greedy else sampling))
        print(f"\n--- {prompt}\n{tokenizer.decode(out[0], skip_special_tokens=True)}")


if __name__ == "__main__":
    main()
