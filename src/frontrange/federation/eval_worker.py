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

from __future__ import annotations

import argparse
from pathlib import Path

from .bundles import load_round_bundle
from .config import FederationConfig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", dest="round_path", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--max-batches", type=int)
    args = parser.parse_args(argv)
    import torch
    torch.set_num_threads(1)
    config = FederationConfig.from_file(args.config)
    bundle = load_round_bundle(args.round_path)
    model = __import__("frontrange.model", fromlist=["build_model"]).build_model(config.model_config.model, seed=config.seed)
    model.load_state_dict(bundle.state)
    dataset = __import__("frontrange.data", fromlist=["SequenceReader"]).SequenceReader(args.data, split="validation")
    result = __import__("frontrange.evaluate", fromlist=["evaluate"]).evaluate(model, dataset, max_batches=args.max_batches)
    import json
    print(json.dumps(result.__dict__, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
