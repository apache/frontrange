<!--
  Licensed to the Apache Software Foundation (ASF) under one
  or more contributor license agreements.  See the NOTICE file
  distributed with this work for additional information
  regarding copyright ownership.  The ASF licenses this file
  to you under the Apache License, Version 2.0 (the
  "License"); you may not use this file except in compliance
  with the License.  You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

  Unless required by applicable law or agreed to in writing,
  software distributed under the License is distributed on an
  "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
  KIND, either express or implied.  See the License for the
  specific language governing permissions and limitations
  under the License.
-->

# frontrange container images

The full guide (file layout, image configuration, how `docker run` works, testing,
publishing to GHCR and Hugging Face, serving with vLLM) is
[docs/containers.md](../docs/containers.md). The short version:

| Flavor | PyTorch | GPUs | Host driver |
|---|---|---|---|
| `pascal` | 2.14, CUDA 12.6 | Pascal, Volta, up to Hopper | 525+ |
| `modern` | 2.14, CUDA 13.0 | Turing through Blackwell | 580+ |

```bash
# build (from the repository root)
docker build -f docker/Dockerfile --build-arg FLAVOR=pascal -t frontrange:dev-pascal .
docker build -f docker/Dockerfile --build-arg FLAVOR=modern -t frontrange:dev-modern .

# test on this host
docker/test-image.sh frontrange:dev-pascal --data /data/datasets/fw-40m-titanx
docker/test-image.sh frontrange:dev-modern --data /data/datasets/fw-40m-titanx --vllm
docker/test-image.sh frontrange:dev-pascal --hub-model ata-systems/trashpanda-40m-titanx   # a published model

# train
docker run --rm --gpus all --ipc=host --shm-size=8g --user "$(id -u):$(id -g)" -e HOME=/work \
  -v /data/datasets/fw-40m-titanx:/data/prepared:ro -v /data/runs:/runs -v /data/models/huggingface:/hf \
  frontrange:dev-pascal python -m frontrange train --recipe 40m-titanx --data /data/prepared --output /runs/40m-titanx --gpus 2
```

Files here:

- `Dockerfile`: both flavors (`--build-arg FLAVOR=pascal|modern`)
- `test-image.sh`: tests an image on a host, stage by stage
- `tests/e2e.py`: train → evaluate → sample → export → provenance → transformers; `--mode hub` checks a published model
- `tests/vllm_smoke.sh`: serves an export folder or a Hugging Face repo id with vLLM and calls its OpenAI API
