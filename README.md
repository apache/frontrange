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

# Front Range

**Open-weight models with an accountable supply chain.**

Organizations that want to use an open-weight model increasingly have to answer
questions a model card can't: which data went into it, who approved that data,
how the model was produced, and whether anyone can check. Front Range is a
workflow for training models on data an organization has reviewed and approved,
and delivering the weights with a portable, verifiable record of their lineage.

It is built for the engineers who train models and for the security, legal,
procurement and governance teams who decide whether a model can be used. It
builds on PyTorch, Hugging Face Transformers and existing provenance standards
rather than replacing them. [Vision and boundaries →](docs/vision.md)

Front Range is developed at [The Apache Software Foundation](https://www.apache.org/)
as part of the [Responsible AI Initiative](https://rai.apache.org/).

## How it works

1. **Prepare** approved data into token shards, recording each source, version and hash.
2. **Train** a supported architecture from scratch, with checkpoints that resume
   with the same data order, optimizer and random state.
3. **Evaluate and export** native Hugging Face weights and tokenizer files, checked
   against the checkpoint they came from.
4. **Verify** the exported bundle offline: the provenance records link the weights
   back to their data, configuration and training run.

Provenance records are evidence, not a certification, legal conclusion, safety
verdict or privacy guarantee. A hash proves which bytes were used; whether the
organization had permission to use them remains its own decision.

## What is implemented

| Capability | Current scope and implementation details |
| --- | --- |
| Local data preparation | Separate train/validation JSONL → token shards, counts, and integrity hashes. [How data flows](docs/implementation/data.md) |
| Training and checkpoint state | Llama, GPT-2, and Qwen3 recipes selected with `--model` (including the deep-and-thin `cognitive-core` recipe), token-budgeted PyTorch training, model/optimizer/RNG/sampler saves and resume support. [Supported models](docs/models.md) · [Cognitive core](docs/cognitive-core.md) · [How training and recovery work—and their limits](docs/implementation/training.md) |
| CLI-selectable models | `--model llama`, `--model gpt2`, and `--model qwen3` use explicit native Hugging Face adapters; architecture identity is retained through checkpoints, resume, evaluation, and export. [Supported models](docs/models.md) |
| Evaluation and model export | Loss/perplexity, sampling, and native Hugging Face model/tokenizer files, checked against the checkpoint with `scripts/run_export.py --check`. [How evaluation and export work](docs/implementation/export.md) |
| [Pretrained model import](#import-a-pretrained-model) | Copy local or Hub safetensors weights and tokenizer files into a portable bundle for offline verification and benchmarking. |
| Container images | `pascal` (CUDA 12.6) and `modern` (CUDA 13.0) images from one Dockerfile, a host test script through transformers and vLLM, CI publishing to GHCR, and Hugging Face publishing for exports. [Containers](docs/containers.md) |
| Provenance-carrying checkpoints/exports | Versioned input/preparation/run/evaluation/artifact records, canonical identities, payload hashes, offline verification, and native HF export bundles. Adopters still provide policy/trust and interpret claims. [Implementation contract](docs/implementation/provenance.md) |
| Optional Sourcelume exchange | Offline export of Sourcelume 0.0.1 dataset and training records and an explicit `provenance publish` command that reports the registry verdict; nothing publishes implicitly. [Integration boundary](docs/implementation/sourcelume.md) |
| Local federated training prototype | Two local CPU participant processes, bounded round-local training, deterministic weighted averaging, crash-resumable file exchange, held-out evaluation, and portable round provenance using synthetic data. This is a research fixture, not a privacy guarantee or cross-machine service. [Federation implementation](docs/implementation/federation.md) · [Quickstart](docs/getting-started-federation.md) |

## What is next

| Direction | Proposed implementation |
| --- | --- |
| Optional provenance integrations | Additional standards mappings and adopter policy/trust tooling beyond the implemented Sourcelume export and explicit publish command. [Integration boundary](docs/implementation/sourcelume.md) |
| More model architectures | Add explicit adapters for additional model families while preserving evidence and recovery contracts. [Supported models and roadmap](docs/models.md) · [Roadmap](docs/roadmap/model-selection.md) |
| Federated training next steps | Extend the local fixture to cross-machine/cross-organization transport, authenticated participation, threat-model validation, secure aggregation/differential privacy, and larger-scale evaluation. These remain proposed capabilities. [Roadmap](docs/roadmap/federated-training.md) |

Additional model families and cross-organization/privacy-protected federation remain proposed capabilities.
The provenance CLI is a working local feature; it does not publish implicitly.
The [roadmap](docs/roadmap/README.md) tracks remaining first-model work.

## Where Front Range fits

- **Apache Sourcelume Sample** demonstrates training-data provenance records and
  registry exchange. Front Range includes an optional, explicitly invoked
  Sourcelume exchange adapter and an explicit publish command; local provenance
  and verification remain independent of any registry, and nothing publishes
  implicitly.
- **OLMo / OLMo-core** provide open models and research training infrastructure.
  Front Range's intended focus is the organization's approved inputs and evidence
  for *its* model, rather than another model family or general training framework.

[Detailed comparison, current gaps, and upstream sources →](docs/comparisons.md)

## Get started

[Browse the technical documentation](docs/README.md) or [preview the website locally](website/README.md).

- [Google Colab walkthrough](examples/frontrange_colab.ipynb) · [Open in Colab](https://colab.research.google.com/github/apache/frontrange/blob/main/examples/frontrange_colab.ipynb):
  select Llama or GPT-2, persist data and checkpoints in Google Drive, resume across
  sessions, and inspect/export a provenance-carrying model.
- [CPU quickstart](docs/getting-started.md): exercise preparation, training, resume,
  evaluation, and offline export without a GPU or downloaded training data.
- [Workstation scripts](docs/workstation.md): one-command training and benchmarking on a
  local GPU machine, with GPU blower and case fan control.
- [Small local GPU guide](docs/small-gpu.md): install, prepare, train, and resume the
  `22m-gtx1060` and `40m-titanx` recipes on consumer NVIDIA cards, and split each
  update across several cards with `--gpus`.
- [Cognitive core guide](docs/cognitive-core.md): the deep-and-thin `cognitive-core`
  recipe and native `--model qwen3` adapter (`Qwen3ForCausalLM`).
- [Offline provenance fixture](docs/getting-started.md#run-the-offline-provenance-fixture):
  two synthetic sources, a real 100-parameter CPU model, resume evidence, and
  relocatable verification.
- [Local federated training quickstart](docs/getting-started-federation.md): run two
  synthetic participants, resume a local round, evaluate and export offline.
- [Implementation map](docs/implementation/README.md): source modules and current limitations.
- [Testing and CI](docs/testing.md): run the bounded feature acceptance suite and inspect CI/release validation evidence.
- [Data and compute examples](docs/experiments.md): optional FineWeb-Edu and A100/Colab workflows, and records of early runs.

The command-line tool and Python package are named `frontrange`. Identifiers
already written into checkpoints, prepared data and provenance records, such as
`trashpanda.checkpoint.v1` and `trashpanda-provenance.json`, keep the project's
earlier name so that existing files still load and verify.

## Import a pretrained model

After [installing the package](docs/getting-started.md), choose a new output
directory. The first command downloads the model into the Hugging Face cache
and creates an independent copy. Allow space for both.

```bash
frontrange import --model Qwen/Qwen3-0.6B --output models/qwen3
frontrange provenance inspect models/qwen3 --json
frontrange provenance verify models/qwen3 --json
HF_HUB_OFFLINE=1 frontrange bench run --model hf:models/qwen3 \
  --tasks quick --device cpu --batch-size 1 --limit 2 --output results/qwen3
```

Use `--revision` for a Hub branch, tag or commit and `--offline` to require
cached files. The input record captures the requested revision and resolved
commit. Pass `--model ./path/to/model` without a revision for a local directory
or a Hub cache snapshot. A local source ID covers all copied files, including
selected documentation. Changing a copied README changes this ID.
The input record counts files checked against Hub cache blob digests.
These checks detect cache corruption and do not authenticate the upstream commit.

Import supports native Llama, GPT-2 and Qwen3 causal LMs with locally loadable
tokenizers and named chat templates. It preserves versioned model configurations
(such as `config.4.0.0.json` listed in `config.json` under `configuration_files`)
and versioned tokenizer files so Transformers can select them offline.
Supply either `model.safetensors` or an indexed set of shards. Import rejects
directories containing both layouts.
Merge any PEFT adapter into the base model before importing. Local adapter
files or a Hub `adapter_config.json` cause import to stop.
It checks file hashes, shard membership, tensor names and shapes against a
model constructed on PyTorch's meta device. It also checks that tokenizer IDs
fit the input embedding table and loads the generation configuration if present.
These structural checks do not run inference or custom model code.

Use existing Front Range bundles directly to preserve their lineage and
scoring conventions. Import refuses to replace existing evidence. For a
local bundle, `bench` verifies integrity and record completeness before
loading the model and reporting its artifact ID. Keep benchmark output outside
the local model directory. Existing directory names containing `@` are treated
as literal paths.

The evidence covers the imported files. Upstream training data remains
unknown. The bundle has no optimizer or sampler state for `train --resume`.

## Community

- **Mailing list:** [dev@frontrange.apache.org](https://lists.apache.org/list.html?dev@frontrange.apache.org)
  for design discussion, proposals and questions. Subscribe by emailing
  dev-subscribe@frontrange.apache.org.
- **Issues:** [apache/frontrange issues](https://github.com/apache/frontrange/issues)
  for agreed work and bugs.
- **Contributing:** read [CONTRIBUTING.md](CONTRIBUTING.md) before proposing a
  substantial change.

## History

Front Range began as Trashpanda at AtA Systems. Its early milestones, such as
the [first ~300M-parameter model](docs/roadmap/first-model.md) and bounded A100
benchmark runs, exercise the training path; they are a foundation for the
workflow above, not its goal. Their records, the research
wiki and discussions, and the cognition experiments' tests stay in the
[Trashpanda repository](https://github.com/AtA-Systems/trashpanda).
[Trashpanda Research](https://github.com/AtA-Systems/trashpanda-research) holds
experiment protocols, runners and evidence. The
[latent cognition prototype](docs/getting-started-cognition.md) remains here as
an experimental recipe; it doesn't change the Qwen3 `cognitive-core` recipe or
native Hugging Face exports.

## License

Front Range is [Apache-2.0 licensed](LICENSE); see also [NOTICE](NOTICE). The
license covers project code. Rights to data, tokenizers and trained weights need
separate review. "Approved data" means approved under an organization's policy,
not automatically safe, legally cleared, or certified by Front Range.
