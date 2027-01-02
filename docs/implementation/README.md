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

# Current implementation

[Executive summary](../../README.md) · [Proposed capabilities](../roadmap/README.md)

This describes the checked-in code, not every acceptance criterion in the First
Model issues. Implementation exists; completing the production run and providing
organizational supply-chain assurances are separate claims.

| Boundary | Source | Details |
| --- | --- | --- |
| CLI and recipes | [`cli.py`](../../src/frontrange/cli.py), [`config.py`](../../src/frontrange/config.py) | [Quickstart](../getting-started.md), [training](training.md) |
| Tokenizer and input preparation | [`tokenizer.py`](../../src/frontrange/tokenizer.py), [`prepare.py`](../../src/frontrange/prepare.py) | [Data](data.md) |
| Dataset reader and sampler | [`data.py`](../../src/frontrange/data.py) | [Data](data.md), [recovery](training.md) |
| Model and training loop | [`model.py`](../../src/frontrange/model.py), [`train.py`](../../src/frontrange/train.py) | [Training](training.md) |
| State persistence | [`checkpoint.py`](../../src/frontrange/checkpoint.py) | [Recovery and limitations](training.md) |
| Evaluation and native HF files | [`evaluate.py`](../../src/frontrange/evaluate.py), [`export.py`](../../src/frontrange/export.py) | [Evaluation/export](export.md) |
| Metadata across these boundaries | `frontrange.provenance`, manifests, checkpoint payloads, metrics | [Portable provenance](provenance.md) |
| Optional Sourcelume exchange | `frontrange.provenance.exchange`, `sourcelume_export`, `sourcelume_publish` | [Sourcelume interoperability](sourcelume.md) |
| Local federation protocol | `frontrange.federation.config`, `bundles`, `participant`, `aggregate`, `coordinator`, `runner` | [Federation implementation](federation.md), [Federation quickstart](../getting-started-federation.md) |

## Validation boundaries

The [tests](../../tests) cover recipe/config validation, tiny model construction,
preparation, token accounting, both model lifecycles, exact CPU split-run
recovery, canonical provenance records, tamper detection, policy comparison,
portable native exports, federation aggregation and invalid contributions,
coordinator crash recovery, multi-process participant recovery, held-out
metrics, baselines and public export evidence. The complete commands and CI
boundaries are documented in [Testing and CI](../testing.md). These tests are
not evidence of legal compliance, independent factual assurance, federated
privacy, or public registry publication.

Documentation of these gaps is not a fix for them. The [first-model completion
plan](../roadmap/first-model.md) identifies the next validation and recovery work.

- [Latent cognition v1](cognition.md): experimental tensor wire, local memory,
  freeze plans and composite formats, separate from the causal-LM contracts.
