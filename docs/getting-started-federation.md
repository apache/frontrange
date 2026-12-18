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

# Local federated training quickstart

After installing the project and its test dependencies, run the complete
synthetic fixture without a GPU, account, download or runtime network access:

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export FED_DEMO="$(mktemp -d)"
python -m frontrange federate demo --output "$FED_DEMO"
python -m frontrange federate evaluate --run "$FED_DEMO/run"
python -m frontrange federate export --run "$FED_DEMO/run" --output "$FED_DEMO/export"
python -m frontrange provenance verify "$FED_DEMO/export" --json
```

Add `--compare-baselines` to the demo command to train local-only and pooled
synthetic comparison models from the same initial tensors. The report is written
to `run/baseline-comparison.json`; it is a measurement fixture, not a quality
claim.

The demo creates two distinct synthetic prepared datasets under `fixture/`,
launches separate `alice` and `bob` worker processes for three rounds, and
stores the coordinator ledger under `run/`. A successful default run reports
`current_round: 3` and `target_count: 1488` (496 targets per round).

To resume a run after a worker or coordinator interruption:

```bash
python -m frontrange federate run --resume "$FED_DEMO/run"
```

The run's configuration is frozen at `run/config.json`. Completed contributions
are identified by digest and are not trained or counted again. The final export
is relocatable: verification and standard Hugging Face loading need only the
export directory, not the private fixture or coordinator run.

The public provenance states that participant source lineage is withheld and
that the coordinator observed individual updates. Local file separation does
not provide confidentiality from a malicious same-user process, and the
prototype must not be treated as secure federated learning.
