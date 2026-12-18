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

# Running on a GPU workstation: training, benchmarking and fans

[Small GPU guide](small-gpu.md) · [Benchmarks](bench.md)

Three scripts in `scripts/` wrap the `frontrange` commands for a machine you
run long jobs on (ours is "Bob": a Xeon E5-2697A v4 with two blower-cooled
Titan X cards). Run them from the checkout; results go to `/data/runs` and
`/data/bench`, outside the repo.

| Script | What it does | You start it? |
| --- | --- | --- |
| `tp-run.sh` | one training run end to end: data, prepare, train, evaluate, sample, export, verify, then `frontrange bench` | yes, in `screen` |
| `tp-bench.sh` | scores every run under `/data/runs` and public baselines the same way, then prints a table and comparisons | yes, in `screen` |
| `tp-fans.py` | controls the GPU blowers and case fans from temperatures | no: the two scripts above start and stop it |

```
tp-run.sh ─┬─ starts tp-fans.py (sudo, once) ─────────────────────────────┐
           ├─ data → prepare → train → evaluate → sample → export → verify │ fans on curves
           ├─ frontrange bench on the final checkpoint                     │
           └─ exits ─────────────────────── tp-fans.py hands fans back ────┘

tp-bench.sh ─┬─ refuses to start if anything is using the GPUs
             ├─ starts tp-fans.py (sudo, once) ──────────────────────────────┐
             ├─ frontrange bench run, one model per GPU at a time           │ fans on curves
             ├─ table.md, compare-*.md                                       │
             └─ exits ──────────────────────── tp-fans.py hands fans back ───┘
```

## Fans

`tp-fans.py` runs as root because both of its controls need it:

- **GPU blowers** through NVML (`nvmlDeviceSetFanSpeed_v2`), the NVIDIA
  driver's own API. It works with no display or X server attached. Each card
  follows its own temperature: 35% at 40°C, up to 100% at 83°C.
- **Case fans** through the board's fan chip (nct6791, `/sys/class/hwmon`),
  following the hottest GPU or the CPU, whichever asks for more. It drives
  channels `--case-pwm` (default `1,3,4,5`) and never touches the CPU cooler's
  channel (pwm2 on Bob). It never goes below the speed where the case fans
  stall.

It hands every fan back to automatic (each card's own curve, the BIOS curve
for the case) when it stops: on Ctrl-C, on kill, after `--duration`, or as soon
as the process given in `--watch-pid` exits. That is how the two scripts use
it, so a crashed run never leaves the fans pinned.

| Option on `tp-run.sh` / `tp-bench.sh` | Effect |
| --- | --- |
| `--fans on` (default) | temperature curves as above |
| `--fans max` | blowers at least 90%, case fans flat out |
| `--fans off` | leave everything on automatic |

Samples go to `fans.csv` beside the run (or in `/data/bench`), status lines to
`fans.log`. To run it by itself, for example during a stress test (from the
checkout):

```bash
sudo /data/src/frontrange/.venv/bin/python scripts/tp-fans.py --duration 660 --log ~/burn-fans.csv
sudo /data/src/frontrange/.venv/bin/python scripts/tp-fans.py --restore     # hand everything back now
/data/src/frontrange/.venv/bin/python scripts/tp-fans.py --dry-run          # print decisions, change nothing
```

It needs `nvidia-ml-py` in that Python (`uv pip install nvidia-ml-py`).

## Training

```bash
cd /data/src/frontrange && screen -S train
scripts/tp-run.sh --size 40m --tokens 100M --data mix --runner venv --name trial-40m
scripts/tp-run.sh --name trial-40m          # resume after a stop
scripts/tp-run.sh --size 40m ... --train-seed 2 --name trial-40m-seed2   # same recipe, another seed
```

Every stage leaves a marker, so rerunning with the same `--name` picks up where
it stopped. It keeps the newest five checkpoints plus every 10,000th step
(`TP_KEEP_LAST`). `--bench off` skips the benchmark at the end.

### Training on the same Apache repositories

The Apache repositories are collected once per `--apache-repos`/`--seed` pair
into `/data/datasets/raw/apache-N-sS` and reused by every later run with the
same pair: the same repositories, commits and held-out split, whatever the
model. Only tokenization is per recipe, and recipes with longer rows (`cogcore`,
2048 tokens) get their own prepared folder, `...-c2048`, beside the 512 one.

Each run also keeps its selection in `RUN/apache-source` (the collection's
`manifest.json` and source descriptors). To make a run use exactly the
repositories of an earlier one, point `--apache-from` at that folder, or at the
raw collection itself for runs made before runs kept a copy:

```bash
scripts/tp-run.sh --size cogcore --data apache --apache-from /data/datasets/raw/apache-300-s1 --name cogcore-apache
scripts/tp-run.sh --size 110m --data apache --apache-from /data/runs/cogcore-apache/apache-source --name apache-110m-again
```

`--apache-from` sets `--apache-repos` and `--seed` from it, stops if the raw
folder holds different repositories or commits, and if the raw folder is gone,
rebuilds it by fetching each repository at its recorded commit
(`collect_apache_repos.py --from-manifest`). The rebuild reports any repository
whose kept files differ from the original.

### cognitive-core on Bob

`--size cogcore` trains `cognitive-core-titanx`: the `cognitive-core` model
(qwen3, 24 layers of 512, 2048-token rows) in fp32, since Pascal has no bf16,
with 800M tokens, two rows per card at a time (at four, the fp32 logits alone
are 1 GB and a 12 GB card runs out). Try 50 steps first and watch memory in
`nvidia-smi`:

```bash
scripts/tp-run.sh --size cogcore --data apache --apache-from /data/datasets/raw/apache-300-s1 \
  --max-steps 50 --bench off --name cogcore-probe
```

## Benchmarking

```bash
cd /data/src/frontrange && screen -S bench
scripts/tp-bench.sh                                   # all runs + baselines, about 45 min on Bob
scripts/tp-bench.sh --no-baselines --tasks quick,heldout-bpb   # a five-minute look
scripts/tp-bench.sh --runs "trial-40m" --redo         # score one run again
```

Results go to `/data/bench`: one folder per model, `table.md` side by side,
and `compare-*.md` paired differences. Retrain one recipe with two more seeds,
then `frontrange bench noise` gives the noise floor for `bench compare --noise`
([bench.md](bench.md)).

## Checking the hardware

After cleaning, repasting or moving cards, before long runs:

```bash
nvidia-smi --query-gpu=index,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
stress-ng --cpu 0 --cpu-method matrixprod --verify --timeout 10m --metrics-brief    # CPU, watch `sensors`
```

Under load the GPUs should level off at about 84°C or below with steady clocks
(`nvidia-smi --query-gpu=temperature.gpu,fan.speed,clocks.sm,clocks_throttle_reasons.active --format=csv -l 5`),
and `sudo dmesg | grep -i xid` should print nothing.

## Paths

Defaults are for one workstation: the repo at `/data/src/frontrange`, runs in
`/data/runs`, datasets in `/data/datasets`, models in `/data/models`. Move them
with `TP_REPO`, `TP_PY`, `TP_RUNS`, `TP_DATASETS`, `HF_HOME`.
