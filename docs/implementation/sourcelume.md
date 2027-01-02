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

# Sourcelume interoperability decision

Reviewed 2026-12-30 against the Apache Sourcelume specification repository at
`origin/main` 81d30e8 and its versioned 0.0.1 record documentation:

- [specification repository](https://apache.googlesource.com/sourcelume-spec/)
- [0.0.1 record fields](https://apache.googlesource.com/sourcelume-spec/+/refs/heads/main/spec/0.0.1/index.md)
- [sample end-to-end project](https://apache.googlesource.com/sourcelume-sample/)

The published shapes are a graph-oriented JSON-LD dataset `ProvenanceRecord`
and a model `TrainingProvenanceRecord`. They are not a complete model-run,
authorization, or signature-trust contract for Front Range.
The exact upstream version is therefore pinned to `0.0.1` in
`frontrange.provenance.exchange`; moving to another upstream version requires a
new mapping decision.

`to_sourcelume(records, metadata)` builds one dataset `ProvenanceRecord` from
one or more inputs with the same `source_id`. Imported models are ignored.
For multiple inputs, `origin` and `added` default to the recorded values only
when all inputs agree. Supply any missing values in the dataset metadata.

| Sourcelume field | Source |
| --- | --- |
| `identifier` | `input.source_id`, unless it is a `local:` placeholder |
| `origin` | `input.source`, unless it is the `local-file` placeholder |
| `added` | `input.acquired_at` |
| `created` | metadata, defaulting to the time of the export |
| `distribution` | `contentUrl` for a single file or `contentUrls` keyed by recorded `input.content_sha256` |
| `name`, `license`, `creator`, `contentCreated`, `custodyChain`, and optional fields | metadata only |
| `inLanguage`, `wasDerivedFrom` (optional lists) | metadata only; language tags and dataset IRIs are never inferred |

Metadata uses the Sourcelume field names and overrides the values taken from the
record. Unknown keys are rejected. Required fields without a value are omitted
and listed in `missing_fields`; such a draft does not validate, so do not
publish it. Values are not checked for format. An optional field left empty
(`null`, `""`, `[]` or `{}`) is omitted from the record, in both mappings and in
`trainingData` entries.

Local records are not embedded. `source_revision`, `selection` and `terms` are
reported as lossy, as is `content_sha256` when no file URLs are given.
Preparation, run, policy and signature evidence has no place in a dataset
record.

## Training record

`to_sourcelume_training(records, metadata, *, manifest)` builds one
`TrainingProvenanceRecord` from exactly one local run record and the verified
manifest of the exported model bundle.

| Sourcelume field | Source |
| --- | --- |
| `identifier`, `name`, `version`, `creator`, `disclosure`, `note` | metadata only |
| `created` | metadata, defaulting to the time of the export |
| `trainingData[].dataset`, `phase`, `share`, `inLanguage` | metadata only |
| `trainingData[].tokens` | `run.actual_target_accounting.source_target_counts` |
| `distribution` | `contentUrls` metadata with SHA-256 from `manifest.files` |

Each metadata `trainingData` entry correlates a local `source_id` with a
non-empty public `dataset` IRI. The local key is never emitted, and
caller-supplied `tokens` are rejected. The source must have a dataset input
record referenced by the run; imported pretrained models are not datasets. If
several local inputs share a `source_id`, record order does not matter. Every
listed source needs an explicit run count; a missing count is rejected rather
than emitted as zero. Entries are sorted canonically because Sourcelume treats
them as unordered. Token counts are consumed prediction targets, not
necessarily unique tokens.

The caller supplies `disclosure` as a claim, not an independently verified fact.
The `complete` consistency check requires every counted source and rejects a
mismatch with `committed_targets`. It does not prove that every run input was a
training dataset: run inputs can include validation data, and an uncounted input
is not automatically a training dataset. `partial` may omit sources and reports
them as lossy. `undisclosed` omits `trainingData` and reports the withheld
counts. Missing required values are listed in `missing_fields`; no identity,
disclosure, URL, or hash is guessed. Policy, preparation, execution-segment, and signature-trust
evidence is reported as unsupported rather than silently discarded.

## Command

After training and export, this writes one record per metadata file. It works
offline and publishes nothing.

```bash
frontrange provenance sourcelume ./export \
    --model model.json --dataset corpus-a.json --dataset corpus-b.json \
    --output ./sourcelume-records
```

`model.json` holds the claims about the model:

```json
{
  "identifier": "https://example.org/models/tiny",
  "name": "Tiny model",
  "creator": [{"type": "schema:Organization", "name": "Example Org"}],
  "disclosure": "complete"
}
```

Each dataset file names one logical dataset by `source_id` and holds the
claims about it. `phase` goes into the model's `trainingData` entry; all other
keys are the dataset metadata described above.

```json
{
  "source_id": "hf:org/corpus@rev:train",
  "phase": "pretraining",
  "name": "Corpus A",
  "license": "https://spdx.org/licenses/CC-BY-4.0.html",
  "creator": [{"type": "schema:Organization", "name": "Example Org"}],
  "contentCreated": "2020-01-01T00:00:00Z",
  "added": "2026-01-02T00:00:00Z",
  "origin": "https://example.org/corpus",
  "custodyChain": [{"agent": "https://example.org/", "action": "collected", "startTime": "2026-01-02T00:00:00Z"}]
}
```

The `source_id` is the one given to `frontrange prepare --source-descriptor`.
Without a descriptor it is `local:<sha256 of the file>`, and the dataset file also
has to supply `identifier`, `origin` and `added`. With `disclosure` set to
`complete` and no dataset files, the command lists the IDs that need one.

- The bundle has to come from a training run and verify with complete evidence.
- `trainingData` is built from the dataset files. Sources without consumed
  targets, such as validation data, get a dataset record but no entry.
- `complete` needs a dataset file for every counted source, `partial` accepts a
  subset, `undisclosed` writes no `trainingData`.
- A `phase` for a source that the model record does not list is rejected, not
  dropped.
- Missing required fields are listed for all files at once. Other problems, such
  as an unknown key, are reported one at a time. Either way the exit code is 2 and
  no records are written.
- Records are named after their input files. The output directory must not exist
  yet and must lie outside the bundle.
- The command prints each written file with its `lossy_fields` and
  `unsupported_fields`.
- Value types are not checked here. Validate the records against the
  specification before publishing.

## Publishing

`provenance publish` sends the records of that directory to a registry. It only
previews them unless `--send` is given.

```bash
frontrange provenance publish ./sourcelume-records \
    --endpoint https://registry.example.org/records
frontrange provenance publish ./sourcelume-records \
    --endpoint https://registry.example.org/records --send
```

- The files are sent byte for byte. Read them before using `--send`; a
  VALIDATED record never changes in the registry.
- A token is read from `FRONTRANGE_REGISTRY_TOKEN` and sent as a bearer token.
  With `--send` it goes only to an `https` endpoint or a loopback address
  (`localhost`, `127.0.0.1`, `::1`); plain `http` to another host is refused.
- Datasets go first. The model is `not sent` unless every dataset was accepted,
  and the registry does not check this itself. If the registry cannot be
  reached, nothing further is tried.
- The command prints one status per record: `preview`, `published`,
  `registered`, `failed` or `not sent`. A failed record carries the `reason` and,
  for an `INCOMPLETE` record, the registry's validation `issues`.
- `registered` means the registry already holds a VALIDATED record under this id
  and did not change it. This makes it safe to repeat the command after a
  partial failure.
- The exit code is 2 if any record failed or was not sent.
- Redirects are not followed. Give the final URL of the records resource.

### Example

The command prints one JSON report per run. The default is a preview that sends
nothing and exits 0 (record ids and endpoint abbreviated):

```console
$ frontrange provenance publish ./sourcelume-records --endpoint https://registry.example.org/records
{
  "endpoint": "https://registry.example.org/records",
  "records": [
    {
      "file": "corpus.jsonld",
      "id": "urn:frontrange:af8b…",
      "status": "preview"
    },
    {
      "file": "model.jsonld",
      "id": "urn:frontrange:11bd…",
      "status": "preview"
    }
  ],
  "sent": false
}
```

With `--send` every record gets its verdict. Repeating the command reports
`registered` and still exits 0. When a dataset is rejected, the report names the
validation issues, the model stays `not sent`, and the exit code is 2:

```console
$ frontrange provenance publish ./sourcelume-records --endpoint https://registry.example.org/records --send
{
  "endpoint": "https://registry.example.org/records",
  "records": [
    {
      "file": "corpus.jsonld",
      "id": "urn:frontrange:af8b…",
      "issues": [
        "/: required property 'license' not found"
      ],
      "reason": "the registry did not confirm VALIDATED",
      "record_status": "INCOMPLETE",
      "status": "failed"
    },
    {
      "file": "model.jsonld",
      "id": "urn:frontrange:11bd…",
      "status": "not sent"
    }
  ],
  "sent": true
}
$ echo $?
2
```

### A dataset split across training files

Give the training files the same `source_id` at preparation time and pass one
`--dataset` metadata file for that ID. The command checks that the run and its
preparation reference the files and that the ID occurs only in the training
split. Use a separate ID for validation. The model references the dataset once
with the run's total consumed targets for that ID. `share` is not supported.

To include file checksums, add a `contentUrls` object to the dataset metadata.
Map each distinct recorded `content_sha256` to its own download URL. For example,
two files would use this field in place of `contentUrl`.

```json
{
  "contentUrls": {
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa": "https://example.org/part-1.jsonl",
    "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb": "https://example.org/part-2.jsonl"
  }
}
```

Use the digests from the bundle's input records. The export rejects missing or
unknown digests and duplicate URLs. Omit both URL fields to keep file details
local. The dataset record then omits `distribution`.

For offline verification with `sourcelume verify`, give each file a distinct
decoded URL path. The verifier ignores the host and query string when matching
local files, so `/download?file=a` and `/download?file=b` both map to `download`.
Use paths such as `/files/a.jsonl` and `/files/b.jsonl` instead.

Sourcelume record IRIs use `urn:frontrange:<sha256>` over the record content
without `id` and `created`, so corrected claims get a new IRI.

Both mappings report `lossy_fields`, `unsupported_fields`, and
`missing_fields`; `write_exchange` writes the dataset payload. Schema and SHACL
validation remain the publication gate. Publication needs an adopter endpoint,
credentials, and an explicit command; no core workflow makes network requests.

The Python helper `exchange.publish()` defaults to a local preview. With
`dry_run=False`, it reports `published` only for HTTP 200 or 201 with
`recordStatus` set to `VALIDATED`. An `INCOMPLETE` record or a missing
status yields `failed` even on HTTP 201. Check `response` for validation
details. Malformed JSON and duplicate keys raise a `ProvenanceError`.
An HTTP error does not raise: the result adds `http_status` and is `failed`, or
`registered` for a 409 that names a VALIDATED record. A failed connection
raises `OSError` or `http.client.HTTPException`. A custom `transport` handles HTTP errors and returns the
decoded registry response for the same `recordStatus` check.
