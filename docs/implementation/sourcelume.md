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

Reviewed 2026-11-02 against the Apache Sourcelume specification repository and
its versioned 0.0.1 record documentation:

- [specification repository](https://apache.googlesource.com/sourcelume-spec/)
- [0.0.1 record fields](https://apache.googlesource.com/sourcelume-spec/+/refs/heads/common-spec-to-main/spec/0.0.1/index.md)
- [sample end-to-end project](https://apache.googlesource.com/sourcelume-sample/)

The published shape is a graph-oriented JSON-LD dataset `ProvenanceRecord` with
creator/origin/addition/distribution and licensing-oriented fields. It is not a
complete model-run, authorization, or signature-trust contract for Front Range.
The exact upstream version is therefore pinned to `0.0.1` in
`frontrange.provenance.exchange`; moving to another upstream version requires a
new mapping decision.

`to_sourcelume(records, metadata)` builds one dataset `ProvenanceRecord` from
exactly one input dataset record. Input records of imported models are not
datasets and are ignored.

| Sourcelume field | Source |
| --- | --- |
| `identifier` | `input.source_id`, unless it is a `local:` placeholder |
| `origin` | `input.source`, unless it is the `local-file` placeholder |
| `added` | `input.acquired_at` |
| `created` | time of the export |
| `distribution` | `contentUrl` from the metadata with `input.content_sha256` |
| `name`, `license`, `creator`, `contentCreated`, `custodyChain`, and optional fields | metadata only |

Metadata uses the Sourcelume field names and overrides the values taken from the
record. Unknown keys are rejected. Required fields without a value are omitted
and listed in `missing_fields`; such a draft does not validate, so do not
publish it. Values are not checked for format.

Local records are not embedded. `source_revision`, `selection` and `terms` are
reported as lossy, as is `content_sha256` when no `contentUrl` is given.
Preparation, run, policy and signature evidence has no place in a dataset
record. A record for a trained model is not implemented yet.

The Sourcelume record IRI is `urn:frontrange:<sha256>` over the record content
without `id` and `created`, so corrected claims get a new IRI.

The exchange adapter creates a versioned local exchange file and reports
`lossy_fields` and `unsupported_fields`. Publication needs an adopter endpoint,
credentials, and an explicit command; no core workflow makes network requests.
