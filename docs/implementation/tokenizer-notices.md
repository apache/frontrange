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

# Tokenizer provenance and notices

The production recipe uses the fast tokenizer assets from
`mistralai/Mistral-7B-v0.1` at revision
`27d67f1b5f57dc0953326b2601d68371d40ea8da`. Acquisition is intentionally
restricted to `tokenizer.json`, `tokenizer_config.json`, and
`special_tokens_map.json`; each raw download is checked against the SHA-256
constants shipped in `src/frontrange/config.py` before it is loaded.

This is an artifact-specific integrity record, not a license grant. The
Mistral repository/model-card license and any applicable attribution or
redistribution terms must be reviewed for the exact files and intended
artifact before publishing a prepared dataset, checkpoint, or export. If that
review is unavailable or uncertain, publication is blocked rather than silently
substituting another tokenizer or treating the model-card label as sufficient.

The `tiny` tokenizer is project-owned and generated at runtime. It has no
external download and is covered by the project Apache-2.0 policy. Its marker
strings (`<unk>`, `<s>`, `</s>`) are ordinary source text and are not implicitly
recognized as special tokens; preparation appends exactly one EOS ID per
record.
