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

import json

import pytest

from frontrange.cli import _main, build_parser

pytestmark = pytest.mark.unit


def test_cli_exposes_model_selector():
    args = build_parser().parse_args(["show-config", "--model", "gpt2"])
    assert args.model == "gpt2"


def test_show_config_reports_gpt2(capsys):
    assert _main(["show-config", "--model", "gpt2"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["model"]["architecture"] == "gpt2"
    assert output["model"]["vocab_size"] == 32


def test_cli_rejects_gpt2_production_pair(capsys):
    with pytest.raises(ValueError, match="only supports"):
        _main(["show-config", "--model", "gpt2", "--recipe", "300m-a100"])


def test_show_config_reports_qwen3_and_cognitive_core(capsys):
    assert _main(["show-config", "--model", "qwen3"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["model"]["architecture"] == "qwen3"
    assert output["model"]["vocab_size"] == 32

    assert _main(["show-config", "--recipe", "cognitive-core"]) == 0
    core = json.loads(capsys.readouterr().out)
    assert core["model"]["architecture"] == "qwen3"
    assert core["model"]["num_layers"] == 24
    assert core["model"]["hidden_size"] == 512
    assert core["model"]["num_key_value_heads"] == 2

    assert _main(["show-config", "--model", "llama", "--recipe", "cognitive-core"]) == 0
    core_llama = json.loads(capsys.readouterr().out)
    assert core_llama["model"]["architecture"] == "llama"
