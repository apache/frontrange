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

import pytest

from frontrange.cli import MEMORY_FRACTION_ENV, apply_memory_fraction, main, parse_memory_fraction

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("value, expected", [(None, None), ("", None), ("  ", None), ("0.25", 0.25), ("1", 1.0)])
def test_parse_memory_fraction_accepts(value, expected):
    assert parse_memory_fraction(value) == expected


@pytest.mark.parametrize("value", ["0", "-0.1", "1.5", "quarter"])
def test_parse_memory_fraction_rejects(value):
    with pytest.raises(ValueError, match=MEMORY_FRACTION_ENV):
        parse_memory_fraction(value)


def test_apply_memory_fraction_unset_is_a_no_op():
    assert apply_memory_fraction({}) is None


def test_bad_fraction_is_a_clean_cli_error(monkeypatch, capsys):
    monkeypatch.setenv(MEMORY_FRACTION_ENV, "2")
    assert main(["evaluate", "--checkpoint", "missing.pt", "--data", "missing"]) == 2
    assert MEMORY_FRACTION_ENV in capsys.readouterr().err
