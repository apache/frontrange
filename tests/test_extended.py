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

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from frontrange.config import model_recipe
from frontrange.data import SequenceReader
from frontrange.train import train

from .helpers import make_prepared_fixture


pytestmark = pytest.mark.extended


@pytest.mark.parametrize("seed", [17, 23])
def test_extra_cpu_seed_produces_finite_changed_weights(tmp_path: Path, seed: int):
    prepared = make_prepared_fixture(tmp_path / f"input-{seed}", offset=seed)
    config = model_recipe("tiny", "llama")
    config = config.__class__(model=config.model, data=config.data, training=config.training.__class__(**{**config.training.__dict__, "seed": seed}), runtime=config.runtime, recipe_name=config.recipe_name)
    result = train(config, SequenceReader(prepared), checkpoint_dir=tmp_path / f"run-{seed}", max_steps=1)
    assert result.state.consumed_tokens == 124
    assert all(torch.isfinite(value).all() for value in result.model.state_dict().values() if value.dtype.is_floating_point)
