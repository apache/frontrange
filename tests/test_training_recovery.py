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

from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from frontrange.checkpoint import restore_rng_state
from frontrange.cli import _checkpoint_model
from frontrange.config import model_recipe
from frontrange.data import SequenceReader
from frontrange.export import export_checkpoint
from frontrange.model import build_model, make_hf_config
from frontrange.tokenizer import TinyWordLevelTokenizer
from frontrange.train import train

from .helpers import make_prepared_fixture


pytestmark = pytest.mark.acceptance


def _assert_nested_equal(left, right, path="state"):
    assert type(left) is type(right), path
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right), path
    elif isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            _assert_nested_equal(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right)):
            _assert_nested_equal(a, b, f"{path}[{index}]")
    else:
        assert left == right, path


@pytest.mark.parametrize("architecture", ["llama", "gpt2", "qwen3"])
def test_split_resume_matches_uninterrupted_training(architecture: str, tmp_path: Path):
    prepared = make_prepared_fixture(tmp_path / "input")
    dataset = SequenceReader(prepared)
    config = model_recipe("tiny", architecture)
    uninterrupted = train(config, dataset, checkpoint_dir=tmp_path / "full", max_steps=6)
    split_first = train(config, dataset, checkpoint_dir=tmp_path / "split", max_steps=3)
    assert split_first.checkpoint is not None
    resumed = train(config, dataset, resume=split_first.checkpoint, checkpoint_dir=tmp_path / "split", max_steps=6)
    assert uninterrupted.state.to_dict() == resumed.state.to_dict() == {"update_step": 6, "consumed_tokens": 744, "micro_steps": 12}
    for name, value in uninterrupted.model.state_dict().items():
        assert torch.equal(value, resumed.model.state_dict()[name]), name
    _assert_nested_equal(uninterrupted.optimizer.state_dict(), resumed.optimizer.state_dict(), "optimizer")
    assert uninterrupted.sampler.state_dict() == resumed.sampler.state_dict()
    full_payload = torch.load(uninterrupted.checkpoint, map_location="cpu", weights_only=True)
    resumed_payload = torch.load(resumed.checkpoint, map_location="cpu", weights_only=True)
    assert "hf_overrides" not in resumed_payload["config"]["model"]
    _assert_nested_equal(full_payload["rng"], resumed_payload["rng"], "rng")
    restore_rng_state(full_payload["rng"])
    draws_full = (random.random(), float(np.random.random()), torch.rand(3))
    restore_rng_state(resumed_payload["rng"])
    draws_resumed = (random.random(), float(np.random.random()), torch.rand(3))
    assert draws_full[0:2] == draws_resumed[0:2]
    assert torch.equal(draws_full[2], draws_resumed[2])

    complete = train(config, dataset, resume=resumed.checkpoint, checkpoint_dir=tmp_path / "split", max_steps=6)
    assert complete.state.to_dict() == resumed.state.to_dict()


@pytest.mark.parametrize(("architecture", "setting", "value"), [
    ("llama", "hidden_act", "gelu"),
    ("gpt2", "activation_function", "relu"),
    ("qwen3", "hidden_act", "gelu"),
    ("llama", "rope_theta", 4321.0),
    ("qwen3", "rope_theta", 4321.0),
])
def test_supplied_model_survives_resume_and_export(architecture, setting, value, tmp_path):
    config = model_recipe("tiny", architecture)
    dataset = SequenceReader(make_prepared_fixture(tmp_path / "input"))
    native = make_hf_config(config.model)
    # The same weight shapes can implement different functions.
    if setting == "rope_theta" and hasattr(native, "rope_parameters"):
        native.rope_parameters[setting] = value
    else:
        setattr(native, setting, value)
    native.name_or_path = "/private/model"
    model = AutoModelForCausalLM.from_config(native)
    expected = train(config, dataset, model=deepcopy(model), checkpoint_dir=tmp_path / "full", max_steps=2)
    first = train(config, dataset, model=model, checkpoint_dir=tmp_path / "start", max_steps=1)
    with pytest.raises(ValueError, match="model configuration"):
        train(config, dataset, model=build_model(config.model), resume=first.checkpoint, checkpoint_dir=tmp_path / "bad")
    resumed = train(config, dataset, resume=first.checkpoint, checkpoint_dir=tmp_path / "resume", max_steps=2)
    _assert_nested_equal(expected.model.state_dict(), resumed.model.state_dict())

    saved, restored, tokenizer = _checkpoint_model(resumed.checkpoint)
    # The on-disk spelling must agree across Transformers 4 and 5.
    assert saved.model.hf_overrides == {setting: value}
    export = export_checkpoint(resumed.checkpoint, tmp_path / "export")
    exported = AutoModelForCausalLM.from_pretrained(export, local_files_only=True)
    exported_tokenizer = AutoTokenizer.from_pretrained(export, local_files_only=True)
    prompt = "w1 w2 w3 w4"
    ids = torch.tensor([TinyWordLevelTokenizer().encode(prompt)])
    restored_ids = torch.tensor([tokenizer.encode(prompt)])
    exported_ids = exported_tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
    assert torch.equal(ids, restored_ids)
    assert torch.equal(ids, exported_ids)
    with torch.no_grad():
        logits = expected.model.eval()(ids).logits
        torch.testing.assert_close(restored.eval()(restored_ids).logits, logits)
        torch.testing.assert_close(exported.eval()(exported_ids).logits, logits)
    assert "/private/model" not in (export / "trashpanda-provenance.json").read_text()


def test_resume_compares_effective_rope_settings(tmp_path: Path):
    config = model_recipe("tiny")
    data = SequenceReader(make_prepared_fixture(tmp_path / "input"))
    nested = {"rope_parameters": {"rope_type": "default", "rope_theta": 4321.0}}
    recorded = replace(config, model=replace(config.model, hf_overrides=nested))
    first = train(recorded, data, checkpoint_dir=tmp_path / "start", max_steps=1)
    resumed = train(config, data, model=first.model, resume=first.checkpoint,
                    checkpoint_dir=tmp_path / "resume", max_steps=2)
    assert resumed.state.update_step == 2


def test_legacy_checkpoint_can_resume_with_original_model(tmp_path: Path):
    config = model_recipe("tiny")
    data = SequenceReader(make_prepared_fixture(tmp_path / "input"))
    native = make_hf_config(config.model)
    native.hidden_act = "gelu"
    model = AutoModelForCausalLM.from_config(native)
    expected = train(config, data, model=deepcopy(model), checkpoint_dir=tmp_path / "full", max_steps=2)
    first = train(config, data, model=model, checkpoint_dir=tmp_path / "start", max_steps=1)
    payload = torch.load(first.checkpoint, map_location="cpu", weights_only=True)
    payload["config"]["model"].pop("hf_overrides")
    payload["extra"].pop("hf_overrides_recorded", None)
    legacy = tmp_path / "legacy.pt"
    torch.save(payload, legacy)

    resumed = train(config, data, model=model, resume=legacy, checkpoint_dir=tmp_path / "resume", max_steps=2)
    _assert_nested_equal(expected.model.state_dict(), resumed.model.state_dict())
    assert _checkpoint_model(resumed.checkpoint)[1].config.hidden_act == "gelu"

    default = train(config, data, checkpoint_dir=tmp_path / "default", max_steps=1)
    with pytest.raises(ValueError, match="model configuration"):
        train(config, data, model=model, resume=default.checkpoint, checkpoint_dir=tmp_path / "bad")


def test_resume_restores_rng_and_rejects_architecture_change(tmp_path: Path):
    prepared = make_prepared_fixture(tmp_path / "input")
    dataset = SequenceReader(prepared)
    checkpoint = train(model_recipe("tiny", "llama"), dataset, checkpoint_dir=tmp_path / "run", max_steps=3).checkpoint
    assert checkpoint is not None
    with pytest.raises(ValueError, match="model configuration"):
        train(model_recipe("tiny", "gpt2"), dataset, resume=checkpoint, checkpoint_dir=tmp_path / "bad", max_steps=6)
    with pytest.raises(ValueError, match="model configuration"):
        train(model_recipe("tiny", "qwen3"), dataset, resume=checkpoint, checkpoint_dir=tmp_path / "bad-qwen3", max_steps=6)


def test_deterministic_seeding_is_strict_not_warning_only():
    import torch
    from frontrange.train import seed_everything

    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    cudnn = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        seed_everything(97)
        assert torch.are_deterministic_algorithms_enabled()
        assert not torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = cudnn
