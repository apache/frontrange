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

from frontrange.config import RECIPE_NAMES, _recipes, config_from_dict, get_recipe, load_config, model_recipe, resolve_training_config

pytestmark = pytest.mark.unit


def test_fixed_recipes():
    tiny = get_recipe("tiny")
    assert (tiny.model.vocab_size, tiny.model.num_layers, tiny.model.hidden_size) == (32, 2, 32)
    assert tiny.model.context_length == 32
    assert (tiny.training.batch_size, tiny.training.microbatch_size) == (4, 2)
    assert tiny.training.token_budget == 744
    assert tiny.training.checkpoint_interval == 3
    assert tiny.training.precision == "fp32"
    production = get_recipe("300m-a100")
    assert production.parameter_count == 298_103_808
    assert production.training.token_budget == 6_000_000_000


def test_small_single_gpu_recipe():
    assert tuple(_recipes()) == RECIPE_NAMES
    small = get_recipe("40m-titanx")
    assert small.parameter_count == 40_509_952
    assert small.model.context_length == 512
    assert (small.training.batch_size, small.training.microbatch_size) == (32, 8)
    assert (small.training.precision, small.training.device) == ("fp32", "cuda")
    assert load_config("40m-titanx", overrides={"microbatch_size": 16}).training.microbatch_size == 16
    with pytest.raises(ValueError, match="only supports"):
        model_recipe("40m-titanx", "gpt2")
    medium = get_recipe("110m-titanx")
    assert medium.parameter_count == 109_529_856
    assert (medium.model.context_length, medium.model.vocab_size) == (small.model.context_length, small.model.vocab_size)
    assert (medium.training.batch_size, medium.training.learning_rate, medium.training.warmup_steps) == (small.training.batch_size, small.training.learning_rate, small.training.warmup_steps)
    assert (medium.training.precision, medium.training.device) == ("fp32", "cuda")
    laptop = get_recipe("22m-gtx1060")
    assert laptop.parameter_count == 22_467_456
    assert laptop.model.context_length == small.model.context_length
    assert (laptop.training.precision, laptop.training.device) == ("fp32", "cuda")
    assert laptop.training.checkpoint_interval == 1000


def test_cognitive_core_recipe():
    core = get_recipe("cognitive-core")
    assert core.model.architecture == "qwen3"
    assert (core.model.num_layers, core.model.hidden_size, core.model.intermediate_size) == (24, 512, 1536)
    assert (core.model.num_attention_heads, core.model.kv_heads) == (8, 2)
    assert core.model.context_length == 2048
    assert core.model.tie_embeddings is True
    assert core.parameter_count == 88_763_904
    assert (core.training.precision, core.training.device) == ("bf16", "cuda")
    assert model_recipe("cognitive-core").model.architecture == "qwen3"
    assert model_recipe("tiny").model.architecture == "llama"
    assert model_recipe("cognitive-core", "llama").parameter_count == 88_760_832
    assert config_from_dict(core.to_dict()).model.architecture == "qwen3"
    with pytest.raises(ValueError, match="only supports"):
        model_recipe("cognitive-core", "gpt2")


def test_cognitive_core_titanx_is_the_same_model_in_fp32():
    core, titan = get_recipe("cognitive-core"), get_recipe("cognitive-core-titanx")
    assert titan.model == core.model  # same architecture, so results compare with cognitive-core
    assert titan.parameter_count == core.parameter_count == 88_763_904
    assert (titan.training.precision, titan.training.device) == ("fp32", "cuda")  # Pascal has no bf16
    assert titan.training.token_budget == get_recipe("110m-titanx").training.token_budget == 800_000_000
    assert titan.training.microbatch_size == 2 and titan.training.batch_size == core.training.batch_size
    assert model_recipe("cognitive-core-titanx").model.architecture == "qwen3"


def test_strict_flat_overrides_and_precedence():
    config = load_config("tiny", overrides={"token_budget": 248, "repeat_data": False})
    assert config.training.token_budget == 248
    assert config.training.repeat_data is False
    config = resolve_training_config(config, microbatch_size=1, learning_rate=1e-4)
    assert config.training.microbatch_size == 1
    assert config.training.learning_rate == 1e-4
    try:
        load_config("tiny", overrides={"training": {"token_budget": 1}})
    except ValueError as exc:
        assert "only allow" in str(exc)
    else:
        raise AssertionError("nested or unknown config keys must be rejected")


def test_model_selection_is_explicit_and_round_trips():
    gpt2 = model_recipe("tiny", "gpt2")
    assert gpt2.model.architecture == "gpt2"
    assert gpt2.model.parameter_count() == 19_200
    assert config_from_dict(gpt2.to_dict()).model.architecture == "gpt2"
    legacy = {
        **gpt2.to_dict(),
        "model": {key: value for key, value in gpt2.to_dict()["model"].items() if key != "architecture"},
    }
    assert config_from_dict(legacy).model.architecture == "llama"
    qwen3 = model_recipe("tiny", "qwen3")
    assert qwen3.model.architecture == "qwen3"
    assert qwen3.model.parameter_count() == get_recipe("tiny").parameter_count + 2 * 2 * (32 // 4)
    assert config_from_dict(qwen3.to_dict()).model.architecture == "qwen3"
    try:
        model_recipe("300m-a100", "gpt2")
    except ValueError as exc:
        assert "only supports" in str(exc)
    else:
        raise AssertionError("GPT-2 must reject the production Llama recipe")


def test_seed_override_for_noise_floor_runs():
    import pytest as _pytest
    from frontrange.config import resolve_training_config

    config = resolve_training_config("40m-titanx", {"seed": 7})
    assert config.training.seed == 7
    assert resolve_training_config("40m-titanx").training.seed == 42
    for bad in (-1, 1.5, "3"):
        with _pytest.raises(ValueError):
            resolve_training_config("40m-titanx", {"seed": bad})
