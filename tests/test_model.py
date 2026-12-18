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

import importlib.util

import pytest

from frontrange.config import ModelConfig, get_recipe, model_recipe

if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
    pytest.skip("PyTorch/transformers are not installed in this environment", allow_module_level=True)

import torch

from frontrange.model import build_model, count_parameters

pytestmark = pytest.mark.unit


def test_tiny_model_shape_count_and_seed():
    config = get_recipe("tiny")
    first = build_model(config.model, seed=11)
    second = build_model(config.model, seed=11)
    assert count_parameters(first) == config.parameter_count
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    outputs = first(input_ids=torch.zeros((2, 7), dtype=torch.long))
    assert outputs.logits.shape == (2, 7, config.model.vocab_size)
    assert first.config._attn_implementation == "sdpa"
    assert first.get_input_embeddings().weight is first.get_output_embeddings().weight


def test_tiny_gpt2_model_shape_count_and_seed():
    config = model_recipe("tiny", "gpt2")
    first = build_model(config.model, seed=11)
    second = build_model(config.model, seed=11)
    assert count_parameters(first) == config.parameter_count
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    outputs = first(input_ids=torch.zeros((2, 7), dtype=torch.long))
    assert outputs.logits.shape == (2, 7, config.model.vocab_size)
    assert first.config.model_type == "gpt2"
    assert first.get_input_embeddings().weight is first.get_output_embeddings().weight


def test_tiny_qwen3_model_shape_count_and_seed():
    config = model_recipe("tiny", "qwen3")
    first = build_model(config.model, seed=11)
    second = build_model(config.model, seed=11)
    assert count_parameters(first) == config.parameter_count
    assert all(torch.equal(a, b) for a, b in zip(first.parameters(), second.parameters()))
    outputs = first(input_ids=torch.zeros((2, 7), dtype=torch.long))
    assert outputs.logits.shape == (2, 7, config.model.vocab_size)
    assert first.config.model_type == "qwen3"
    assert first.config._attn_implementation == "sdpa"
    assert hasattr(first.model.layers[0].self_attn, "q_norm")
    assert hasattr(first.model.layers[0].self_attn, "k_norm")
    assert first.get_input_embeddings().weight is first.get_output_embeddings().weight


def test_qwen3_gqa_parameter_count_and_forward():
    gqa = ModelConfig(
        vocab_size=32,
        num_layers=4,
        hidden_size=32,
        intermediate_size=96,
        context_length=32,
        num_attention_heads=8,
        num_key_value_heads=2,
        tie_embeddings=True,
        architecture="qwen3",
    )
    model = build_model(gqa, seed=7)
    assert count_parameters(model) == gqa.parameter_count()
    outputs = model(input_ids=torch.zeros((1, 5), dtype=torch.long))
    assert outputs.logits.shape == (1, 5, gqa.vocab_size)
