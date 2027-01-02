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

"""Small, explicit Hugging Face architecture adapters used by training."""
from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from typing import Any

from .config import ModelConfig

try:  # Keep config/prepare usable in a minimal source checkout.
    import torch
    import torch.nn.functional as F
    from transformers import (
        GPT2Config,
        GPT2LMHeadModel,
        LlamaConfig,
        LlamaForCausalLM,
        Qwen3Config,
        Qwen3ForCausalLM,
    )
except ImportError:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore
    GPT2Config = None  # type: ignore
    GPT2LMHeadModel = None  # type: ignore
    LlamaConfig = None  # type: ignore
    LlamaForCausalLM = None  # type: ignore
    Qwen3Config = None  # type: ignore
    Qwen3ForCausalLM = None  # type: ignore


def _require_model_dependencies() -> None:
    if (
        torch is None
        or LlamaConfig is None
        or LlamaForCausalLM is None
        or GPT2Config is None
        or GPT2LMHeadModel is None
        or Qwen3Config is None
        or Qwen3ForCausalLM is None
    ):
        raise RuntimeError("model construction requires torch and transformers>=4.51.3")


def _make_llama_config(config: ModelConfig) -> Any:
    kwargs = dict(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.kv_heads,
        max_position_embeddings=config.context_length,
        rms_norm_eps=config.rms_norm_eps,
        tie_word_embeddings=config.tie_embeddings,
        attention_bias=False,
        mlp_bias=False,
        rope_theta=10_000.0,
        rope_scaling=None,
        hidden_act="silu",
        attention_dropout=0.0,
        initializer_range=0.02,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=None,
    )
    try:
        hf_config = LlamaConfig(attn_implementation="sdpa", **kwargs)
    except TypeError:  # transformers releases before the public constructor kwarg
        hf_config = LlamaConfig(**kwargs)
    hf_config._attn_implementation = "sdpa"
    hf_config.attn_implementation = "sdpa"
    hf_config.use_cache = False
    hf_config.context_length = config.context_length
    return hf_config


def _make_gpt2_config(config: ModelConfig) -> Any:
    hf_config = GPT2Config(
        vocab_size=config.vocab_size,
        n_positions=config.context_length,
        n_ctx=config.context_length,
        n_embd=config.hidden_size,
        n_layer=config.num_layers,
        n_head=config.num_attention_heads,
        n_inner=config.intermediate_size,
        activation_function="gelu_new",
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        layer_norm_epsilon=config.rms_norm_eps,
        initializer_range=0.02,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=None,
        tie_word_embeddings=config.tie_embeddings,
        use_cache=False,
    )
    hf_config.context_length = config.context_length
    return hf_config


def _make_qwen3_config(config: ModelConfig) -> Any:
    kwargs = dict(
        vocab_size=config.vocab_size,
        hidden_size=config.hidden_size,
        intermediate_size=config.intermediate_size,
        num_hidden_layers=config.num_layers,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.kv_heads,
        head_dim=config.hidden_size // config.num_attention_heads,
        max_position_embeddings=config.context_length,
        rms_norm_eps=config.rms_norm_eps,
        tie_word_embeddings=config.tie_embeddings,
        attention_bias=False,
        attention_dropout=0.0,
        rope_theta=1_000_000.0,
        hidden_act="silu",
        initializer_range=0.02,
        use_sliding_window=False,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=None,
    )
    try:
        hf_config = Qwen3Config(attn_implementation="sdpa", **kwargs)
    except TypeError:  # transformers releases before the public constructor kwarg
        hf_config = Qwen3Config(**kwargs)
    hf_config._attn_implementation = "sdpa"
    hf_config.attn_implementation = "sdpa"
    hf_config.use_cache = False
    hf_config.context_length = config.context_length
    return hf_config


def _recipe_hf_config(config: ModelConfig) -> Any:
    _require_model_dependencies()
    if config.architecture == "llama":
        return _make_llama_config(config)
    if config.architecture == "gpt2":
        return _make_gpt2_config(config)
    if config.architecture == "qwen3":
        return _make_qwen3_config(config)
    raise ValueError(f"unsupported model architecture {config.architecture!r}")


def _constructor_kwargs(values: dict[str, Any]) -> dict[str, Any]:
    # Transformers 5 groups RoPE settings, but both versions accept the 4.x
    # constructor arguments. Let the native constructor validate and expand them.
    rope = values.pop("rope_parameters", None)
    if rope is None:
        return values
    if "rope_theta" in rope:
        values["rope_theta"] = rope.pop("rope_theta")
    values["rope_scaling"] = None if rope == {"rope_type": "default"} else rope
    return values


def _adapter_defaults(recipe: Any) -> dict[str, Any]:
    # Only capture fields of our adapter. Exclude paths and auto_map from the source.
    defaults = recipe.to_diff_dict()
    defaults.pop("transformers_version", None)
    defaults.pop("model_type", None)
    defaults["pad_token_id"] = recipe.pad_token_id
    return _constructor_kwargs(defaults)


def supplied_model_config(config: ModelConfig, model: Any) -> ModelConfig:
    """Keep native settings that cannot be recovered from the weight shapes."""
    recipe = _recipe_hf_config(config)
    if not isinstance(model, _model_class(config.architecture)):
        raise ValueError(f"supplied model does not match the {config.architecture} architecture")
    if count_parameters(model) != config.parameter_count():
        raise ValueError("supplied model parameter count does not match the recipe")
    defaults = _adapter_defaults(recipe)
    actual = _constructor_kwargs(model.config.to_dict())
    overrides = {k: v for k, v in actual.items() if k in defaults and v != defaults[k]}
    return replace(config, hf_overrides=overrides)


def make_hf_config(config: ModelConfig) -> Any:
    """Build the native Transformers config for training and checkpoint readers."""
    recipe = _recipe_hf_config(config)
    if not config.hf_overrides:
        return recipe
    defaults = _adapter_defaults(recipe)
    overrides = _constructor_kwargs(deepcopy(config.hf_overrides))
    unknown = overrides.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unsupported {config.architecture} model settings: {sorted(unknown)}")
    return type(recipe)(**(defaults | overrides))


def _model_class(architecture: str) -> Any:
    if architecture == "llama":
        return LlamaForCausalLM
    if architecture == "gpt2":
        return GPT2LMHeadModel
    if architecture == "qwen3":
        return Qwen3ForCausalLM
    raise ValueError(f"unsupported model architecture {architecture!r}")


def build_model(config: ModelConfig, *, seed: int | None = None, device: str | None = None) -> Any:
    """Construct an actual upstream Transformers causal-LM instance."""
    _require_model_dependencies()
    if seed is not None:
        torch.manual_seed(seed)
    construction = torch.device(device) if device else None
    model_class = _model_class(config.architecture)
    with torch.device(construction) if construction is not None else nullcontext():
        model = model_class(make_hf_config(config))
    if config.tie_embeddings:
        model.tie_weights()

    def _check_context(_module: Any, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        input_ids = kwargs.get("input_ids")
        if input_ids is None and inputs:
            input_ids = inputs[0]
        if input_ids is not None and getattr(input_ids, "ndim", 0) >= 2:
            length = int(input_ids.shape[-1])
            if length > config.context_length:
                raise ValueError(
                    f"input length {length} exceeds configured context length {config.context_length}"
                )

    model.register_forward_pre_hook(_check_context, with_kwargs=True)
    actual = count_parameters(model)
    expected = config.parameter_count()
    if actual != expected:
        raise AssertionError(
            f"{config.architecture} parameter count mismatch: expected {expected}, got {actual}"
        )
    return model


def count_parameters(model: Any) -> int:
    _require_model_dependencies()
    return sum(parameter.numel() for _, parameter in model.named_parameters())


def causal_loss(model: Any, input_ids: Any, labels: Any) -> Any:
    """Compute loss for already-shifted sequence-reader targets."""
    outputs = model(input_ids=input_ids)
    logits = outputs.logits
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1))


# Compatibility aliases for callers that used the old public names.
TransformerLM = LlamaForCausalLM
TinyLanguageModel = LlamaForCausalLM

__all__ = [
    "GPT2Config", "GPT2LMHeadModel", "LlamaConfig", "LlamaForCausalLM",
    "Qwen3Config", "Qwen3ForCausalLM",
    "TinyLanguageModel", "TransformerLM", "build_model", "causal_loss",
    "count_parameters", "make_hf_config",
]
