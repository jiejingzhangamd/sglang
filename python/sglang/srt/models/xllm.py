# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# Adapted from
# https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen2_moe.py
# for the xLLM K2MoE architecture.
# Key differences from Qwen2Moe:
#   - Sigmoid routing (not softmax)
#   - Gate bias used for expert selection only (correction_bias pattern)
#   - Router scaling factor applied after renormalization
#   - No shared_expert_gate (shared expert output added directly)
#   - Dense layers specified via mlp_only_layers config
#   - Partial RoPE (rope_head_dim < head_dim)
"""Inference-only xLLM K2MoE and MoVA models compatible with HF weights."""

import math
import os

# K2-Horizon MI355X optimizations. All tuned paths are on by default;
# set K2H_OPT=0 to fall back to the stock code paths (for A/B comparison).
_K2H = os.environ.get("K2H_OPT", "1") == "1"
_K2H_FUSED_TOPK = _K2H
_K2H_SP_ATTN = _K2H
_K2H_PERM_ROPE = _K2H
_K2H_SHARED_STREAM = False
_K2H_FOLD_SCALE = _K2H
_K2H_FAST_ROUTER = _K2H
_K2H_DECODE_MOE = _K2H
_K2H_ROPE_KV = _K2H
_K2H_SP_OVL = _K2H
_K2H_SP_MOE2 = _K2H
_K2H_SIDE_STREAM = []
_K2H_NORM_QKV = _K2H
_K2H_NORM_QKV_FOLD = False
_K2H_NORM_ROUTER = _K2H
_K2H_QKV_ROPE = _K2H
# Batch-size (M) thresholds for the decode kernels.
_K2H_DEC_QKV_MAXM = 4
_K2H_DEC_NR_MAXM = 2
_K2H_DEC_MOE_MAXM = 2
_K2H_DEC_EG_MAXM = 16
_K2H_ROUTE_Q = True
_K2H_SKQ_MAXM = 64 if _K2H else 0
_K2H_NRQ_MAXM = 0
_K2H_SKR_MAXM = 64 if _K2H else 0
_K2H_SKR_Q = 1
_K2H_SHDN_ADD = 1
_K2H_SKR_EG = 1
_K2H_SKR_EG_MIN = 4
# Tuned kernel configs.
_K2H_SKR_CFG = dict(splitk=32, bk=64, rb=16)
_K2H_SKQ_CFG = dict(splitk=16, bk=64)
_K2H_EG_CFG = dict(splitk=12, up_stages=1, preq=True, static=True, rb_dn=16, down_warps=1, dstatic=True)
_K2H_DM_CFG1 = dict(splitk=6, rb_up=32, rb_dn=32, up_warps=2, down_warps=2)
_K2H_DM_CFG2 = dict(splitk=12, rb_up=32, rb_dn=32, up_warps=1, down_warps=1, up_stages=1, down_stages=2)
_K2H_MOE_OVL = 0
_K2H_MOE_OVL_MIN = 8192
_K2H_COMM_STREAM = None
_K2H_ALT_STREAM = None


def _k2h_alt_stream():
    global _K2H_ALT_STREAM
    if _K2H_ALT_STREAM is None:
        _K2H_ALT_STREAM = torch.cuda.Stream()
    return _K2H_ALT_STREAM


def _k2h_perm_rope_ok(head_dim, rope_head_dim):
    return _K2H_PERM_ROPE and rope_head_dim * 2 == head_dim and head_dim % 4 == 0


def _k2h_perm_qk_rows(w, head_dim):
    # Per head [a|b|c|d] (quarters) -> [a|c|b|d]: the xLLM interleaved partial
    # rope becomes plain neox rope on the first head_dim/2 dims. q and k get the
    # same per-head permutation, so q.k (and attention) is unchanged.
    rows = w.shape[0]
    return (
        w.view(rows // head_dim, 4, head_dim // 4, *w.shape[1:])[:, [0, 2, 1, 3]]
        .reshape(w.shape)
        .contiguous()
    )
from contextlib import nullcontext
from functools import partial
from typing import Any, Dict, Iterable, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    is_dense_ffn_fully_dp,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearParallelGroup,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
from sglang.srt.layers.moe.utils import (
    RoutingMethodType,
    filter_moe_weight_param_global_expert,
)
from sglang.srt.layers.mova import RoutedValueExperts, mova_router_topk
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import PPMissingLayer, get_layer_id
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.layer_list import make_pp_layers
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_exec, get_parallel

_XLLM_SOURCE_ROUTER_PARTITIONS_CONFIG_KEY = "xllm_source_router_gemm_partitions"
_XLLM_SOURCE_ROUTER_PARTITIONS_MISSING = object()
_XLLM_CHECKPOINT_FORMAT_CONFIG_KEY = "_sglang_xllm_checkpoint_format"
_K2_HORIZON_HF_CHECKPOINT_FORMAT = "k2_horizon_hf"
_CONFIG_ATTR_MISSING = object()


class XllmGroupRMSNorm(nn.Module):
    """Reference grouped RMSNorm used by the xLLM model family."""

    def __init__(
        self,
        hidden_size: int,
        n_groups: int = 1,
        eps: float = 1e-6,
        zero_centered: bool = False,
    ):
        super().__init__()
        self.n_groups = n_groups
        self.hidden_size = hidden_size
        if n_groups <= 0 or hidden_size % n_groups:
            raise ValueError(
                f"hidden_size={hidden_size} must be divisible by n_groups={n_groups}"
            )
        self.variance_epsilon = eps
        self.zero_centered = zero_centered
        self.weight = nn.Parameter(
            torch.zeros(hidden_size) if zero_centered else torch.ones(hidden_size)
        )

    def forward(self, hidden_states, residual=None, post_residual_addition=None):
        if _K2H and post_residual_addition is None and hidden_states.is_cuda:
            from sglang.srt.models.k2h_group_norm import group_rmsnorm

            return group_rmsnorm(
                hidden_states, self.weight, self.n_groups, self.variance_epsilon,
                residual=residual, zero_centered=self.zero_centered,
            )
        if residual is not None:
            hidden_states = hidden_states + residual
            residual = hidden_states
        if post_residual_addition is not None:
            hidden_states = hidden_states + post_residual_addition
            residual = hidden_states
        orig_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        hidden_states = hidden_states.reshape(
            *hidden_states.shape[:-1], self.n_groups, -1
        )
        hidden_states = hidden_states * torch.rsqrt(
            hidden_states.pow(2).mean(-1, keepdim=True) + self.variance_epsilon
        )
        hidden_states = hidden_states.reshape(*hidden_states.shape[:-2], -1)
        weight = self.weight + 1.0 if self.zero_centered else self.weight
        hidden_states = (weight * hidden_states).to(orig_dtype)
        if residual is not None:
            return hidden_states, residual
        return hidden_states


def _is_k2_horizon_hf_checkpoint(config: PretrainedConfig) -> bool:
    return (
        getattr(config, _XLLM_CHECKPOINT_FORMAT_CONFIG_KEY, None)
        == _K2_HORIZON_HF_CHECKPOINT_FORMAT
    )


def _set_k2_horizon_alias(
    config: PretrainedConfig,
    *,
    source_name: str,
    target_name: str,
    value: Any,
) -> None:
    """Set one explicit K2Horizon schema alias, rejecting contradictions."""

    current = getattr(config, target_name, _CONFIG_ATTR_MISSING)
    if current is not _CONFIG_ATTR_MISSING and current is not None:
        if current != value:
            raise ValueError(
                f"K2Horizon config has conflicting {source_name}={value!r} "
                f"and {target_name}={current!r}"
            )
        return
    setattr(config, target_name, value)


def _normalize_k2_horizon_config(config: PretrainedConfig) -> None:
    """Translate the canonical K2Horizon HF schema to the native xLLM path.

    This adapter intentionally maps only fields that K2Horizon spells
    differently. In particular, source router GEMM topology is provenance,
    not an architecture property, so it must be supplied explicitly.
    """

    # Dense K2Horizon artifacts may omit the MoVA fields entirely, while the
    # remote config class supplies zero defaults. Treat both representations
    # identically, but keep malformed/negative values distinct from dense.
    mova_num_experts = getattr(config, "mova_num_experts", 0)
    if isinstance(mova_num_experts, bool) or not isinstance(mova_num_experts, int):
        raise ValueError(
            "K2Horizon mova_num_experts must be a non-negative integer, "
            f"got {mova_num_experts!r}."
        )
    if mova_num_experts < 0:
        raise ValueError(
            "K2Horizon mova_num_experts must be a non-negative integer, "
            f"got {mova_num_experts!r}."
        )
    is_mova = mova_num_experts > 0
    num_experts = getattr(config, "num_experts", 0)
    if (
        isinstance(num_experts, bool)
        or not isinstance(num_experts, int)
        or num_experts < 0
    ):
        raise ValueError(
            "K2Horizon num_experts must be a non-negative integer, "
            f"got {num_experts!r}."
        )
    has_moe_ffn = num_experts > 0

    if is_mova:
        if _get_xllm_source_router_gemm_partitions(config) is None:
            raise ValueError(
                "K2Horizon MoVA requires explicit source router GEMM provenance; "
                "SGLang will not infer it from runtime tensor parallelism. After "
                "confirming the training contract, pass "
                "--json-model-override-args "
                "'{\"xllm_source_router_gemm_partitions\": 2}' (use 1 only for "
                "a confirmed MP1 source checkpoint)."
            )

        _set_k2_horizon_alias(
            config,
            source_name="mova_num_experts",
            target_name="num_values",
            value=mova_num_experts,
        )
        mova_num_experts_per_tok = getattr(
            config, "mova_num_experts_per_tok", _CONFIG_ATTR_MISSING
        )
        if (
            isinstance(mova_num_experts_per_tok, bool)
            or not isinstance(mova_num_experts_per_tok, int)
            or not 0 < mova_num_experts_per_tok <= mova_num_experts
        ):
            raise ValueError(
                "K2Horizon mova_num_experts_per_tok must be a positive integer no "
                f"larger than mova_num_experts, got {mova_num_experts_per_tok!r}"
            )
        _set_k2_horizon_alias(
            config,
            source_name="mova_num_experts_per_tok",
            target_name="num_values_per_tok",
            value=mova_num_experts_per_tok,
        )
    else:
        mova_num_experts_per_tok = getattr(config, "mova_num_experts_per_tok", 0)
        if (
            isinstance(mova_num_experts_per_tok, bool)
            or not isinstance(mova_num_experts_per_tok, int)
            or mova_num_experts_per_tok != 0
        ):
            raise ValueError(
                "Dense K2Horizon requires mova_num_experts_per_tok=0, got "
                f"{mova_num_experts_per_tok!r}"
            )
        _set_k2_horizon_alias(
            config,
            source_name="mova_num_experts",
            target_name="num_values",
            value=0,
        )
        _set_k2_horizon_alias(
            config,
            source_name="mova_num_experts_per_tok",
            target_name="num_values_per_tok",
            value=0,
        )
        if not has_moe_ffn:
            for field in (
                "num_experts",
                "num_experts_per_tok",
                "num_shared_experts",
            ):
                value = getattr(config, field, 0)
                if isinstance(value, bool) or not isinstance(value, int) or value != 0:
                    raise ValueError(
                        f"Dense K2Horizon requires {field}=0, got {value!r}"
                    )
                # Some dense exports omit the MoE-only fields. Downstream model
                # construction reads them directly, so materialize the validated
                # dense defaults instead of relying on getattr fallbacks forever.
                setattr(config, field, 0)
        if getattr(config, "query_key_norm", False):
            raise ValueError(
                "Dense K2Horizon native loading does not support query/key "
                "normalization"
            )
        if getattr(config, "sliding_window", None) is not None or getattr(
            config, "use_sliding_window", False
        ):
            raise ValueError(
                "Dense K2Horizon native loading supports full causal attention only"
            )
        attention_gate_func = getattr(
            config, "attention_gate_func", _CONFIG_ATTR_MISSING
        )
        native_gate_func = getattr(config, "attn_gate_func", _CONFIG_ATTR_MISSING)
        if (
            attention_gate_func not in (_CONFIG_ATTR_MISSING, None)
            or native_gate_func not in (_CONFIG_ATTR_MISSING, None)
            or getattr(config, "apply_attn_gate", False)
        ):
            raise ValueError(
                "Dense K2Horizon native loading does not support gated attention"
            )

    attention_gate_func = getattr(config, "attention_gate_func", _CONFIG_ATTR_MISSING)
    if attention_gate_func is not _CONFIG_ATTR_MISSING:
        _set_k2_horizon_alias(
            config,
            source_name="attention_gate_func",
            target_name="attn_gate_func",
            value=attention_gate_func,
        )
        _set_k2_horizon_alias(
            config,
            source_name="attention_gate_func",
            target_name="apply_attn_gate",
            value=attention_gate_func is not None,
        )

    rope_parameters = getattr(config, "rope_parameters", _CONFIG_ATTR_MISSING)
    if rope_parameters is not _CONFIG_ATTR_MISSING and rope_parameters is not None:
        if not isinstance(rope_parameters, dict):
            raise ValueError(
                "K2Horizon rope_parameters must be a dictionary, got "
                f"{type(rope_parameters).__name__}"
            )
        rope_type = rope_parameters.get(
            "rope_type", rope_parameters.get("type", _CONFIG_ATTR_MISSING)
        )
        if is_mova and rope_type != "default":
            raise ValueError(
                "K2Horizon direct loading supports only explicit default "
                f"rope_parameters, got rope_type={rope_type!r}"
            )
        if not is_mova and rope_type not in ("default", "yarn"):
            raise ValueError(
                "Dense K2Horizon direct loading supports only explicit default "
                f"or yarn rope_parameters, got rope_type={rope_type!r}"
            )
        if (
            "rope_type" in rope_parameters
            and "type" in rope_parameters
            and rope_parameters["rope_type"] != rope_parameters["type"]
        ):
            raise ValueError(
                "K2Horizon rope_parameters has conflicting rope_type and type"
            )
        rope_theta = rope_parameters.get("rope_theta", _CONFIG_ATTR_MISSING)
        if rope_theta is _CONFIG_ATTR_MISSING:
            if is_mova:
                raise ValueError(
                    "K2Horizon default rope_parameters must explicitly provide "
                    "rope_theta"
                )
            # Dense K2Horizon YaRN artifacts generated during the TF5 config
            # transition persisted theta at the legacy top level only.
            rope_theta = getattr(config, "rope_theta", _CONFIG_ATTR_MISSING)
        if (
            rope_theta is _CONFIG_ATTR_MISSING
            or isinstance(rope_theta, bool)
            or not isinstance(rope_theta, (int, float))
            or not math.isfinite(rope_theta)
            or rope_theta <= 0
        ):
            raise ValueError(
                "K2Horizon rope_theta must be a positive finite number, got "
                f"{rope_theta!r}"
            )
        _set_k2_horizon_alias(
            config,
            source_name="rope_parameters.rope_theta",
            target_name="rope_theta",
            value=rope_theta,
        )
        default_rope_scaling = dict(rope_parameters)
        default_rope_scaling.pop("type", None)
        default_rope_scaling["rope_theta"] = rope_theta
        default_rope_scaling["rope_type"] = rope_type
        if rope_type == "yarn":
            supported_yarn_keys = {
                "attention_factor",
                "beta_fast",
                "beta_slow",
                "factor",
                "original_max_position_embeddings",
                "rope_theta",
                "rope_type",
                "truncate",
                "type",
            }
            unknown_yarn_keys = set(rope_parameters) - supported_yarn_keys
            if unknown_yarn_keys:
                raise ValueError(
                    "Dense K2Horizon YaRN has unsupported rope_parameters keys: "
                    f"{sorted(unknown_yarn_keys)}"
                )
            factor = rope_parameters.get("factor", _CONFIG_ATTR_MISSING)
            if (
                isinstance(factor, bool)
                or not isinstance(factor, (int, float))
                or not math.isfinite(factor)
                or factor <= 0
            ):
                raise ValueError(
                    "Dense K2Horizon YaRN factor must be positive and finite, "
                    f"got {factor!r}"
                )
            original_max_position_embeddings = rope_parameters.get(
                "original_max_position_embeddings", _CONFIG_ATTR_MISSING
            )
            if (
                isinstance(original_max_position_embeddings, bool)
                or not isinstance(original_max_position_embeddings, int)
                or original_max_position_embeddings <= 0
            ):
                raise ValueError(
                    "Dense K2Horizon YaRN original_max_position_embeddings must "
                    f"be a positive integer, got {original_max_position_embeddings!r}"
                )
            _set_k2_horizon_alias(
                config,
                source_name="rope_parameters.original_max_position_embeddings",
                target_name="original_max_position_embeddings",
                value=original_max_position_embeddings,
            )
            max_position_embeddings = getattr(
                config, "max_position_embeddings", _CONFIG_ATTR_MISSING
            )
            expected_max_position_embeddings = factor * original_max_position_embeddings
            if (
                isinstance(max_position_embeddings, bool)
                or not isinstance(max_position_embeddings, int)
                or not math.isclose(
                    max_position_embeddings,
                    expected_max_position_embeddings,
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )
            ):
                raise ValueError(
                    "Dense K2Horizon YaRN requires max_position_embeddings == "
                    "factor * original_max_position_embeddings; got "
                    f"{max_position_embeddings!r} != "
                    f"{expected_max_position_embeddings!r}"
                )
            for field, default in (("beta_fast", 32), ("beta_slow", 1)):
                value = rope_parameters.get(field, default)
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                ):
                    raise ValueError(
                        f"Dense K2Horizon YaRN {field} must be positive and "
                        f"finite, got {value!r}"
                    )
            truncate = rope_parameters.get("truncate", True)
            if not isinstance(truncate, bool):
                raise ValueError(
                    f"Dense K2Horizon YaRN truncate must be a bool, got {truncate!r}"
                )
            attention_factor = default_rope_scaling.pop("attention_factor", None)
            if attention_factor is not None:
                if (
                    isinstance(attention_factor, bool)
                    or not isinstance(attention_factor, (int, float))
                    or not math.isfinite(attention_factor)
                    or attention_factor <= 0
                ):
                    raise ValueError(
                        "Dense K2Horizon YaRN attention_factor must be positive "
                        f"and finite, got {attention_factor!r}"
                    )
                # HF's attention_factor is the final multiplier applied to
                # cos/sin. SGLang's attn_factor multiplies its own standard
                # YaRN mscale, so translate between those two conventions.
                default_attention_factor = (
                    1.0 if factor <= 1 else 0.1 * math.log(factor) + 1.0
                )
                default_rope_scaling["attn_factor"] = (
                    attention_factor / default_attention_factor
                )
        current_rope_scaling = getattr(config, "rope_scaling", _CONFIG_ATTR_MISSING)
        # Transformers 5 exposes rope_scaling as a property alias for the
        # original rope_parameters dictionary. That is the same source field,
        # not a second independently specified value.
        if current_rope_scaling == rope_parameters:
            setattr(config, "rope_scaling", default_rope_scaling)
        else:
            _set_k2_horizon_alias(
                config,
                source_name="rope_parameters",
                target_name="rope_scaling",
                value=default_rope_scaling,
            )
    elif not is_mova:
        raise ValueError(
            "Dense K2Horizon native loading requires explicit rope_parameters"
        )

    mlp_only_layers = getattr(config, "mlp_only_layers", _CONFIG_ATTR_MISSING)
    if mlp_only_layers is not _CONFIG_ATTR_MISSING:
        if not isinstance(mlp_only_layers, (list, tuple)) or any(
            isinstance(layer_id, bool) or not isinstance(layer_id, int)
            for layer_id in mlp_only_layers
        ):
            raise ValueError("K2Horizon mlp_only_layers must be a list of integers")
        expected_prefix = list(range(len(mlp_only_layers)))
        if list(mlp_only_layers) != expected_prefix:
            raise ValueError(
                "K2Horizon MoVA requires mlp_only_layers to be a contiguous "
                f"prefix starting at zero, got {list(mlp_only_layers)}"
            )
        if not has_moe_ffn and list(mlp_only_layers) != list(
            range(config.num_hidden_layers)
        ):
            raise ValueError(
                "Dense K2Horizon native loading requires every layer in mlp_only_layers"
            )
        _set_k2_horizon_alias(
            config,
            source_name="mlp_only_layers",
            target_name="num_dense_layers",
            value=len(mlp_only_layers),
        )
    elif not has_moe_ffn:
        raise ValueError(
            "Dense K2Horizon native loading requires explicit mlp_only_layers"
        )

    current_format = getattr(
        config, _XLLM_CHECKPOINT_FORMAT_CONFIG_KEY, _CONFIG_ATTR_MISSING
    )
    if current_format not in (
        _CONFIG_ATTR_MISSING,
        _K2_HORIZON_HF_CHECKPOINT_FORMAT,
    ):
        raise ValueError(
            "K2Horizon native adapter requires checkpoint format "
            f"{_K2_HORIZON_HF_CHECKPOINT_FORMAT!r}, got {current_format!r}"
        )
    setattr(
        config,
        _XLLM_CHECKPOINT_FORMAT_CONFIG_KEY,
        _K2_HORIZON_HF_CHECKPOINT_FORMAT,
    )


def _make_norm(config):
    """Create the appropriate RMSNorm for this config."""
    n_groups = getattr(config, "layernorm_num_groups", 1)
    is_mova = getattr(config, "num_values", 0) > 0
    if (n_groups is None or n_groups <= 1) and not is_mova:
        return RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    return XllmGroupRMSNorm(
        config.hidden_size,
        n_groups=n_groups or 1,
        eps=config.rms_norm_eps,
        # Converted xLLM MoVA stores zero-centered norm deltas. Canonical
        # K2Horizon HF stores ordinary one-centered RMSNorm weights directly.
        zero_centered=is_mova and not _is_k2_horizon_hf_checkpoint(config),
    )


def _get_xllm_source_router_gemm_partitions(
    config: PretrainedConfig,
) -> Optional[int]:
    """Read optional source-router provenance without inferring it from TP."""

    partitions = getattr(
        config,
        _XLLM_SOURCE_ROUTER_PARTITIONS_CONFIG_KEY,
        _XLLM_SOURCE_ROUTER_PARTITIONS_MISSING,
    )
    if partitions is _XLLM_SOURCE_ROUTER_PARTITIONS_MISSING:
        return None
    if (
        isinstance(partitions, bool)
        or not isinstance(partitions, int)
        or partitions not in (1, 2)
    ):
        raise ValueError(
            f"{_XLLM_SOURCE_ROUTER_PARTITIONS_CONFIG_KEY}={partitions!r} is "
            f"invalid (type={type(partitions).__name__}); when present it must "
            "be the integer 1 or 2. Omit the key to preserve legacy router "
            "GEMM behavior."
        )
    if config.hidden_size % partitions:
        raise ValueError(
            f"explicit {_XLLM_SOURCE_ROUTER_PARTITIONS_CONFIG_KEY}={partitions} "
            f"requires hidden_size divisible by {partitions}; got "
            f"hidden_size={config.hidden_size}"
        )
    return partitions


def _xllm_router_gemm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    source_partitions: Optional[int],
) -> torch.Tensor:
    """Reproduce the source xLLM router GEMM's partition rounding contract."""

    # Old xLLM artifacts have no source-topology provenance. Preserve their
    # exact pre-contract behavior instead of guessing how the router was run.
    if source_partitions is None:
        return F.linear(hidden_states, weight)
    if isinstance(source_partitions, bool) or not isinstance(source_partitions, int):
        raise ValueError(
            "explicit xLLM router source partitions must be the integer 1 or "
            f"2; got {source_partitions!r} "
            f"(type={type(source_partitions).__name__})"
        )
    if source_partitions not in (1, 2):
        raise ValueError(
            "explicit xLLM router source partitions must be 1 or 2, got "
            f"{source_partitions}"
        )
    if hidden_states.ndim < 1 or weight.ndim != 2:
        raise ValueError(
            "xLLM router GEMM expects input [..., hidden] and weight "
            f"[routes, hidden]; got input={tuple(hidden_states.shape)}, "
            f"weight={tuple(weight.shape)}"
        )
    if hidden_states.shape[-1] != weight.shape[-1]:
        raise ValueError(
            "xLLM router input and weight hidden dimensions differ; got "
            f"input={tuple(hidden_states.shape)}, weight={tuple(weight.shape)}"
        )
    if hidden_states.shape[-1] % source_partitions:
        raise ValueError(
            f"explicit xLLM router partitions={source_partitions} requires "
            f"hidden size divisible by {source_partitions}; got hidden_size="
            f"{hidden_states.shape[-1]}"
        )
    if hidden_states.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError(
            "Explicit xLLM source router GEMM provenance requires BF16 input "
            f"and weight; got input={hidden_states.dtype}, weight={weight.dtype}"
        )

    if source_partitions == 1:
        return F.linear(hidden_states, weight).float()

    # Native xLLM row-shards each router across MP2. Each rank performs a BF16
    # partial GEMM, rounds that result to BF16, casts it to FP32, and then the
    # FP32 all-reduce adds the two partials. Emulate that ordering locally.
    input_parts = hidden_states.chunk(source_partitions, dim=-1)
    weight_parts = weight.chunk(source_partitions, dim=-1)
    first = F.linear(input_parts[0].contiguous(), weight_parts[0].contiguous())
    second = F.linear(input_parts[1].contiguous(), weight_parts[1].contiguous())
    return first.float() + second.float()


def _validate_mova_config(
    config: PretrainedConfig,
    quant_config: Optional[QuantizationConfig],
) -> None:
    """Fail early for native runtime combinations that cannot be served exactly."""

    if getattr(config, "model_type", None) in ("xllm", "k2_horizon"):
        if torch.get_default_dtype() != torch.bfloat16:
            raise ValueError(
                "Native xLLM/K2 Horizon serving requires --dtype bfloat16: "
                "the released checkpoints persist float32 dtype metadata but "
                "their weights and validated runtime contract are BF16."
            )
        if quant_config is not None and quant_config.get_name() != "compressed_tensors":
            raise ValueError(
                "Native xLLM/K2 Horizon serving supports only "
                "compressed-tensors quantized model weights"
            )

        runtime = get_exec()
        if runtime.overlap.enable_two_batch_overlap:
            raise ValueError(
                "Native xLLM/K2 Horizon serving does not yet support "
                "--enable-two-batch-overlap"
            )

        moe_runtime = runtime.moe
        unsupported_expert_remap = (
            moe_runtime.enable_eplb
            or moe_runtime.init_expert_location != "trivial"
            or moe_runtime.ep_num_redundant_experts > 0
        )
        if unsupported_expert_remap:
            raise ValueError(
                "Native xLLM/K2 Horizon serving does not yet support EPLB, "
                "non-trivial initial expert placement, or redundant experts; "
                "these modes require logical-to-physical expert remapping on "
                "every MoE backend."
            )

    if getattr(config, "num_values", 0) <= 0:
        # Legacy K2 checkpoints use model_type="xllm" for the ordinary
        # attention path.  XllmAttention implements partial RoPE and biased
        # QKV projections, but it does not implement the original xLLM
        # query/key normalization, sliding-window attention, or attention
        # gating variants.  Reject those layouts here instead of silently
        # loading them with different attention math.
        if getattr(config, "query_key_norm", False):
            raise ValueError(
                "Native dense xLLM attention does not support query/key normalization"
            )
        if getattr(config, "sliding_window", None) is not None or getattr(
            config, "use_sliding_window", False
        ):
            raise ValueError(
                "Native dense xLLM attention supports full causal attention only"
            )
        if getattr(config, "apply_attn_gate", False):
            raise ValueError(
                "Native dense xLLM attention does not support gated attention"
            )
        return
    _get_xllm_source_router_gemm_partitions(config)
    if getattr(config, "attention_bias", False):
        raise ValueError("K2 Horizon MoVA requires bias-free Q/K/V/O projections")
    if getattr(config, "query_key_norm", False):
        raise ValueError("K2 Horizon MoVA does not support query/key normalization")
    if not getattr(config, "apply_attn_gate", False):
        raise ValueError("K2 Horizon MoVA requires the xLLM attention gate")
    head_dim = getattr(
        config, "head_dim", config.hidden_size // config.num_attention_heads
    )
    if head_dim % 2:
        raise ValueError(f"MoVA requires an even RoPE head dimension, got {head_dim}")
    if config.num_attention_heads % config.num_key_value_heads:
        raise ValueError("MoVA requires query heads to be divisible by KV heads")
    if getattr(config, "rope_head_dim", head_dim) != head_dim:
        raise ValueError("K2 Horizon MoVA requires full-head interleaved RoPE")
    rope_scaling = getattr(config, "rope_scaling", None)
    # Transformers 5 normalizes a JSON ``rope_scaling: null`` into an
    # explicit default-RoPE dictionary.  That representation does not change
    # the rotary math and must not be confused with linear/dynamic scaling.
    if rope_scaling is not None and not (
        isinstance(rope_scaling, dict)
        and rope_scaling.get("rope_type", rope_scaling.get("type")) == "default"
    ):
        raise ValueError("K2 Horizon MoVA does not support non-default RoPE scaling")
    if getattr(config, "sliding_window", None) is not None or getattr(
        config, "use_sliding_window", False
    ):
        raise ValueError("K2 Horizon MoVA uses full causal RadixAttention only")
    if getattr(config, "attn_gate_func", "silu") not in ("silu", "softplus"):
        raise ValueError("MoVA supports only silu and softplus attention gates")
    if getattr(config, "router_score_func", "sigmoid") not in ("sigmoid", "softmax"):
        raise ValueError("MoVA supports only sigmoid and softmax value routing")
    router_scale = getattr(config, "router_scaling_factor", 1.0)
    if router_scale is None or not math.isfinite(router_scale) or router_scale <= 0:
        raise ValueError(
            f"MoVA requires a positive finite router scaling factor, got {router_scale}"
        )
    num_dense_layers = getattr(config, "num_dense_layers", None)
    if (
        num_dense_layers is None
        or not 0 <= num_dense_layers <= config.num_hidden_layers
    ):
        raise ValueError(
            "MoVA requires num_dense_layers in [0, num_hidden_layers], got "
            f"{num_dense_layers}"
        )
    expected_dense_layers = list(range(num_dense_layers))
    if list(getattr(config, "mlp_only_layers", [])) != expected_dense_layers:
        raise ValueError(
            "K2 Horizon MoVA requires dense attention and dense FFN prefix layers to "
            f"match exactly; expected mlp_only_layers={expected_dense_layers}"
        )
    if getattr(config, "decoder_sparse_step", 1) != 1:
        raise ValueError("K2 Horizon MoVA requires decoder_sparse_step=1")
    num_values = config.num_values
    top_k = getattr(config, "num_values_per_tok", 0)
    if not 0 < top_k <= num_values:
        raise ValueError(
            f"num_values_per_tok must be in [1, {num_values}], got {top_k}"
        )
    if getattr(config, "num_experts", 0) <= 0:
        raise ValueError("MoVA requires sparse MoE feed-forward layers")
    n_groups = getattr(config, "layernorm_num_groups", 1) or 1
    if config.hidden_size % n_groups:
        raise ValueError(
            f"hidden size {config.hidden_size} is not divisible by {n_groups} norm groups"
        )
    attn_tp_size = get_parallel().attn_tp_size
    if config.num_attention_heads % attn_tp_size:
        raise ValueError(f"MoVA query heads must be divisible by TP={attn_tp_size}")
    if config.num_key_value_heads % attn_tp_size:
        raise ValueError(
            "K2 Horizon MoVA requires TP <= KV heads and KV heads divisible by TP; "
            f"got TP={attn_tp_size}, KV heads={config.num_key_value_heads}"
        )


def _xllm_stacked_params_mapping(config: PretrainedConfig):
    if getattr(config, "num_values", 0) <= 0:
        return [
            (".qkv_proj", ".q_proj", "q"),
            (".qkv_proj", ".k_proj", "k"),
            (".qkv_proj", ".v_proj", "v"),
            (".gate_up_proj", ".gate_proj", 0),
            (".gate_up_proj", ".up_proj", 1),
        ]

    mapping = [
        (".gate_up_proj", ".gate_proj", 0),
        (".gate_up_proj", ".up_proj", 1),
    ]
    mapping.extend(
        (".v_experts.weight", f".v_experts.{expert_id}.weight", expert_id)
        for expert_id in range(config.num_values)
    )
    return mapping


def permute_to_xllm(x):
    """Interleave first half and second half: [0,1,...,63,64,...,127] -> [0,64,1,65,...,63,127]"""
    return x.reshape(*x.shape[:-1], 2, -1).transpose(-1, -2).reshape(*x.shape[:-1], -1)


def permute_to_hf(x):
    """Inverse of permute_to_xllm: [0,64,1,65,...,63,127] -> [0,1,...,63,64,...,127]"""
    return x.reshape(*x.shape[:-1], -1, 2).transpose(-1, -2).reshape(*x.shape[:-1], -1)


def _k2h_row_linear(layer, x):
    """Row-parallel linear; marked bf16 weights take the skinny kernel at decode
    (marked fp8 ones get there through their quantization scheme)."""
    if getattr(layer, "k2h_fp8_skinny", False) and layer.weight.dtype == torch.bfloat16:
        from sglang.srt.models.k2h_fp8_skinny import fp8_skinny_eligible, fp8_skinny_linear

        if fp8_skinny_eligible(layer, x):
            return fp8_skinny_linear(
                x, layer.weight, None, defer=getattr(layer, "k2h_defer_reduce", 0)
            )
    return layer(x)[0]


class XllmMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
        quant_config: Optional[QuantizationConfig] = None,
        reduce_results: bool = True,
        prefix: str = "",
        *,
        parallel_group: LinearParallelGroup = "tp",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
            parallel_group=parallel_group,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=add_prefix("down_proj", prefix),
            parallel_group=parallel_group,
        )
        if hidden_act != "silu":
            raise ValueError(
                f"Unsupported activation: {hidden_act}. Only silu is supported for now."
            )
        self.act_fn = SiluAndMul()

    def forward(
        self,
        x,
        add_to=None,
    ):
        gp = self.gate_up_proj
        if (
            getattr(gp, "k2h_fp8_skinny", False)
            and isinstance(x, torch.Tensor)
            and getattr(gp, "bias", None) is None
            and type(self.act_fn).__name__ == "SiluAndMul"
        ):
            from sglang.srt.models.k2h_fp8_skinny import (
                fp8_skinny_eligible,
                fp8_skinny_linear_act,
                skinny_scale,
            )

            if x.shape[0] > 0 and fp8_skinny_eligible(gp, x):
                # split-K fp8 gate_up GEMM whose reduce applies SiluAndMul
                a = fp8_skinny_linear_act(
                    x, gp.weight, skinny_scale(gp),
                    shuffled=getattr(gp, "aiter_bpreshuffled", False),
                )
                x = _k2h_row_linear(self.down_proj, a)
                if add_to is not None:
                    add_to += x
                    return add_to
                return x
        w = self.gate_up_proj.weight
        if (
            _K2H_SKR_MAXM
            and isinstance(x, torch.Tensor)
            and x.dim() == 2
            and 4 < x.shape[0] <= _K2H_SKR_MAXM
            and x.dtype == torch.bfloat16
            and w.dtype == torch.bfloat16
            and w.shape[0] <= 1024
            and getattr(self.gate_up_proj, "bias", None) is None
        ):
            from sglang.srt.models.k2h_skinny import skinny_linear_act

            # split-K gate_up GEMM whose reduce applies SiluAndMul
            x = skinny_linear_act(x.contiguous(), w, **_K2H_SKR_CFG)
            wd = self.down_proj.weight
            if (
                add_to is not None
                and not self.down_proj.reduce_results
                and wd.dtype == torch.bfloat16
                and wd.shape[1] <= 256
                and wd.shape[0] % 64 == 0
                and add_to.is_contiguous()
                and add_to.shape == (x.shape[0], wd.shape[0])
                and add_to.dtype == torch.bfloat16
            ):
                from sglang.srt.models.k2h_skinny import down_add_

                # down GEMM + `add_to += shared` in one kernel
                return down_add_(x, wd, add_to, bn=64)
        else:
            gate_up, _ = self.gate_up_proj(x)
            x = self.act_fn(gate_up)
        x, _ = self.down_proj(x)
        if add_to is not None:
            add_to += x
            return add_to
        return x


class XllmMoEGate(nn.Module):
    """Router gate for xllm.

    Stores weight and bias separately. The bias is used as correction_bias
    for expert selection (added to sigmoid scores) but not in the linear
    computation of router logits.
    """

    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.source_router_gemm_partitions = _get_xllm_source_router_gemm_partitions(
            config
        )
        self.weight = nn.Parameter(
            torch.empty((config.num_experts, config.hidden_size))
        )
        if getattr(config, "moe_gate_bias", False):
            # topk_sigmoid kernel requires correction_bias in float32
            self.bias = nn.Parameter(
                torch.empty(config.num_experts, dtype=torch.float32)
            )
        else:
            self.bias = None

    def forward(self, hidden_states: torch.Tensor):
        # The reference router applies sigmoid/softmax in FP32 after the BF16
        # GEMM (or after the explicit source-partition reduction).
        return _xllm_router_gemm(
            hidden_states, self.weight, self.source_router_gemm_partitions
        ).float()


class XllmSparseMoeBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = get_parallel().tp_size
        self.layer_id = layer_id
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        self.router_scaling_factor = getattr(config, "router_scaling_factor", 1.0)

        self.gate = XllmMoEGate(config)

        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=config.norm_topk_prob,
            layer_id=layer_id,
            scoring_func=getattr(config, "router_score_func", "sigmoid"),
            correction_bias=self.gate.bias,
            # xLLM needs explicit ids and weights so correction-bias routing,
            # EPLB remapping, and post-renormalization scaling keep identical
            # semantics on every MoE runner backend.
            output_format=TopKOutputFormat.STANDARD,
        )

        self.experts = get_moe_impl_class(quant_config)(
            layer_id=self.layer_id,
            top_k=config.num_experts_per_tok,
            num_experts=config.num_experts + get_exec().moe.ep_num_redundant_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
            routing_method_type=RoutingMethodType.RenormalizeNaive,
        )
        self.topk.bind_runner_backend(
            self.experts.runner_backend,
            routing_method_type=self.experts.routing_method_type,
        )

        # Shared expert (no gating — output added directly)
        num_shared_experts = getattr(config, "num_shared_experts", 0)
        if num_shared_experts > 0:
            shared_intermediate_size = config.moe_intermediate_size * num_shared_experts
            self.shared_experts = XllmMLP(
                hidden_size=config.hidden_size,
                intermediate_size=shared_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=add_prefix("shared_experts", prefix),
                parallel_group="replicated"
                if (
                    get_moe_a2a_backend().is_deepep()
                    or get_moe_a2a_backend().is_ascend_ops()
                    or get_moe_a2a_backend().is_mori()
                    or get_moe_a2a_backend().is_flashinfer()
                )
                else "tp",
            )
        else:
            self.shared_experts = None

        if get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_mori():
            self.num_experts = (
                config.num_experts + get_exec().moe.ep_num_redundant_experts
            )
            self.top_k = config.num_experts_per_tok

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
            and filter_moe_weight_param_global_expert(
                name, x, self.experts.num_local_experts
            )
        ]

    def _forward_shared_experts(self, hidden_states: torch.Tensor):
        if self.shared_experts is not None:
            return self.shared_experts(hidden_states)
        return None

    def _forward_deepep(self, hidden_states: torch.Tensor, forward_batch: ForwardBatch):
        shared_output = None
        if hidden_states.shape[0] > 0:
            router_logits = self.gate(hidden_states)
            shared_output = self._forward_shared_experts(hidden_states)
            # DeepEP/EPLB requires the current dispatched TopK path so logical
            # expert ids can be remapped and padded rows can be masked.
            topk_output = self.topk(
                hidden_states,
                router_logits,
            )
            # Apply router scaling factor after renormalization
            if self.router_scaling_factor != 1.0:
                scaled_weights = topk_output.topk_weights * self.router_scaling_factor
                if hasattr(topk_output, "_replace"):
                    topk_output = topk_output._replace(topk_weights=scaled_weights)
                else:
                    topk_output.topk_weights = scaled_weights
        else:
            topk_output = self.topk.empty_topk_output(
                hidden_states.device,
            )
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )

        if shared_output is not None:
            final_hidden_states.add_(shared_output)

        return final_hidden_states

    def _k2h_decode_ok(self):
        ok = getattr(self, "_k2h_dec_ok", None)
        if ok is None:
            ex = self.experts
            w13 = getattr(ex, "w13_weight", None)
            ok = (
                hasattr(self, "_k2h_scale_folded")
                and self.shared_experts is not None
                and self.gate.source_router_gemm_partitions is None
                and self.gate.bias is not None
                and self.topk.topk_config.scoring_func == "sigmoid"
                and self.topk.topk_config.renormalize
                and w13 is not None
                and getattr(w13, "is_shuffled", False)
                and w13.dtype == torch.float8_e4m3fn
                and getattr(ex, "w13_weight_scale", None) is not None
                and ex.w13_weight_scale.dtype == torch.float32
                and ex.w13_weight_scale.dim() == 3
                and not getattr(self.shared_experts.gate_up_proj.weight, "is_shuffled", False)
                and self.shared_experts.gate_up_proj.weight.dtype == torch.bfloat16
                and self.shared_experts.down_proj.weight.dtype == torch.bfloat16
                and w13.shape[0] == getattr(ex, "num_local_experts", -1)
            )
            self._k2h_dec_ok = ok
            if ok:
                self._k2h_e0 = ex.moe_ep_rank * w13.shape[0]
        return ok

    def _k2h_shared_full(self):
        w = getattr(self, "_k2h_sh_full", None)
        if w is None:
            from sglang.srt.distributed import get_tp_group

            g = get_tp_group()
            se = self.shared_experts
            gu = se.gate_up_proj.weight.contiguous()
            ns = gu.shape[0] // 2
            tp = g.world_size
            gu_all = g.all_gather(gu, dim=0).view(tp, 2, ns, gu.shape[1])
            full_gu = torch.cat(
                [gu_all[:, 0].reshape(tp * ns, -1), gu_all[:, 1].reshape(tp * ns, -1)], 0
            ).contiguous()
            full_d = g.all_gather(se.down_proj.weight.contiguous(), dim=-1).contiguous()
            w = self._k2h_sh_full = (full_gu, full_d)
        return w

    def _k2h_sp_forward(self, x_s: torch.Tensor):
        import aiter
        from aiter import ActivationType, QuantType, get_hip_quant
        from aiter.fused_moe import fused_moe as _aiter_fused_moe

        from sglang.srt.layers import layernorm_sp as SP

        x_s = _k2h_sp_padmask(x_s)
        logits = self.gate(x_s)
        if _K2H_FUSED_TOPK:
            topk_output = self.topk(x_s, logits)
        else:
            topk_output = self.topk.forward_native(x_s, logits)
        w = topk_output.topk_weights.float()
        ids = topk_output.topk_ids.to(torch.int32)
        if self.router_scaling_factor != 1.0 and not getattr(self, "_k2h_scale_folded", False):
            w = w * self.router_scaling_factor
        q_s, sc_s = get_hip_quant(QuantType.per_1x128)(x_s, quant_dtype=aiter.dtypes.fp8)
        gu, dw = self._k2h_shared_full()
        if not _K2H_SP_OVL:
            sh = F.linear(self.shared_experts.act_fn(F.linear(x_s, gu)), dw)
        ts = x_s.shape[0]
        nq = q_s.shape[1]
        sc_b = sc_s.contiguous().view(torch.uint8).view(ts, -1)
        nsc = sc_b.shape[1]
        nk = ids.shape[1] * 4
        pk = torch.empty((ts, nq + nsc + 2 * nk), dtype=torch.uint8, device=x_s.device)
        pk[:, :nq] = q_s.view(torch.uint8)
        pk[:, nq:nq + nsc] = sc_b
        pk[:, nq + nsc:nq + nsc + nk] = ids.contiguous().view(torch.uint8)
        pk[:, nq + nsc + nk:] = w.contiguous().view(torch.uint8)
        g = SP.all_gather_token_rows(pk.view(torch.bfloat16)).view(torch.uint8)
        _S = _K2H_SP_SPLIT
        if (
            _S > 1 and ts % _S == 0 and g.shape[0] >= _K2H_SP_SPLIT_MIN
            and not torch.cuda.is_current_stream_capturing() and not _K2H_EXP_COUNT
        ):
            import torch.distributed as dist
            from sglang.srt.distributed import get_tp_group

            tp = g.shape[0] // ts
            sub = ts // _S
            ex = self.experts
            cur = torch.cuda.current_stream()
            if not _K2H_SIDE_STREAM:
                _K2H_SIDE_STREAM.append(torch.cuda.Stream())
            side = _K2H_SIDE_STREAM[0]
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                sh = F.linear(self.shared_experts.act_fn(F.linear(x_s, gu)), dw)
            x_s.record_stream(side)
            gv = g.view(tp, _S, sub, g.shape[1])
            pg = get_tp_group().device_group
            rs, works = [], []
            for c in range(_S):
                gc = gv[:, c].reshape(tp * sub, g.shape[1])
                o = _aiter_fused_moe(
                    gc[:, :nq].contiguous().view(q_s.dtype), ex.w13_weight, ex.w2_weight,
                    gc[:, nq + nsc + nk:].contiguous().view(torch.float32),
                    gc[:, nq + nsc:nq + nsc + nk].contiguous().view(torch.int32),
                    expert_mask=getattr(ex.dispatcher, "expert_mask_gpu", None),
                    activation=ActivationType.Silu, quant_type=QuantType.per_128x128,
                    w1_scale=ex.w13_weight_scale, w2_scale=ex.w2_weight_scale,
                    a1_scale=gc[:, nq:nq + nsc].contiguous().view(sc_s.dtype), dtype=torch.bfloat16,
                )
                rc = torch.empty((sub, o.shape[1]), dtype=o.dtype, device=o.device)
                works.append((dist.reduce_scatter_tensor(rc, o, group=pg, async_op=True), o))
                rs.append(rc)
            for wk, _o in works:
                wk.wait()
            r = torch.cat(rs, 0)
            cur.wait_stream(side)
            sh.record_stream(cur)
            r += sh
            return r
        q = g[:, :nq].contiguous().view(q_s.dtype)
        sc = g[:, nq:nq + nsc].contiguous().view(sc_s.dtype)
        idsf = g[:, nq + nsc:nq + nsc + nk].contiguous().view(torch.int32)
        if _K2H_EXP_COUNT:
            _k2h_count_experts(self, idsf)
        wf = g[:, nq + nsc + nk:].contiguous().view(torch.float32)
        ex = self.experts
        out = _aiter_fused_moe(
            q, ex.w13_weight, ex.w2_weight, wf, idsf,
            expert_mask=getattr(ex.dispatcher, "expert_mask_gpu", None),
            activation=ActivationType.Silu, quant_type=QuantType.per_128x128,
            w1_scale=ex.w13_weight_scale, w2_scale=ex.w2_weight_scale,
            a1_scale=sc, dtype=torch.bfloat16,
        )
        if _K2H_SP_OVL:
            if not _K2H_SIDE_STREAM:
                _K2H_SIDE_STREAM.append(torch.cuda.Stream())
            side = _K2H_SIDE_STREAM[0]
            cur = torch.cuda.current_stream()
            side.wait_stream(cur)
            with torch.cuda.stream(side):
                sh = F.linear(self.shared_experts.act_fn(F.linear(x_s, gu)), dw)
            x_s.record_stream(side)
            r = SP.reduce_scatter_token_rows(out)
            cur.wait_stream(side)
            sh.record_stream(cur)
            r += sh
            return r
        r = SP.reduce_scatter_token_rows(out)
        r += sh
        return r

    def _k2h_decode_forward(self, hidden_states: torch.Tensor):
        from sglang.srt.models.k2h_fast_router import fast_route
        from sglang.srt.models.k2h_decode_moe import decode_moe_fused_at

        x = hidden_states.contiguous()
        lg = getattr(self, "_k2h_pre_logits", None)
        xq_kw = {}
        if lg is not None and lg.shape[0] == x.shape[0]:
            from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

            self._k2h_pre_logits = None
            pxq = getattr(self, "_k2h_pre_xq", None)
            self._k2h_pre_xq = None
            if pxq is not None and pxq[0].shape[0] == x.shape[0]:
                xq_kw = dict(xq=pxq[0], sx=pxq[1])
            w, ids = moe_fused_gate(
                lg, self.gate.bias, self.topk.topk_config.top_k,
                scoring_func="sigmoid", renormalize=True,
                routed_scaling_factor=self.router_scaling_factor,
                apply_routed_scaling_factor_on_output=False,
            )
        elif x.shape[0] > _K2H_DEC_MOE_MAXM and _K2H_ROUTE_Q:
            from sglang.srt.models.k2h_fast_router import fast_route_q
            from sglang.srt.models.k2h_dmoe_eg import decode_moe_eg

            if _K2H_SKR_EG and _K2H_SKR_EG_MIN < x.shape[0] <= _K2H_SKR_MAXM:
                from sglang.srt.models.k2h_skinny import skinny_route

                # split-K router + fused gate + 1x128 fp8 quant of x
                w, ids, _, xq, sx = skinny_route(
                    x.contiguous(), self.gate.weight, self.gate.bias,
                    self.topk.topk_config.top_k, self.router_scaling_factor,
                    apply_scale=False, quant=True, **_K2H_SKR_CFG,
                )
            else:
                # router GEMV also emits the 1x128 fp8 quant of x for the expert-grouped MoE
                w, ids, _, xq, sx = fast_route_q(
                    x, self.gate.weight, self.gate.bias, self.topk.topk_config.top_k,
                    self.router_scaling_factor, apply_scale=False,
                )
            ex = self.experts
            return decode_moe_eg(
                x, ids, w, ex.w13_weight, ex.w13_weight_scale, ex.w2_weight, ex.w2_weight_scale,
                self._k2h_e0, self.shared_experts.gate_up_proj.weight,
                self.shared_experts.down_proj.weight, xq=xq, sx=sx, **_K2H_EG_CFG,
            )
        else:
            w, ids, _ = fast_route(
                x, self.gate.weight, self.gate.bias, self.topk.topk_config.top_k,
                self.router_scaling_factor, apply_scale=False,
            )
        ex = self.experts
        if x.shape[0] > _K2H_DEC_MOE_MAXM:
            from sglang.srt.models.k2h_dmoe_eg import decode_moe_eg

            return decode_moe_eg(
                x, ids, w, ex.w13_weight, ex.w13_weight_scale, ex.w2_weight, ex.w2_weight_scale,
                self._k2h_e0, self.shared_experts.gate_up_proj.weight,
                self.shared_experts.down_proj.weight, **xq_kw, **_K2H_EG_CFG,
            )
        return decode_moe_fused_at(
            x, ids, w, ex.w13_weight, ex.w13_weight_scale, ex.w2_weight, ex.w2_weight_scale,
            self._k2h_e0, self.shared_experts.gate_up_proj.weight,
            self.shared_experts.down_proj.weight,
            **(_K2H_DM_CFG1 if x.shape[0] == 1 else _K2H_DM_CFG2),
        )

    def _forward_router_experts(self, hidden_states: torch.Tensor):
        if (
            _K2H_FAST_ROUTER
            and hidden_states.is_cuda
            and 0 < hidden_states.shape[0] <= 8
            and self.gate.source_router_gemm_partitions is None
            and self.gate.bias is not None
            and self.topk.topk_config.scoring_func == "sigmoid"
            and self.topk.topk_config.renormalize
        ):
            from sglang.srt.layers.moe.topk import StandardTopKOutput
            from sglang.srt.models.k2h_fast_router import fast_route

            folded = getattr(self, "_k2h_scale_folded", False)
            w, ids, logits = fast_route(
                hidden_states.contiguous(),
                self.gate.weight,
                self.gate.bias,
                self.topk.topk_config.top_k,
                self.router_scaling_factor,
                apply_scale=(not folded) and self.router_scaling_factor != 1.0,
            )
            return self.experts(hidden_states, StandardTopKOutput(w, ids, logits))
        if (
            _K2H_FAST_ROUTER
            and hidden_states.is_cuda
            and 8 < hidden_states.shape[0] <= _K2H_SKR_MAXM
            and hidden_states.dtype == torch.bfloat16
            and self.gate.weight.dtype == torch.bfloat16
            and self.gate.source_router_gemm_partitions is None
            and self.gate.bias is not None
            and self.topk.topk_config.scoring_func == "sigmoid"
            and self.topk.topk_config.renormalize
        ):
            from sglang.srt.layers.moe.topk import StandardTopKOutput
            from sglang.srt.models.k2h_skinny import skinny_route

            folded = getattr(self, "_k2h_scale_folded", False)
            # split-K router GEMM whose reduce runs the sigmoid/bias top-k gate
            hs = hidden_states.contiguous()
            r = skinny_route(
                hs, self.gate.weight, self.gate.bias,
                self.topk.topk_config.top_k, self.router_scaling_factor,
                apply_scale=(not folded) and self.router_scaling_factor != 1.0,
                quant=bool(_K2H_SKR_Q), **_K2H_SKR_CFG,
            )
            w, ids, logits = r[:3]
            if _K2H_SKR_Q:
                # 1x128 fp8 quant of x for the aiter MoE runner (bit-exact with aiter's quant)
                from sglang.srt.layers.moe.moe_runner import aiter as _k2h_ar

                _k2h_ar._K2H_PREQ[0] = (hs.data_ptr(), r[3], r[4])
            return self.experts(hs, StandardTopKOutput(w, ids, logits))
        router_logits = self.gate(hidden_states)
        if _K2H_FUSED_TOPK:
            topk_output = self.topk(hidden_states, router_logits)
        else:
            topk_output = self.topk.forward_native(hidden_states, router_logits)
        # Apply router scaling factor after renormalization
        # TopK output is a NamedTuple (immutable), so we must replace it
        if self.router_scaling_factor != 1.0 and not getattr(
            self, "_k2h_scale_folded", False
        ):
            topk_output = topk_output._replace(
                topk_weights=topk_output.topk_weights * self.router_scaling_factor
            )
        return self.experts(hidden_states, topk_output)

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        if (
            get_moe_a2a_backend().is_deepep()
            or get_moe_a2a_backend().is_ascend_ops()
            or get_moe_a2a_backend().is_mori()
        ):
            return self._forward_deepep(hidden_states, forward_batch)

        if _K2H_DECODE_MOE and 0 < num_tokens <= max(_K2H_DEC_MOE_MAXM, _K2H_DEC_EG_MAXM) and self._k2h_decode_ok():
            return self._k2h_decode_forward(hidden_states).view(num_tokens, hidden_dim)
        if hidden_states.shape[0] == 0:
            shared_output = None
            topk_output = self.topk.empty_topk_output(
                hidden_states.device,
            )
            final_hidden_states = self.experts(hidden_states, topk_output)
        elif (
            _K2H_SHARED_STREAM
            and self.shared_experts is not None
            and num_tokens <= 64
            and torch.cuda.is_current_stream_capturing()
        ):
            # Routed experts on the main stream, shared expert overlapped on an
            # alt stream (graph capture only, so no allocator stream hazards).
            cur = torch.cuda.current_stream()
            alt = _k2h_alt_stream()
            alt.wait_stream(cur)
            final_hidden_states = self._forward_router_experts(hidden_states)
            with torch.cuda.stream(alt):
                shared_output = self._forward_shared_experts(hidden_states)
            cur.wait_stream(alt)
        elif (
            _K2H_MOE_OVL >= 2
            and num_tokens >= _K2H_MOE_OVL_MIN
            and not torch.cuda.is_current_stream_capturing()
            and get_parallel().tp_size > 1
        ):
            out = self._k2h_moe_overlap(hidden_states, _K2H_MOE_OVL).view(num_tokens, hidden_dim)
            out._k2h_reduced = True
            return out
        elif (
            _K2H_SHDN_ADD
            and self.shared_experts is not None
            and 4 < num_tokens <= _K2H_SKR_MAXM
            and hidden_states.dtype == torch.bfloat16
        ):
            # routed first; the shared expert's down GEMM accumulates into the routed output
            final_hidden_states = self._forward_router_experts(hidden_states)
            return self.shared_experts(hidden_states, add_to=final_hidden_states).view(
                num_tokens, hidden_dim
            )
        else:
            shared_output = self._forward_shared_experts(hidden_states)
            final_hidden_states = self._forward_router_experts(hidden_states)

        if shared_output is not None:
            final_hidden_states += shared_output

        return final_hidden_states.view(num_tokens, hidden_dim)

    def _k2h_moe_piece(self, h):
        shared_output = self._forward_shared_experts(h)
        out = self._forward_router_experts(h)
        if shared_output is not None:
            out += shared_output
        return out

    def _k2h_moe_overlap(self, x, k):
        global _K2H_COMM_STREAM
        from sglang.srt.distributed import tensor_model_parallel_all_reduce

        if _K2H_COMM_STREAM is None:
            _K2H_COMM_STREAM = torch.cuda.Stream()
        comm = _K2H_COMM_STREAM
        main = torch.cuda.current_stream()
        T = x.shape[0]
        step = -(-T // k)
        step = -(-step // 64) * 64
        outs = []
        s = 0
        while s < T:
            e = min(T, s + step)
            o = self._k2h_moe_piece(x[s:e])
            comm.wait_stream(main)
            with torch.cuda.stream(comm):
                o.record_stream(comm)
                r = tensor_model_parallel_all_reduce(o)
            outs.append(r)
            s = e
        main.wait_stream(comm)
        for r in outs:
            r.record_stream(main)
        return torch.cat(outs)


class XllmAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rope_head_dim: int,
        layer_id: int = 0,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        qkv_bias: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        attn_tp_size = get_parallel().attn_tp_size

        self.total_num_heads = num_heads
        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
            quant_config=quant_config,
            parallel_group="attn_tp",
            prefix=add_prefix("qkv_proj", prefix),
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=qkv_bias,
            quant_config=quant_config,
            parallel_group="attn_tp",
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        # Partial RoPE: xLLM/HF stores each head in neox ordering, where the
        # rotary dimensions are not contiguous when rope_head_dim < head_dim.
        # Mirror HF exactly: permute to interleaved, split rope/nope, apply RoPE
        # on the rope slice, then recombine and permute back.
        self.rope_head_dim = rope_head_dim
        self.use_xllm_partial_rope = rope_head_dim < head_dim
        self.rotary_emb = get_rope(
            self.rope_head_dim if self.use_xllm_partial_rope else self.head_dim,
            rotary_dim=rope_head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            is_neox_style=True,
        )
        self.k2h_perm_rope = self.use_xllm_partial_rope and _k2h_perm_rope_ok(
            self.head_dim, rope_head_dim
        )
        if self.k2h_perm_rope:
            self.rotary_emb = get_rope(
                self.head_dim,
                rotary_dim=rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,
                rope_scaling=rope_scaling,
                is_neox_style=True,
            )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

    def _apply_partial_rope(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q_heads = q.reshape(-1, self.num_heads, self.head_dim)
        k_heads = k.reshape(-1, self.num_kv_heads, self.head_dim)

        q_interleaved = permute_to_xllm(q_heads)
        k_interleaved = permute_to_xllm(k_heads)

        nope_dim = self.head_dim - self.rope_head_dim
        q_rope, q_nope = q_interleaved.split([self.rope_head_dim, nope_dim], dim=-1)
        k_rope, k_nope = k_interleaved.split([self.rope_head_dim, nope_dim], dim=-1)

        q_rope_flat = permute_to_hf(q_rope).reshape(
            -1, self.num_heads * self.rope_head_dim
        )
        k_rope_flat = permute_to_hf(k_rope).reshape(
            -1, self.num_kv_heads * self.rope_head_dim
        )
        q_rope_flat, k_rope_flat = self.rotary_emb(positions, q_rope_flat, k_rope_flat)

        q_rope = permute_to_xllm(
            q_rope_flat.reshape(-1, self.num_heads, self.rope_head_dim)
        )
        k_rope = permute_to_xllm(
            k_rope_flat.reshape(-1, self.num_kv_heads, self.rope_head_dim)
        )

        q = permute_to_hf(torch.cat([q_rope, q_nope], dim=-1)).reshape(
            -1, self.num_heads * self.head_dim
        )
        k = permute_to_hf(torch.cat([k_rope, k_nope], dim=-1)).reshape(
            -1, self.num_kv_heads * self.head_dim
        )
        return q, k

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if (
            _K2H_SP_ATTN
            and _k2h_sp_moe()
            and self.qkv_proj.weight.dtype == torch.bfloat16
            and self.o_proj.weight.dtype == torch.bfloat16
        ):
            return self._k2h_sp_attn_forward(positions, hidden_states, forward_batch)
        pq = getattr(self, "_k2h_pre_qkv", None)
        if pq is not None:
            self._k2h_pre_qkv = None
            if pq.shape[0] == hidden_states.shape[0]:
                q, k, v = pq.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                attn_output = self.attn(q, k, v, forward_batch, save_kv_cache=False)
                output, _ = self.o_proj(attn_output)
                return output
        qp = self.qkv_proj
        if (
            getattr(qp, "k2h_fp8_skinny", False)
            and isinstance(hidden_states, torch.Tensor)
            and 0 < hidden_states.shape[0]
            and getattr(qp, "bias", None) is None
            and (getattr(self, "k2h_perm_rope", False) or not self.use_xllm_partial_rope)
            and forward_batch.forward_mode.is_decode()
        ):
            from sglang.srt.models.k2h_fp8_skinny import (
                fp8_skinny_eligible,
                fp8_skinny_qkv_rope_kv,
                skinny_scale,
            )

            kb, vb = self._k2h_kv_bufs()
            if kb is not None and fp8_skinny_eligible(qp, hidden_states):
                # fp8 qkv GEMM whose split-K reduce applies rope and stores K/V
                qkv = fp8_skinny_qkv_rope_kv(
                    hidden_states, qp.weight, skinny_scale(qp), positions,
                    self.rotary_emb.cos_sin_cache_as(hidden_states.dtype),
                    forward_batch.out_cache_loc, kb, vb, self.num_heads, self.num_kv_heads,
                    self.head_dim, self.rotary_emb.rotary_dim,
                    shuffled=getattr(qp, "aiter_bpreshuffled", False),
                )
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                attn_output = self.attn(q, k, v, forward_batch, save_kv_cache=False)
                return _k2h_row_linear(self.o_proj, attn_output)
        if (
            _K2H_QKV_ROPE
            and getattr(self, "k2h_perm_rope", False)
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dtype == torch.bfloat16
            and 0 < hidden_states.shape[0] <= max(2, _K2H_DEC_QKV_MAXM)
            and self.qkv_proj.weight.dtype == torch.bfloat16
            and getattr(self.qkv_proj, "bias", None) is None
            and forward_batch.forward_mode.is_decode()
        ):
            kb, vb = self._k2h_kv_bufs()
            if kb is not None:
                from sglang.srt.models.k2h_qkv_rope import qkv_rope_store

                M = hidden_states.shape[0]
                if M > 2:
                    from sglang.srt.models.k2h_dec_m import qkv_rope_store_m as qkv_rope_store
                qkv = qkv_rope_store(
                    hidden_states.contiguous(), self.qkv_proj.weight, positions,
                    self.rotary_emb.cos_sin_cache_as(hidden_states.dtype),
                    forward_batch.out_cache_loc, kb, vb, self.num_heads,
                    self.num_kv_heads, self.head_dim, self.rotary_emb.rotary_dim,
                    bk=(2048 if M <= 4 else 512), warps=4, hc=1,
                )
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                attn_output = self.attn(q, k, v, forward_batch, save_kv_cache=False)
                output, _ = self.o_proj(attn_output)
                return output
        if (
            _K2H_SKQ_MAXM
            and isinstance(hidden_states, torch.Tensor)
            and hidden_states.dtype == torch.bfloat16
            and _K2H_DEC_QKV_MAXM < hidden_states.shape[0] <= _K2H_SKQ_MAXM
            and self.qkv_proj.weight.dtype == torch.bfloat16
            and getattr(self.qkv_proj, "bias", None) is None
            and forward_batch.forward_mode.is_decode()
        ):
            from sglang.srt.models.k2h_skinny import skinny_linear, skinny_qkv_rope_kv

            kb, vb = (
                self._k2h_kv_bufs()
                if _K2H_ROPE_KV and getattr(self, "k2h_perm_rope", False)
                else (None, None)
            )
            if kb is not None:
                # split-K GEMM whose reduce also applies rope and stores K/V
                qkv = skinny_qkv_rope_kv(
                    hidden_states.contiguous(), self.qkv_proj.weight, positions,
                    self.rotary_emb.cos_sin_cache_as(hidden_states.dtype),
                    forward_batch.out_cache_loc, kb, vb, self.num_heads, self.num_kv_heads,
                    self.head_dim, self.rotary_emb.rotary_dim, **_K2H_SKQ_CFG,
                )
                q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
                attn_output = self.attn(q, k, v, forward_batch, save_kv_cache=False)
                output, _ = self.o_proj(attn_output)
                return output
            # small-M split-K GEMM (hipBLASLt picks an under-parallel tile at M 5..32)
            qkv = skinny_linear(hidden_states.contiguous(), self.qkv_proj.weight, **_K2H_SKQ_CFG)
        else:
            qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if (
            _K2H_ROPE_KV
            and getattr(self, "k2h_perm_rope", False)
            and forward_batch.forward_mode.is_decode()
        ):
            kb, vb = self._k2h_kv_bufs()
            if kb is not None:
                from sglang.srt.models.k2h_rope_kv import rope_and_store_kv

                rope_and_store_kv(
                    positions, q, k, v, self.rotary_emb.cos_sin_cache_as(q.dtype),
                    forward_batch.out_cache_loc, kb, vb, self.num_heads,
                    self.num_kv_heads, self.head_dim, self.rotary_emb.rotary_dim,
                )
                attn_output = self.attn(q, k, v, forward_batch, save_kv_cache=False)
                output, _ = self.o_proj(attn_output)
                return output

        if self.use_xllm_partial_rope and not self.k2h_perm_rope:
            q, k = self._apply_partial_rope(positions, q, k)
        else:
            q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v, forward_batch)
        output, _ = self.o_proj(attn_output)
        return output

    def _k2h_full_w(self):
        w = getattr(self, "_k2h_attn_full", None)
        if w is None:
            from sglang.srt.distributed import get_tp_group

            g = get_tp_group()
            wqkv = g.all_gather(self.qkv_proj.weight.contiguous(), dim=0).contiguous()
            wo = g.all_gather(self.o_proj.weight.contiguous(), dim=-1).contiguous()
            w = self._k2h_attn_full = (wqkv, wo)
        return w

    def _k2h_sp_attn_forward(self, positions, x_s, forward_batch):
        import torch.distributed as dist

        from sglang.srt.distributed import get_tp_group
        from sglang.srt.layers import layernorm_sp as SP

        g = get_tp_group()
        tp = g.world_size
        T = SP.sp_num_tokens()
        wqkv, wo = self._k2h_full_w()
        ts = x_s.shape[0]
        cw = self.q_size + 2 * self.kv_size
        qkv_s = F.linear(x_s, wqkv)
        send = qkv_s.view(ts, tp, cw).transpose(0, 1).contiguous()
        recv = torch.empty_like(send)
        dist.all_to_all_single(recv, send, group=g.device_group)
        qkv = recv.view(tp * ts, cw)[:T]
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        if self.use_xllm_partial_rope and not self.k2h_perm_rope:
            q, k = self._apply_partial_rope(positions, q, k)
        else:
            q, k = self.rotary_emb(positions, q, k)
        ao = self.attn(q, k, v, forward_batch)
        hw = ao.shape[1]
        aop = ao.new_zeros((tp * ts, hw))
        aop[:T] = ao
        recv2 = torch.empty_like(aop)
        dist.all_to_all_single(recv2, aop, group=g.device_group)
        o_in = recv2.view(tp, ts, hw).transpose(0, 1).reshape(ts, tp * hw)
        return F.linear(o_in, wo)

    def _k2h_kv_bufs(self):
        from sglang.srt.model_executor.forward_context import get_kv_layers

        kv = get_kv_layers().read(self.attn.layer_id)
        kb, vb = kv.key(), kv.value()
        ok = (
            kb.dtype == torch.bfloat16
            and vb.dtype == torch.bfloat16
            and kb.dim() == 3
            and kb.shape[1:] == (self.num_kv_heads, self.head_dim)
            and vb.shape == kb.shape
            and kb.is_contiguous()
            and vb.is_contiguous()
            and getattr(self.attn, "k_scale", None) is None
            and self.rotary_emb.is_neox_style
            and hasattr(self.rotary_emb, "cos_sin_cache_as")
        )
        return (kb, vb) if ok else (None, None)


class _XllmMoVAAttentionBase(nn.Module):
    """Shared gated-GQA path for dense and routed-value MoVA layers."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ) -> None:
        super().__init__()
        if quant_config is not None:
            raise ValueError(
                "K2 Horizon MoVA supports unquantized bf16/fp16 weights only"
            )

        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        self.head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        self.rope_head_dim = getattr(config, "rope_head_dim", self.head_dim)
        self.apply_attn_gate = getattr(config, "apply_attn_gate", False)
        self.attn_gate_func = getattr(config, "attn_gate_func", "silu")
        self.scaling = self.head_dim**-0.5

        self.tp_rank = get_parallel().attn_tp_rank
        self.tp_size = get_parallel().attn_tp_size
        if self.total_num_heads % self.tp_size:
            raise ValueError(
                f"Attention heads {self.total_num_heads} are not divisible by TP={self.tp_size}"
            )
        if self.total_num_kv_heads % self.tp_size:
            raise ValueError(
                "K2 Horizon MoVA requires TP <= KV heads and KV heads divisible by TP; "
                f"got TP={self.tp_size}, KV heads={self.total_num_kv_heads}"
            )
        self.num_heads = self.total_num_heads // self.tp_size
        self.num_kv_heads = self.total_num_kv_heads // self.tp_size
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim

        # Keep the public correctness path as ordinary checkpoint-shaped
        # projections. Packing Q/K/gate is a performance optimization and is
        # deliberately outside the initial K2 Horizon integration.
        self.q_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            quant_config=None,
            parallel_group="attn_tp",
            prefix=add_prefix("q_proj", prefix),
        )
        self.k_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            quant_config=None,
            parallel_group="attn_tp",
            prefix=add_prefix("k_proj", prefix),
        )
        self.gate_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            quant_config=None,
            parallel_group="attn_tp",
            prefix=add_prefix("gate_proj", prefix),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=None,
            parallel_group="attn_tp",
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.rope_head_dim,
            max_position=getattr(config, "max_position_embeddings", 8192),
            base=getattr(config, "rope_theta", 10000),
            rope_scaling=getattr(config, "rope_scaling", None),
            is_neox_style=True,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            quant_config=None,
            prefix=add_prefix("attn", prefix),
        )

    def _project_value(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _activate_gate(self, gate: torch.Tensor) -> torch.Tensor:
        if self.attn_gate_func == "silu":
            return F.silu(gate)
        if self.attn_gate_func == "softplus":
            return F.softplus(gate, beta=math.log(2))
        raise ValueError(
            f"Unsupported xLLM attention gate function: {self.attn_gate_func}"
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        q, _ = self.q_proj(hidden_states)
        k, _ = self.k_proj(hidden_states)
        gate, _ = self.gate_proj(hidden_states)
        value = self._project_value(hidden_states)
        q, k = self.rotary_emb(positions, q, k)
        attn_output = self.attn(q, k, value, forward_batch)
        if self.apply_attn_gate:
            attn_output = attn_output * self._activate_gate(gate)
        output, _ = self.o_proj(attn_output)
        return output


class XllmGatedAttention(_XllmMoVAAttentionBase):
    """Dense GQA used by the prefix layers of a MoVA checkpoint."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, layer_id, quant_config, prefix)
        self.v_proj = ColumnParallelLinear(
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            bias=False,
            quant_config=None,
            parallel_group="attn_tp",
            prefix=add_prefix("v_proj", prefix),
        )

    def _project_value(self, hidden_states: torch.Tensor) -> torch.Tensor:
        value, _ = self.v_proj(hidden_states)
        return value


class XllmMoVAAttention(_XllmMoVAAttentionBase):
    """Sparse MoVA attention with output-sharded routed value experts."""

    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, layer_id, quant_config, prefix)
        self.num_values = config.num_values
        self.num_values_per_tok = config.num_values_per_tok
        self.router_score_func = getattr(config, "router_score_func", "sigmoid")
        self.router_scaling_factor = getattr(config, "router_scaling_factor", 1.0)
        self.renormalize = getattr(config, "norm_topk_prob", True)
        self.source_router_gemm_partitions = _get_xllm_source_router_gemm_partitions(
            config
        )
        self.v_router = ReplicatedLinear(
            config.hidden_size,
            self.num_values,
            bias=False,
            quant_config=None,
            prefix=add_prefix("v_router", prefix),
        )
        if getattr(config, "moe_gate_bias", False):
            # SGLang's fused sigmoid top-k requires correction bias in fp32.
            # It remains a loadable parameter for Miles weight updates, but is
            # never included in the router logits matmul.
            self.v_router.bias = nn.Parameter(
                torch.empty(self.num_values, dtype=torch.float32),
                requires_grad=False,
            )
        self.v_experts = RoutedValueExperts(
            self.num_values,
            config.hidden_size,
            self.total_num_kv_heads * self.head_dim,
            parallel_group="attn_tp",
        )

    def _project_value(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Router bias is deliberately omitted from the logits matmul. It only
        # changes route selection inside ``mova_router_topk``.
        router_logits = _xllm_router_gemm(
            hidden_states,
            self.v_router.weight,
            self.source_router_gemm_partitions,
        ).float()
        routing_weights, selected_values = mova_router_topk(
            router_logits,
            self.v_router.bias,
            score_func=self.router_score_func,
            top_k=self.num_values_per_tok,
            scaling_factor=self.router_scaling_factor,
            renormalize=self.renormalize,
        )
        return self.v_experts(hidden_states, routing_weights, selected_values)


_K2H_SP_SPLIT = 1
_K2H_SP_SPLIT_MIN = 16384
_K2H_SP_PADMASK = False


_K2H_PM_LOG = []


def _k2h_sp_padmask(x_s):
    x_s = x_s.contiguous()
    if not _K2H_SP_PADMASK or not torch.cuda.is_current_stream_capturing():
        return x_s
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch

    fb = get_forward_batch()
    n = getattr(fb, "num_token_non_padded", None) if fb is not None else None
    if not _K2H_PM_LOG:
        _K2H_PM_LOG.append(1)
        print(f"[k2h] sp padmask n={None if n is None else (n.shape, n.dtype)} "
              f"sharded={getattr(fb, 'attn_tp_sequence_sharded', None)} ts={x_s.shape[0]}", flush=True)
    if n is None:
        return x_s
    ts = x_s.shape[0]
    r = get_tp_group().rank_in_group
    idx = torch.arange(r * ts, (r + 1) * ts, device=x_s.device, dtype=torch.int32)
    return x_s * (idx < n).to(x_s.dtype).unsqueeze(1)


def _k2h_sp_moe():
    from sglang.srt.runtime_context import get_forward

    return bool(get_forward().sp_active)


class XllmDecoderLayer(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        qkv_bias = getattr(config, "attention_bias", False)
        head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        rope_head_dim = getattr(config, "rope_head_dim", head_dim)

        self.layer_id = layer_id

        self.is_layer_sparse = self._is_layer_sparse(config, layer_id)

        is_mova_config = getattr(config, "num_values", 0) > 0
        is_mova_attention = is_mova_config and layer_id >= config.num_dense_layers
        if is_mova_attention:
            self.self_attn = XllmMoVAAttention(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )
        elif is_mova_config:
            self.self_attn = XllmGatedAttention(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )
        else:
            self.self_attn = XllmAttention(
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                head_dim=head_dim,
                rope_head_dim=rope_head_dim,
                layer_id=layer_id,
                rope_theta=rope_theta,
                rope_scaling=rope_scaling,
                max_position_embeddings=max_position_embeddings,
                qkv_bias=qkv_bias,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )

        if self.is_layer_sparse:
            self.mlp = XllmSparseMoeBlock(
                layer_id=layer_id,
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        else:
            mlp_parallel_group = "replicated" if is_dense_ffn_fully_dp() else "tp"
            self.mlp = XllmMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
                parallel_group=mlp_parallel_group,
                reduce_results=False,
            )

        self.input_layernorm = _make_norm(config)
        self.post_attention_layernorm = _make_norm(config)
        attn, ffn = self.stage_facts(config, layer_id)
        self.attn_boundary, self.ffn_boundary = append_stages(
            (attn, self.input_layernorm),
            (ffn, self.post_attention_layernorm),
        )

    @classmethod
    def stage_facts(cls, config: PretrainedConfig, layer_id: int):
        """The stages the layer at ``layer_id`` declares, in order: the model's
        shared declaration function, which the layer declares with too (see
        make_layers)."""
        return (
            declare_attn(),
            declare_ffn(
                sparse=cls._is_layer_sparse(config, layer_id),
                next_layer_sparse=cls._is_next_layer_sparse(config, layer_id),
            ),
        )

    @staticmethod
    def _is_layer_sparse(config: PretrainedConfig, layer_id: int) -> bool:
        # Determine if this layer is sparse (MoE) or dense
        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        decoder_sparse_step = getattr(config, "decoder_sparse_step", 1)
        if (layer_id not in mlp_only_layers) and (
            config.num_experts > 0 and (layer_id + 1) % decoder_sparse_step == 0
        ):
            return True
        else:
            return False

    @staticmethod
    def _is_next_layer_sparse(config: PretrainedConfig, layer_id: int) -> bool:
        # Check neighbors for scatter modes
        mlp_only_layers = getattr(config, "mlp_only_layers", [])
        decoder_sparse_step = getattr(config, "decoder_sparse_step", 1)
        lid = layer_id + 1
        if lid < 0 or lid >= config.num_hidden_layers:
            return False
        return (lid not in mlp_only_layers) and (
            config.num_experts > 0 and (lid + 1) % decoder_sparse_step == 0
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if _K2H_NORM_ROUTER and not hasattr(self, "_k2h_nr"):
            self._k2h_install_norm_router()
        if _K2H_NORM_QKV:
            if not hasattr(self, "_k2h_nq"):
                self._k2h_install_norm_qkv()
            self.self_attn._k2h_ctx = (positions, forward_batch)
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)

        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)

        if isinstance(self.mlp, XllmMLP):
            hidden_states = self.mlp(hidden_states)
        elif _k2h_sp_moe():
            from sglang.srt.layers import layernorm_sp

            if _K2H_SP_MOE2:
                hidden_states = self.mlp._k2h_sp_forward(hidden_states)
            else:
                hidden_states = layernorm_sp.run_replicated_token_rows(
                    hidden_states,
                    lambda full: self.mlp(full, forward_batch),
                    output_is_tp_partial=True,
                )
        else:
            hidden_states = self.mlp(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.finish(hidden_states, forward_batch)

        return hidden_states


def _k2h_install_norm_router_impl(layer):
    layer._k2h_nr = True
    mlp = layer.mlp
    norm = layer.post_attention_layernorm
    if not isinstance(mlp, XllmSparseMoeBlock) or type(norm) is not RMSNorm:
        return
    if mlp.gate.bias is None or mlp.gate.weight.dtype != torch.bfloat16:
        return
    if getattr(mlp.gate, "source_router_gemm_partitions", None) is not None:
        return
    from sglang.srt.models.k2h_norm_router import addnorm_router

    orig = norm.forward

    def fwd(*args, **kw):
        mlp._k2h_pre_logits = None
        mlp._k2h_pre_xq = None
        if (
            len(args) in (2, 3)
            and all(v is None for v in kw.values())
            and (len(args) == 2 or args[2] is None)
        ):
            x, residual = args[0], args[1]
            if (
                isinstance(x, torch.Tensor)
                and isinstance(residual, torch.Tensor)
                and x.dim() == 2
                and 0 < x.shape[0] <= max(2, _K2H_DEC_NR_MAXM, _K2H_NRQ_MAXM)
                and x.shape == residual.shape
                and x.dtype == torch.bfloat16
                and residual.dtype == torch.bfloat16
                and x.shape[1] % 2048 == 0
            ):
                if x.shape[0] > max(2, _K2H_DEC_NR_MAXM):
                    if not (x.shape[0] <= _K2H_DEC_EG_MAXM and mlp._k2h_decode_ok()):
                        return orig(*args, **kw)
                    from sglang.srt.models.k2h_fast_router import addnorm_router_q

                    # add + RMSNorm + router GEMV + fp8 quant of the normed rows, one launch
                    out, rout, logits, xq, sx = addnorm_router_q(
                        x.contiguous(), residual.contiguous(), norm.weight.data,
                        norm.variance_epsilon, mlp.gate.weight,
                    )
                    mlp._k2h_pre_logits = logits
                    mlp._k2h_pre_xq = (xq, sx)
                    return out, rout
                if x.shape[0] <= 2:
                    out, rout, logits = addnorm_router(
                        x.contiguous(), residual.contiguous(), norm.weight.data,
                        norm.variance_epsilon, mlp.gate.weight,
                        block_e=1, bk=2048, warps=4,
                    )
                else:
                    from sglang.srt.models.k2h_dec_m import addnorm_router_m

                    out, rout, logits = addnorm_router_m(
                        x.contiguous(), residual.contiguous(), norm.weight.data,
                        norm.variance_epsilon, mlp.gate.weight, bk=2048, warps=4,
                    )
                mlp._k2h_pre_logits = logits
                return out, rout
        return orig(*args, **kw)

    norm.forward = fwd


XllmDecoderLayer._k2h_install_norm_router = _k2h_install_norm_router_impl


def _k2h_install_norm_qkv_impl(layer):
    layer._k2h_nq = True
    attn = layer.self_attn
    norm = layer.input_layernorm
    if type(norm) is not RMSNorm or not getattr(attn, "k2h_perm_rope", False):
        return
    if attn.qkv_proj.weight.dtype != torch.bfloat16 or getattr(attn.qkv_proj, "bias", None) is not None:
        return
    from sglang.srt.models.k2h_qkv_rope import qkv_rope_store

    orig = norm.forward

    def fwd(*args, **kw):
        attn._k2h_pre_qkv = None
        ctx = getattr(attn, "_k2h_ctx", None)
        attn._k2h_ctx = None
        if (
            ctx is not None
            and len(args) in (2, 3)
            and all(v is None for v in kw.values())
            and (len(args) == 2 or args[2] is None)
        ):
            x, residual = args[0], args[1]
            positions, fb = ctx
            if (
                isinstance(x, torch.Tensor)
                and isinstance(residual, torch.Tensor)
                and x.dim() == 2
                and 0 < x.shape[0] <= max(2, _K2H_DEC_QKV_MAXM)
                and x.shape == residual.shape
                and x.dtype == torch.bfloat16
                and residual.dtype == torch.bfloat16
                and x.shape[1] % 2048 == 0
                and positions.shape[0] == x.shape[0]
                and fb.forward_mode.is_decode()
            ):
                kb, vb = attn._k2h_kv_bufs()
                if kb is not None:
                    M = x.shape[0]
                    if M > 2:
                        from sglang.srt.models.k2h_dec_m import qkv_rope_store_m

                        qkv, nout, rout = qkv_rope_store_m(
                            x.contiguous(), attn.qkv_proj.weight, positions,
                            attn.rotary_emb.cos_sin_cache_as(x.dtype), fb.out_cache_loc, kb, vb,
                            attn.num_heads, attn.num_kv_heads, attn.head_dim,
                            attn.rotary_emb.rotary_dim, bk=(2048 if M <= 4 else 512), warps=4,
                            residual=residual.contiguous(), gamma=norm.weight.data,
                            eps=norm.variance_epsilon,
                        )
                        attn._k2h_pre_qkv = qkv
                        return nout, rout
                    qkv, nout, rout = qkv_rope_store(
                        x.contiguous(), attn.qkv_proj.weight, positions,
                        attn.rotary_emb.cos_sin_cache_as(x.dtype), fb.out_cache_loc, kb, vb,
                        attn.num_heads, attn.num_kv_heads, attn.head_dim,
                        attn.rotary_emb.rotary_dim, bk=2048,
                        warps=4, hc=1,
                        residual=residual.contiguous(), gamma=norm.weight.data,
                        eps=norm.variance_epsilon, fold=_K2H_NORM_QKV_FOLD or M == 2,
                    )
                    attn._k2h_pre_qkv = qkv
                    return nout, rout
        return orig(*args, **kw)

    norm.forward = fwd


XllmDecoderLayer._k2h_install_norm_qkv = _k2h_install_norm_qkv_impl


class XllmModel(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config

        self.vocab_size = config.vocab_size
        self.pp_group = get_parallel().pp_group

        if self.pp_group.is_first_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                use_attn_tp_group=is_dp_attention_enabled(),
                prefix=add_prefix("embed_tokens", prefix),
            )
        else:
            self.embed_tokens = PPMissingLayer()

        self.layers, self.start_layer, self.end_layer = make_pp_layers(
            config.num_hidden_layers,
            lambda idx, prefix: XllmDecoderLayer(
                layer_id=idx,
                config=config,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
            stage_facts=partial(XllmDecoderLayer.stage_facts, config),
        )
        if self.pp_group.is_last_rank:
            self.norm = _make_norm(config)
        else:
            self.norm = PPMissingLayer(return_tuple=True)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[torch.Tensor, PPProxyTensors]:
        if _K2H:
            from sglang.srt.models import k2h_mb_prefill, k2h_sp_prefill

            # long dense TP prefill without cached prefix: token-split attention
            out = k2h_sp_prefill.try_forward(
                self, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
            if out is not None:
                return out
            # otherwise overlap each half's all-reduce with the other half
            out = k2h_mb_prefill.try_forward(
                self, input_ids, positions, forward_batch, input_embeds, pp_proxy_tensors
            )
            if out is not None:
                return out
        if self.pp_group.is_first_rank:
            if input_embeds is None:
                hidden_states = self.embed_tokens(input_ids)
            else:
                hidden_states = input_embeds
            residual_batch.start(forward_batch)
        else:
            assert pp_proxy_tensors is not None
            hidden_states = self.layers[self.start_layer].attn_boundary.from_pp(
                pp_proxy_tensors, forward_batch
            )

        for i in range(self.start_layer, self.end_layer):
            ctx = (
                nullcontext()
                if check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
                else get_global_expert_distribution_recorder().with_current_layer(i)
            )
            with ctx:
                layer = self.layers[i]
                hidden_states = layer(positions, hidden_states, forward_batch)

        if not self.pp_group.is_last_rank:
            return residual_batch.to_pp(hidden_states, forward_batch)
        else:
            hidden_states = residual_batch.final_norm(
                hidden_states, forward_batch, self.norm, skip_empty=True
            )

        return hidden_states


class XllmForCausalLM(nn.Module):
    fall_back_to_pt_during_load = False

    # Quantized checkpoints store these projections separately. This mapping
    # lets quantization configs resolve fused runtime modules and their ignore
    # lists consistently.
    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_parallel().pp_group
        self.config = config
        self.quant_config = quant_config
        _validate_mova_config(config, quant_config)
        self.model = XllmModel(
            config,
            quant_config,
            prefix=add_prefix("model", prefix),
        )
        if self.pp_group.is_last_rank:
            if self.pp_group.world_size == 1 and config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                    use_attn_tp_group=get_parallel().enable_dp_lm_head,
                )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config)
        # Value experts are shards of one attention-TP parameter, not FFN/EP
        # experts. ParameterMapper therefore stages all 64 canonical HF shards
        # before writing the persistent packed tensor during live updates.
        self.stacked_params_mapping = _xllm_stacked_params_mapping(config)
        self.expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=self.config.num_experts,
        )

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )
        if self.pp_group.is_last_rank:
            logits_output = self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch
            )
            return logits_output
        else:
            return hidden_states

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        stacked_params_mapping = self.stacked_params_mapping
        expert_params_mapping = self.expert_params_mapping
        strict_checkpoint = getattr(self.config, "model_type", None) in (
            "xllm",
            "k2_horizon",
        )

        def is_pipeline_missing_weight(name: str) -> bool:
            if not strict_checkpoint:
                return False
            pp_group = getattr(self, "pp_group", None)
            if pp_group is None:
                return False
            return (
                name == "model.embed_tokens.weight" and not pp_group.is_first_rank
            ) or (
                name in ("model.norm.weight", "lm_head.weight")
                and not pp_group.is_last_rank
            )

        params_dict = dict(self.named_parameters(remove_duplicate=False))
        _hd = getattr(self.config, "head_dim", None)
        _perm = _hd is not None and _k2h_perm_rope_ok(
            _hd, getattr(self.config, "rope_head_dim", _hd)
        )
        for name, loaded_weight in weights:
            checkpoint_name = name
            if (
                _perm
                and (
                    name.endswith(".self_attn.q_proj.weight")
                    or name.endswith(".self_attn.k_proj.weight")
                )
                and name.replace(".q_proj.", ".qkv_proj.").replace(
                    ".k_proj.", ".qkv_proj."
                )
                in params_dict
            ):
                loaded_weight = _k2h_perm_qk_rows(loaded_weight, _hd)
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue
            if "rotary_emb.inv_freq" in name:
                continue
            if name == "model.embed_tokens.weight" and self.config.tie_word_embeddings:
                # With PP>1, the final stage has no embedding table to alias,
                # so initialize its separate head from the checkpoint embedding.
                if self.pp_group.is_last_rank and "lm_head.weight" in params_dict:
                    param = params_dict["lm_head.weight"]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
            if name == "lm_head.weight" and self.config.tie_word_embeddings:
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if weight_name in (".gate_proj", ".up_proj") and ".mlp." not in name:
                    continue
                # Skip experts (handled below in expert_params_mapping)
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                if name.endswith(".bias") and name not in params_dict:
                    if strict_checkpoint:
                        raise RuntimeError(
                            "xLLM-family checkpoint weight did not resolve to "
                            "a native model parameter: "
                            f"checkpoint={checkpoint_name!r}, mapped={name!r}"
                        )
                    continue
                if name not in params_dict:
                    if strict_checkpoint:
                        raise RuntimeError(
                            "xLLM-family checkpoint weight did not resolve to "
                            "a native model parameter: "
                            f"checkpoint={checkpoint_name!r}, mapped={name!r}"
                        )
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue
                    name = name.replace(weight_name, param_name)
                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    if is_pipeline_missing_weight(name):
                        continue
                    if name.endswith(".bias") and name not in params_dict:
                        if strict_checkpoint:
                            raise RuntimeError(
                                "xLLM-family checkpoint weight did not resolve "
                                "to a native model parameter: "
                                f"checkpoint={checkpoint_name!r}, mapped={name!r}"
                            )
                        continue
                    if name not in params_dict:
                        if strict_checkpoint:
                            raise RuntimeError(
                                "xLLM-family checkpoint weight did not resolve "
                                "to a native model parameter: "
                                f"checkpoint={checkpoint_name!r}, mapped={name!r}"
                            )
                        continue

                    param = params_dict[name]
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        if getattr(config, "num_experts", 0) <= 0:
            return None
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )


class K2HorizonForCausalLM(XllmForCausalLM):
    """Load canonical K2Horizon HF checkpoints through the native xLLM path."""

    def __init__(
        self,
        config: PretrainedConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        _normalize_k2_horizon_config(config)
        if _K2H:
            _k2h_enable_global_paths()
        super().__init__(config, quant_config=quant_config, prefix=prefix)


def _k2h_enable_global_paths():
    """Turn on the K2-Horizon specific paths that live outside this file."""
    try:
        import aiter

        # Force the CK 2-stage block-fp8 MoE; the asm 1-stage kernel is ~2x
        # slower at prefill sizes for this model's shapes.
        aiter.fmoe_fp8_blockscale_g1u1_has_kernel = lambda *a, **k: 0
    except Exception:
        pass
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.layers.attention import aiter_backend

    # Varlen prefill attention (no per-request padding).
    aiter_backend.K2H_VARLEN_PREFILL = True
    # The fused all-gather + matmul path is slower than the unfused one here.
    layernorm_sp.SP_FUSED_MATMUL = False


EntryClass = [XllmForCausalLM, K2HorizonForCausalLM]


def _k2h_fold_router_scale(model):
    # out = sum_j (w_j * f) * W2_j(act_j) == sum_j w_j * (f * W2_j)(act_j): fold the
    # router scaling factor f into the fp32 block scales of w2 once at load time.
    n = 0
    for m in model.modules():
        if not isinstance(m, XllmSparseMoeBlock) or m.router_scaling_factor == 1.0:
            continue
        sc = getattr(m.experts, "w2_weight_scale", None)
        if (
            sc is None
            or sc.dtype != torch.float32
            or getattr(m, "_k2h_scale_folded", False)
            or get_moe_a2a_backend().is_deepep()
            or get_moe_a2a_backend().is_mori()
        ):
            continue
        sc.data.mul_(m.router_scaling_factor)
        m._k2h_scale_folded = True
        n += 1
    return n


_K2H_EXP_COUNT = os.environ.get("K2H_EXP_COUNT", "")
_K2H_EXP_CNT = {}


def _k2h_count_experts(moe, ids):
    import torch.distributed as dist

    if dist.get_rank() != 0 or torch.cuda.is_current_stream_capturing():
        return
    c = _K2H_EXP_CNT.get(moe.layer_id)
    if c is None:
        c = _K2H_EXP_CNT[moe.layer_id] = torch.zeros(
            moe.gate.weight.shape[0], dtype=torch.int64, device=ids.device
        )
    c += torch.bincount(ids.flatten().long(), minlength=c.numel())
    if moe.layer_id == min(_K2H_EXP_CNT):
        os.makedirs(_K2H_EXP_COUNT, exist_ok=True)
        torch.save({k: v.cpu() for k, v in _K2H_EXP_CNT.items()},
                   os.path.join(_K2H_EXP_COUNT, "counts.pt"))


def _k2h_apply_expert_perm(model, path):
    import torch.distributed as dist

    perm = torch.load(path)
    moes = [m for m in model.modules() if isinstance(m, XllmSparseMoeBlock)]
    if not moes:
        return 0
    ex0 = moes[0].experts
    ep, tp = int(ex0.moe_ep_rank), int(getattr(ex0, "moe_tp_rank", 0))
    ws = dist.get_world_size()
    info = torch.tensor([ep, tp], dtype=torch.int64, device="cuda")
    allinfo = [torch.empty_like(info) for _ in range(ws)]
    dist.all_gather(allinfo, info)
    allinfo = [tuple(x.tolist()) for x in allinfo]
    tps = sorted({t for _, t in allinfo})
    groups = {}
    for t in tps:
        ranks = sorted((e, r) for r, (e, tt) in enumerate(allinfo) if tt == t)
        assert [e for e, _ in ranks] == list(range(len(ranks))), allinfo
        groups[t] = dist.new_group([r for _, r in ranks])
    g = groups[tp]
    n = 0
    for m in moes:
        inv = perm.get(m.layer_id)
        if inv is None:
            continue
        inv = torch.as_tensor(inv, dtype=torch.long)
        E = m.gate.weight.shape[0]
        assert sorted(inv.tolist()) == list(range(E))
        invd = inv.to(m.gate.weight.device)
        m.gate.weight.data.copy_(m.gate.weight.data[invd].clone())
        if m.gate.bias is not None:
            m.gate.bias.data.copy_(m.gate.bias.data[invd].clone())
        ex = m.experts
        EL = ex.w13_weight.shape[0]
        mine = invd[ep * EL:(ep + 1) * EL]
        for name, p in list(ex.named_parameters(recurse=False)):
            if p.dim() == 0 or p.shape[0] != EL:
                continue
            src = p.data.contiguous()
            raw = src.view(torch.uint8) if src.element_size() == 1 else src
            out = torch.empty((E,) + tuple(raw.shape[1:]),
                              dtype=raw.dtype, device=raw.device)
            dist.all_gather_into_tensor(out, raw, group=g)
            sel = out[mine].clone()
            del out
            p.data.copy_(sel.view(p.dtype) if src.element_size() == 1 else sel)
            del sel
        n += 1
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return n


def _k2h_prebuild_sp(model):
    n = 0
    for m in model.modules():
        if isinstance(m, XllmSparseMoeBlock):
            d = getattr(m.experts, "dispatcher", None)
            if (
                d is not None
                and getattr(d, "local_expert_mapping", "x") is None
                and getattr(d, "moe_ep_size", 1) > 1
                and not getattr(d, "skip_local_expert_mapping", False)
            ):
                dev = torch.device("cuda", torch.cuda.current_device())
                mp = torch.full((d.num_experts,), -1, dtype=torch.int32, device=dev)
                nl = d.num_local_routed_experts
                mp[d.moe_ep_rank * nl:(d.moe_ep_rank + 1) * nl] = torch.arange(nl, dtype=torch.int32, device=dev)
                if d.num_local_shared_experts > 0:
                    mp[-d.num_local_shared_experts:] = torch.arange(
                        nl, nl + d.num_local_shared_experts, dtype=torch.int32, device=dev)
                d.local_expert_mapping = mp
                if getattr(d, "use_aiter_moe_runner", False):
                    d.expert_mask_gpu = ((mp >= 0) & (mp < d.num_local_experts)).to(torch.int32)
                n += 1
        if _K2H_SP_MOE2 and isinstance(m, XllmSparseMoeBlock):
            m._k2h_shared_full()
            n += 1
        if (
            _K2H_SP_ATTN
            and isinstance(m, XllmAttention)
            and m.qkv_proj.weight.dtype == torch.bfloat16
            and m.o_proj.weight.dtype == torch.bfloat16
        ):
            m._k2h_full_w()
            n += 1
    if n:
        torch.cuda.synchronize()
        print(f"[k2h] prebuilt {n} SP full-weight caches", flush=True)


def _k2h_mark_fp8_skinny(model):
    """Route small-M dense block-fp8 linears to the bf16-activation skinny kernel."""
    n = 0
    # With grouped norms, o_proj/down_proj outputs feed only the next XllmGroupRMSNorm,
    # which can take over their split-K reduce, and for hidden <= 4096 also the
    # all-reduce (7B TP4/TP8 ITL 1.98 -> 1.78 / 1.81 -> 1.66 ms). Measured slower: hidden
    # 5120 at TP4/TP8, and bf16 3.7B beyond TP2.
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    attn_tp = get_parallel().attn_tp_size
    gu = getattr(model.model.layers[0].mlp, "gate_up_proj", None)
    fp8_dense = gu is not None and gu.weight.dtype == torch.float8_e4m3fn
    fuse_ar = (
        attn_tp == tp.world_size > 1
        and model.config.hidden_size <= 4096
        and (tp.world_size == 2 or fp8_dense)
    )
    # bf16 3.7B TP2 64:1024: 496.2 tok/s with 8 splits, 488.2 with 16
    defer_cap = 16 if attn_tp == 1 or fp8_dense else 8
    defer_ok = (attn_tp == 1 or fuse_ar) and all(
        isinstance(l.input_layernorm, XllmGroupRMSNorm)
        and isinstance(l.post_attention_layernorm, XllmGroupRMSNorm)
        and isinstance(l.mlp, XllmMLP)
        for l in model.model.layers
    ) and isinstance(getattr(model.model, "norm", None), XllmGroupRMSNorm)
    dense = not (getattr(model.config, "num_experts", 0) or 0) > 0
    for name, m in model.named_modules():
        w = getattr(m, "weight", None)
        fp8_ok = (
            isinstance(w, torch.Tensor) and w.dim() == 2 and w.dtype == torch.float8_e4m3fn
            and getattr(m, "weight_block_size", None) == [128, 128]
            and isinstance(getattr(m, "weight_scale", None), torch.Tensor)
        )
        # bf16 dense-model linears take the same kernels (unscaled)
        bf16_ok = (
            dense and isinstance(w, torch.Tensor) and w.dim() == 2
            and w.dtype == torch.bfloat16 and getattr(m, "bias", None) is None
            and name.endswith(("self_attn.qkv_proj", "self_attn.o_proj",
                               "mlp.gate_up_proj", "mlp.down_proj"))
        )
        if fp8_ok or bf16_ok:
            m.k2h_fp8_skinny = True
            if defer_ok and name.endswith(("self_attn.o_proj", "mlp.down_proj")):
                m.k2h_defer_reduce = defer_cap
            n += 1
    if n and defer_ok and fuse_ar:
        from sglang.srt.models import k2h_fp8_skinny
        from sglang.srt.models.k2h_ar_norm import ArNorm

        k2h_fp8_skinny.AR_NORM[0] = ArNorm(tp, model.config.hidden_size)
    if n:
        print(f"[k2h] skinny decode GEMM enabled on {n} linears"
              f"{' (fused all-reduce + norm)' if defer_ok and fuse_ar else ''}", flush=True)


def _k2h_wrap_load_weights(cls):
    if getattr(cls, "_k2h_wrapped", False):
        return
    orig = cls.load_weights

    def load_weights(self, weights, *args, **kwargs):
        out = orig(self, weights, *args, **kwargs)
        if _K2H_FOLD_SCALE:
            _k2h_fold_router_scale(self)
        _k2h_prebuild_sp(self)
        if _K2H:
            _k2h_mark_fp8_skinny(self)
        pp = os.environ.get("K2H_EXP_PERM", "")
        if pp:
            nperm = _k2h_apply_expert_perm(self, pp)
            print(f"[k2h] expert placement applied to {nperm} MoE layers from {pp}", flush=True)
        return out

    cls.load_weights = load_weights
    cls._k2h_wrapped = True


for _cls in EntryClass if isinstance(EntryClass, (list, tuple)) else [EntryClass]:
    _k2h_wrap_load_weights(_cls)
