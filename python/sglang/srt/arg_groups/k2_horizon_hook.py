from __future__ import annotations

import logging
import os
from typing import Any

from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)

K2_HORIZON_ARCHITECTURES = ("K2HorizonForCausalLM",)

# Prefill CUDA graph token buckets tuned for K2-Horizon on MI355X (TP8).
K2_HORIZON_PREFILL_GRAPH_BS = [
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1024, 1032, 1088, 1152, 1280,
    1536, 1792, 2048, 2056, 2176, 2304, 2560, 3072, 3584, 4096,
]


def apply_k2_horizon_launch_defaults(server_args: Any) -> None:
    """K2-Horizon launch defaults on ROCm; explicitly set values take precedence.

    Set K2H_OPT=0 to keep the stock defaults.
    """
    if not is_hip() or os.environ.get("K2H_OPT", "1") != "1":
        return
    cfg = resolving_view(server_args)
    try:
        hf_config = model_config_of(server_args).hf_config
    except Exception:
        return
    architectures = getattr(hf_config, "architectures", None) or []
    if not any(a in K2_HORIZON_ARCHITECTURES for a in architectures):
        return
    defaults = {}
    # Dense family members: only a larger prefill chunk under TP, where the
    # microbatch prefill hides the all-reduce of long chunks; the rest targets
    # the MoE model (375B-A23B). One 131072-token chunk beats two at TP2/TP4
    # (131072:32 c1: 7B TP2 36400 -> 37551, 32B TP4 20705 -> 21473) but not at
    # TP8 (7B c2 111699 -> 104575).
    if not (getattr(hf_config, "num_experts", 0) or 0) > 0:
        if cfg.chunked_prefill_size is None and cfg.tp_size > 1:
            defaults["chunked_prefill_size"] = 131072 if cfg.tp_size <= 4 else 65536
            declare_resolution(server_args, "k2_horizon_launch_defaults", **defaults)
            logger.info("K2-Horizon launch defaults: %s", defaults)
        return

    if cfg.moe_runner_backend == "auto":
        defaults["moe_runner_backend"] = "aiter"
    if cfg.chunked_prefill_size is None:
        defaults["chunked_prefill_size"] = 65536
    if cfg.cuda_graph_backend_prefill is None:
        defaults["cuda_graph_backend_prefill"] = "breakable"
    if cfg.cuda_graph_bs_prefill is None:
        defaults["cuda_graph_bs_prefill"] = list(K2_HORIZON_PREFILL_GRAPH_BS)
    # Sequence-parallel LayerNorm for large prefill passes (pure TP only).
    if (
        not cfg.enable_layernorm_sp
        and not cfg.layernorm_sp_min_tokens
        and cfg.tp_size > 1
        and cfg.pp_size == 1
        and getattr(cfg, "dp_size", 1) == 1
    ):
        defaults["enable_layernorm_sp"] = True
        defaults["layernorm_sp_min_tokens"] = 2048
    if defaults:
        declare_resolution(server_args, "k2_horizon_launch_defaults", **defaults)
        logger.info("K2-Horizon launch defaults: %s", defaults)
