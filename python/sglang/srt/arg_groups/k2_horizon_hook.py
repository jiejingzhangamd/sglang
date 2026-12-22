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
        architectures = model_config_of(server_args).hf_config.architectures or []
    except Exception:
        return
    if not any(a in K2_HORIZON_ARCHITECTURES for a in architectures):
        return

    defaults = {}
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
