"""Small-batch router for K2-Horizon decode: split-E bf16 GEMV that writes fp32
logits rounded through bf16 (same values as F.linear(bf16).float()), followed by
the fused Triton sigmoid/bias/top-k/renorm/scale gate."""

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

FAST_ROUTER_MAX_TOKENS = 8


@triton.jit
def _router_gemv_kernel(
    x_ptr, w_ptr, out_ptr, E, K: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr
):
    m = tl.program_id(0)
    eb = tl.program_id(1)
    offs_e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    acc = tl.zeros([BLOCK_E, BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + m * K + offs_k).to(tl.float32)
        w = tl.load(w_ptr + offs_e[:, None] * K + offs_k[None, :]).to(tl.float32)
        acc += w * x[None, :]
    logit = tl.sum(acc, axis=1)
    logit = logit.to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + m * E + offs_e, logit)


def router_gemv(x: torch.Tensor, w: torch.Tensor, block_e: int = 4, block_k: int = 512):
    M, K = x.shape
    E = w.shape[0]
    assert E % block_e == 0 and K % block_k == 0 and x.is_contiguous() and w.is_contiguous()
    out = torch.empty((M, E), dtype=torch.float32, device=x.device)
    _router_gemv_kernel[(M, E // block_e)](
        x, w, out, E, K=K, BLOCK_E=block_e, BLOCK_K=block_k, num_warps=4
    )
    return out


def fast_route(x, gate_weight, bias, topk, routed_scaling_factor, apply_scale):
    logits = router_gemv(x, gate_weight)
    w, ids = moe_fused_gate(
        logits,
        bias,
        topk,
        scoring_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=apply_scale,
    )
    return w, ids, logits


@triton.jit
def _router_fused_kernel(
    x_ptr, w_ptr, bias_ptr, logit_ptr, cnt_ptr, out_w_ptr, out_i_ptr,
    E: tl.constexpr, K: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr, TOPK: tl.constexpr, BLOCK_TK: tl.constexpr,
):
    # GEMV slice (same numerics as _router_gemv_kernel); the last program of a token
    # (atomic ticket) runs the sigmoid/bias/top-k/renorm gate of moe_fused_gate.
    m = tl.program_id(0)
    eb = tl.program_id(1)
    offs_e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    acc = tl.zeros([BLOCK_E, BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + m * K + offs_k).to(tl.float32)
        w = tl.load(w_ptr + offs_e[:, None] * K + offs_k[None, :]).to(tl.float32)
        acc += w * x[None, :]
    logit = tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)
    tl.store(logit_ptr + m * E + offs_e, logit)
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + m, 1, sem="acq_rel")
    if ticket == (E // BLOCK_E) - 1:
        tl.atomic_xchg(cnt_ptr + m, 0, sem="relaxed")
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < E
        # read through L2 (other programs' stores), not a stale cache line
        scores = tl.load(logit_ptr + m * E + offs_n, mask=mask_n, other=0.0, cache_modifier=".cg")
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        activated = tl.sigmoid(scores)
        biased = activated + bias
        biased = tl.where(mask_n, biased, -float("inf"))
        biased = tl.where(biased == biased, biased, -1e30)
        offs_k2 = tl.arange(0, BLOCK_TK)
        sel_v = tl.zeros([BLOCK_TK], dtype=tl.float32)
        sel_i = tl.zeros([BLOCK_TK], dtype=tl.int32)
        cur = biased
        remaining = mask_n
        for kk in tl.static_range(TOPK):
            mx = tl.max(cur, axis=0)
            is_max = remaining & (cur == mx)
            lane = tl.where(is_max, offs_n, E + 1)
            win = tl.min(lane, axis=0).to(tl.int32)
            wa = tl.sum(tl.where(offs_n == win, activated, 0.0), axis=0)
            sel_v = tl.where(offs_k2 == kk, wa, sel_v)
            sel_i = tl.where(offs_k2 == kk, win, sel_i)
            remaining = remaining & (offs_n != win)
            cur = tl.where(remaining, cur, -float("inf"))
        s = tl.sum(tl.where(offs_k2 < TOPK, sel_v, 0.0), axis=0)
        norm = tl.where(s > 0.0, s, 1.0)
        sel_v = sel_v / norm
        km = offs_k2 < TOPK
        tl.store(out_w_ptr + m * TOPK + offs_k2, sel_v, mask=km)
        tl.store(out_i_ptr + m * TOPK + offs_k2, sel_i, mask=km)


_cnt_cache = {}


def fast_route_fused(x, gate_weight, bias, topk, block_e=4, block_k=512):
    """Router GEMV + sigmoid/bias/top-k/renorm gate in one launch (no output scaling).
    Returns (weights fp32 [M, topk], ids int32 [M, topk], logits fp32 [M, E])."""
    M, K = x.shape
    E = gate_weight.shape[0]
    assert E % block_e == 0 and K % block_k == 0 and x.is_contiguous() and gate_weight.is_contiguous()
    dev = x.device
    key = (dev, FAST_ROUTER_MAX_TOKENS)
    cnt = _cnt_cache.get(key)
    if cnt is None:
        cnt = torch.zeros(64, dtype=torch.int32, device=dev)
        _cnt_cache[key] = cnt
    assert M <= cnt.numel()
    logits = torch.empty((M, E), dtype=torch.float32, device=dev)
    w = torch.empty((M, topk), dtype=torch.float32, device=dev)
    ids = torch.empty((M, topk), dtype=torch.int32, device=dev)
    _router_fused_kernel[(M, E // block_e)](
        x, gate_weight, bias, logits, cnt, w, ids,
        E=E, K=K, BLOCK_E=block_e, BLOCK_K=block_k, BLOCK_N=triton.next_power_of_2(E),
        TOPK=topk, BLOCK_TK=triton.next_power_of_2(topk), num_warps=4,
    )
    return w, ids, logits


@triton.jit
def _router_fused_q_kernel(
    x_ptr, w_ptr, bias_ptr, logit_ptr, cnt_ptr, out_w_ptr, out_i_ptr, xq_ptr, sx_ptr,
    E: tl.constexpr, K: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr, TOPK: tl.constexpr, BLOCK_TK: tl.constexpr, QUANT: tl.constexpr,
):
    # _router_fused_kernel + (QUANT) per-token 1x128 fp8 quant of x[m] by the eb == 0 program
    m = tl.program_id(0)
    eb = tl.program_id(1)
    if QUANT:
        # program eb quantizes 128-blocks eb, eb + nprog, ... of token m
        c = tl.arange(0, 128)
        for kb in range(eb, K // 128, E // BLOCK_E):
            v = tl.load(x_ptr + m * K + kb * 128 + c).to(tl.float32)
            sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
            tl.store(xq_ptr + m * K + kb * 128 + c, (v / sc).to(tl.float8e4nv))
            tl.store(sx_ptr + m * (K // 128) + kb, sc)
    offs_e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    acc = tl.zeros([BLOCK_E, BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + m * K + offs_k).to(tl.float32)
        w = tl.load(w_ptr + offs_e[:, None] * K + offs_k[None, :]).to(tl.float32)
        acc += w * x[None, :]
    logit = tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)
    tl.store(logit_ptr + m * E + offs_e, logit)
    tl.debug_barrier()
    ticket = tl.atomic_add(cnt_ptr + m, 1, sem="acq_rel")
    if ticket == (E // BLOCK_E) - 1:
        tl.atomic_xchg(cnt_ptr + m, 0, sem="relaxed")
        offs_n = tl.arange(0, BLOCK_N)
        mask_n = offs_n < E
        scores = tl.load(logit_ptr + m * E + offs_n, mask=mask_n, other=0.0, cache_modifier=".cg")
        bias = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        activated = tl.sigmoid(scores)
        biased = activated + bias
        biased = tl.where(mask_n, biased, -float("inf"))
        biased = tl.where(biased == biased, biased, -1e30)
        offs_k2 = tl.arange(0, BLOCK_TK)
        sel_v = tl.zeros([BLOCK_TK], dtype=tl.float32)
        sel_i = tl.zeros([BLOCK_TK], dtype=tl.int32)
        cur = biased
        remaining = mask_n
        for kk in tl.static_range(TOPK):
            mx = tl.max(cur, axis=0)
            is_max = remaining & (cur == mx)
            lane = tl.where(is_max, offs_n, E + 1)
            win = tl.min(lane, axis=0).to(tl.int32)
            wa = tl.sum(tl.where(offs_n == win, activated, 0.0), axis=0)
            sel_v = tl.where(offs_k2 == kk, wa, sel_v)
            sel_i = tl.where(offs_k2 == kk, win, sel_i)
            remaining = remaining & (offs_n != win)
            cur = tl.where(remaining, cur, -float("inf"))
        s = tl.sum(tl.where(offs_k2 < TOPK, sel_v, 0.0), axis=0)
        norm = tl.where(s > 0.0, s, 1.0)
        sel_v = sel_v / norm
        km = offs_k2 < TOPK
        tl.store(out_w_ptr + m * TOPK + offs_k2, sel_v, mask=km)
        tl.store(out_i_ptr + m * TOPK + offs_k2, sel_i, mask=km)


def ensure_router_cnt(dev):
    """Allocate the per-token ticket counters outside any CUDA-graph capture."""
    key = (torch.device(dev), "q")
    cnt = _cnt_cache.get(key)
    if cnt is None:
        assert not torch.cuda.is_current_stream_capturing()
        cnt = torch.zeros(64, dtype=torch.int32, device=dev)
        _cnt_cache[key] = cnt
    return cnt


def fast_route_fused_q(x, gate_weight, bias, topk, quant=True, block_e=4, block_k=512):
    """Router GEMV + gate in one launch, plus (quant) per-token 1x128 fp8 quant of x.
    Returns (w fp32 [M, topk], ids int32 [M, topk], logits, xq fp8 [M, K] | None, sx | None)."""
    M, K = x.shape
    E = gate_weight.shape[0]
    assert E % block_e == 0 and K % block_k == 0 and x.is_contiguous() and gate_weight.is_contiguous()
    dev = x.device
    cnt = ensure_router_cnt(dev)
    assert M <= cnt.numel()
    logits = torch.empty((M, E), dtype=torch.float32, device=dev)
    w = torch.empty((M, topk), dtype=torch.float32, device=dev)
    ids = torch.empty((M, topk), dtype=torch.int32, device=dev)
    if quant:
        xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        sx = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
    else:
        xq = sx = None
    _router_fused_q_kernel[(M, E // block_e)](
        x, gate_weight, bias, logits, cnt, w, ids, xq if quant else x, sx if quant else logits,
        E=E, K=K, BLOCK_E=block_e, BLOCK_K=block_k, BLOCK_N=triton.next_power_of_2(E),
        TOPK=topk, BLOCK_TK=triton.next_power_of_2(topk), QUANT=quant, num_warps=4,
    )
    return w, ids, logits, xq, sx


@triton.jit
def _router_gemv_q_kernel(
    x_ptr, w_ptr, out_ptr, xq_ptr, sx_ptr, E, K: tl.constexpr, BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr, NPROG: tl.constexpr,
):
    # _router_gemv_kernel + per-token 1x128 fp8 quant of x[m] spread over the E programs
    m = tl.program_id(0)
    eb = tl.program_id(1)
    c = tl.arange(0, 128)
    for kb in range(eb, K // 128, NPROG):
        v = tl.load(x_ptr + m * K + kb * 128 + c).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
        tl.store(xq_ptr + m * K + kb * 128 + c, (v / sc).to(tl.float8e4nv))
        tl.store(sx_ptr + m * (K // 128) + kb, sc)
    offs_e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    acc = tl.zeros([BLOCK_E, BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + m * K + offs_k).to(tl.float32)
        w = tl.load(w_ptr + offs_e[:, None] * K + offs_k[None, :]).to(tl.float32)
        acc += w * x[None, :]
    logit = tl.sum(acc, axis=1)
    logit = logit.to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + m * E + offs_e, logit)


def fast_route_q(x, gate_weight, bias, topk, routed_scaling_factor, apply_scale,
                 block_e=4, block_k=512):
    """fast_route that also returns the per-token 1x128 fp8 quant of x: (w, ids, logits, xq, sx)."""
    M, K = x.shape
    E = gate_weight.shape[0]
    assert E % block_e == 0 and K % block_k == 0 and x.is_contiguous() and gate_weight.is_contiguous()
    dev = x.device
    logits = torch.empty((M, E), dtype=torch.float32, device=dev)
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    sx = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
    _router_gemv_q_kernel[(M, E // block_e)](
        x, gate_weight, logits, xq, sx, E, K=K, BLOCK_E=block_e, BLOCK_K=block_k,
        NPROG=E // block_e, num_warps=4,
    )
    w, ids = moe_fused_gate(
        logits, bias, topk, scoring_func="sigmoid", renormalize=True,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=apply_scale,
    )
    return w, ids, logits, xq, sx


@triton.jit
def _addnorm_router_q_kernel(x_ptr, r_ptr, g_ptr, w_ptr, out_ptr, rout_ptr, logit_ptr,
                             xq_ptr, sx_ptr, eps, E, K: tl.constexpr, BLOCK_E: tl.constexpr,
                             BLOCK_K: tl.constexpr, NPROG: tl.constexpr):
    # per token m: s = x + residual; normed = bf16(s * rsqrt(mean(s^2) + eps) * g)
    # (same numerics as k2h_dec_m._addnorm_router_m_kernel); program eb writes 128-blocks
    # eb, eb + NPROG, ... of residual_out / normed / fp8 quant(normed); all programs GEMV
    # their BLOCK_E router rows against the normed row.
    m = tl.program_id(0)
    eb = tl.program_id(1)
    kk = tl.arange(0, BLOCK_K)
    ss = tl.zeros([BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        s = (tl.load(x_ptr + m * K + k0 + kk).to(tl.float32)
             + tl.load(r_ptr + m * K + k0 + kk).to(tl.float32))
        ss += s * s
    inv = tl.rsqrt(tl.sum(ss, axis=0) / K + eps)
    c = tl.arange(0, 128)
    for kb in range(eb, K // 128, NPROG):
        o = m * K + kb * 128 + c
        sf = tl.load(x_ptr + o).to(tl.float32) + tl.load(r_ptr + o).to(tl.float32)
        n16 = (sf * inv * tl.load(g_ptr + kb * 128 + c).to(tl.float32)).to(tl.bfloat16)
        tl.store(rout_ptr + o, sf.to(tl.bfloat16))
        tl.store(out_ptr + o, n16)
        v = n16.to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
        tl.store(xq_ptr + o, (v / sc).to(tl.float8e4nv))
        tl.store(sx_ptr + m * (K // 128) + kb, sc)
    offs_e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    acc = tl.zeros([BLOCK_E, BLOCK_K], dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        sf = (tl.load(x_ptr + m * K + k0 + kk).to(tl.float32)
              + tl.load(r_ptr + m * K + k0 + kk).to(tl.float32))
        n = (sf * inv * tl.load(g_ptr + k0 + kk).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + offs_e[:, None] * K + k0 + kk[None, :]).to(tl.float32)
        acc += w * n[None, :]
    logit = tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)
    tl.store(logit_ptr + m * E + offs_e, logit)


def addnorm_router_q(x, residual, gamma, eps, gate_w, block_e=4, block_k=512, warps=4):
    """Fused residual add + RMSNorm + router GEMV + 1x128 fp8 quant of the normed rows.
    Returns (normed bf16, residual_out bf16, logits fp32 [M, E], xq fp8, sx fp32)."""
    M, K = x.shape
    E = gate_w.shape[0]
    assert E % block_e == 0 and K % block_k == 0 and K % 128 == 0
    assert x.is_contiguous() and residual.is_contiguous() and gate_w.is_contiguous()
    dev = x.device
    out = torch.empty_like(x)
    rout = torch.empty_like(x)
    logits = torch.empty((M, E), dtype=torch.float32, device=dev)
    xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
    sx = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
    _addnorm_router_q_kernel[(M, E // block_e)](
        x, residual, gamma, gate_w, out, rout, logits, xq, sx, eps, E, K=K,
        BLOCK_E=block_e, BLOCK_K=block_k, NPROG=E // block_e, num_warps=warps,
    )
    return out, rout, logits, xq, sx


def fast_route_sk(x, gate_weight, bias, topk, routed_scaling_factor, apply_scale, **sk):
    """fast_route with the router logits from the split-K small-M GEMM (M up to ~32)."""
    from sglang.srt.models.k2h_skinny import skinny_linear

    logits = skinny_linear(x, gate_weight, **sk).float()
    w, ids = moe_fused_gate(
        logits, bias, topk, scoring_func="sigmoid", renormalize=True,
        routed_scaling_factor=routed_scaling_factor,
        apply_routed_scaling_factor_on_output=apply_scale,
    )
    return w, ids, logits
