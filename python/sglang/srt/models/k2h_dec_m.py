"""Decode fused kernels for small batches 1 <= M <= 16 (row-vectorized generalization of
k2h_qkv_rope / k2h_norm_router, which are specialized for M <= 2).

qkv_rope_store_m: QKV GEMV + partial NeoX RoPE + K/V store, optional residual add + RMSNorm
folded into the dot products (RMS scale applied after the GEMV, like fold mode of k2h_qkv_rope).
addnorm_router_m: residual add + RMSNorm (exact, fp32 sum) + router GEMV, one expert per program.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _r(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _qkv_rope_m_kernel(x_ptr, w_ptr, out_ptr, pos_ptr, cs_ptr, loc_ptr, kb_ptr, vb_ptr,
                       kb_stride, cs_stride, r_ptr, g_ptr, rout_ptr, eps,
                       M: tl.constexpr, MB: tl.constexpr, K: tl.constexpr, QH: tl.constexpr,
                       KH: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr, BK: tl.constexpr,
                       NORM: tl.constexpr, HC: tl.constexpr):
    h = tl.program_id(0)
    j = tl.program_id(1)
    HALF: tl.constexpr = ROT // 2
    NROT: tl.constexpr = ROT // (2 * HC)
    NC: tl.constexpr = (QH + 2 * KH) * D
    rh = tl.arange(0, HC)
    if j < NROT:
        ca = h * D + HC * j + rh
        cb = ca + HALF
    else:
        ca = h * D + ROT + 2 * HC * (j - NROT) + rh
        cb = ca + HC
    kk = tl.arange(0, BK)
    mm = tl.arange(0, MB)
    mmask = mm < M
    first = (h == 0) & (j == 0)
    ss = tl.zeros([MB], dtype=tl.float32)
    acc_a = tl.zeros([MB, BK], dtype=tl.float32)
    acc_b = tl.zeros([MB, BK], dtype=tl.float32)
    ca1 = tl.sum(ca, axis=0)
    cb1 = tl.sum(cb, axis=0)
    for k0 in range(0, K, BK):
        wa = tl.load(w_ptr + ca1 * K + k0 + kk).to(tl.float32)
        wb = tl.load(w_ptr + cb1 * K + k0 + kk).to(tl.float32)
        xo = mm[:, None] * K + k0 + kk[None, :]
        x = tl.load(x_ptr + xo, mask=mmask[:, None], other=0.0).to(tl.float32)
        if NORM == 2:
            s = x + tl.load(r_ptr + xo, mask=mmask[:, None], other=0.0).to(tl.float32)
            ss += tl.sum(s * s, axis=1)
            if first:
                tl.store(rout_ptr + xo, s.to(tl.bfloat16), mask=mmask[:, None])
            g = tl.load(g_ptr + k0 + kk).to(tl.float32)
            x = s * g[None, :]
        acc_a += x * wa[None, :]
        acc_b += x * wb[None, :]
    sa = tl.sum(acc_a, axis=1)[:, None]
    sb = tl.sum(acc_b, axis=1)[:, None]
    if NORM == 2:
        inv = tl.rsqrt(ss / K + eps)
        sa = sa * inv[:, None]
        sb = sb * inv[:, None]
    a = _r(sa)
    b = _r(sb)
    if (j < NROT) & (h < QH + KH):
        p = tl.load(pos_ptr + mm, mask=mmask, other=0).to(tl.int64)
        i = HC * j + rh
        cos = tl.load(cs_ptr + p[:, None] * cs_stride + i[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
        sin = tl.load(cs_ptr + p[:, None] * cs_stride + HALF + i[None, :], mask=mmask[:, None], other=0.0).to(tl.float32)
        na = _r(a * cos) - _r(b * sin)
        nb = _r(b * cos) + _r(a * sin)
        a = na
        b = nb
    a16 = a.to(tl.bfloat16)
    b16 = b.to(tl.bfloat16)
    om = mmask[:, None]
    tl.store(out_ptr + mm[:, None] * NC + ca[None, :], a16, mask=om)
    tl.store(out_ptr + mm[:, None] * NC + cb[None, :], b16, mask=om)
    if h >= QH:
        loc = tl.load(loc_ptr + mm, mask=mmask, other=0).to(tl.int64)
        if h < QH + KH:
            base = kb_ptr + (h - QH) * D
        else:
            base = vb_ptr + (h - QH - KH) * D
        dst = base + loc[:, None] * kb_stride
        tl.store(dst + (ca - h * D)[None, :], a16, mask=om)
        tl.store(dst + (cb - h * D)[None, :], b16, mask=om)


def qkv_rope_store_m(x, w, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf,
                     num_q_heads, num_kv_heads, head_dim, rot_dim, bk=1024, warps=4,
                     residual=None, gamma=None, eps=1e-6, hc=1):
    """x [M, K] bf16 (M <= 16) -> qkv [M, NC]; with residual/gamma also returns
    (normed placeholder, residual_out). Normed output is not materialized (fold mode)."""
    M, K = x.shape
    assert 1 <= M <= 16 and hc == 1
    NH = num_q_heads + 2 * num_kv_heads
    assert w.shape == (NH * head_dim, K) and x.is_contiguous() and w.is_contiguous()
    assert K % bk == 0 and rot_dim % (2 * hc) == 0 and (head_dim - rot_dim) % (2 * hc) == 0
    assert k_buf.stride(0) == v_buf.stride(0)
    out = torch.empty((M, NH * head_dim), dtype=x.dtype, device=x.device)
    norm = residual is not None
    if norm:
        assert residual.is_contiguous() and residual.shape == x.shape
        rout = torch.empty_like(x)
    else:
        residual = gamma = rout = x
    MB = max(1, triton.next_power_of_2(M))
    _qkv_rope_m_kernel[(NH, head_dim // (2 * hc))](
        x, w, out, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf,
        k_buf.stride(0), cos_sin_cache.stride(0), residual, gamma, rout, eps,
        M=M, MB=MB, K=K, QH=num_q_heads, KH=num_kv_heads, D=head_dim, ROT=rot_dim, BK=bk,
        NORM=2 if norm else 0, HC=hc, num_warps=warps,
    )
    if norm:
        return out, x, rout
    return out


@triton.jit
def _addnorm_router_m_kernel(x_ptr, r_ptr, g_ptr, w_ptr, out_ptr, rout_ptr, logit_ptr, eps,
                             M: tl.constexpr, MB: tl.constexpr, E: tl.constexpr,
                             K: tl.constexpr, BK: tl.constexpr, BE: tl.constexpr):
    eb = tl.program_id(0)
    ee = eb * BE + tl.arange(0, BE)
    kk = tl.arange(0, BK)
    mm = tl.arange(0, MB)
    mmask = mm < M
    ss = tl.zeros([MB], dtype=tl.float32)
    for k0 in range(0, K, BK):
        xo = mm[:, None] * K + k0 + kk[None, :]
        s = (tl.load(x_ptr + xo, mask=mmask[:, None], other=0.0).to(tl.float32)
             + tl.load(r_ptr + xo, mask=mmask[:, None], other=0.0).to(tl.float32))
        ss += tl.sum(s * s, axis=1)
    inv = tl.rsqrt(ss / K + eps)
    acc = tl.zeros([MB, BE, BK], dtype=tl.float32)
    for k0 in range(0, K, BK):
        xo = mm[:, None] * K + k0 + kk[None, :]
        sf = (tl.load(x_ptr + xo, mask=mmask[:, None], other=0.0).to(tl.float32)
              + tl.load(r_ptr + xo, mask=mmask[:, None], other=0.0).to(tl.float32))
        g = tl.load(g_ptr + k0 + kk).to(tl.float32)
        n16 = (sf * inv[:, None] * g[None, :]).to(tl.bfloat16)
        if eb == 0:
            tl.store(rout_ptr + xo, sf.to(tl.bfloat16), mask=mmask[:, None])
            tl.store(out_ptr + xo, n16, mask=mmask[:, None])
        w = tl.load(w_ptr + ee[:, None] * K + k0 + kk[None, :]).to(tl.float32)
        acc += n16.to(tl.float32)[:, None, :] * w[None, :, :]
    lg = tl.sum(acc, axis=2)
    tl.store(logit_ptr + mm[:, None] * E + ee[None, :], lg.to(tl.bfloat16).to(tl.float32),
             mask=mmask[:, None])


def addnorm_router_m(x, residual, gamma, eps, gate_w, bk=1024, warps=4, be=1):
    """x, residual [M, K] bf16 (M <= 16) -> (normed bf16, residual_out bf16, logits fp32 [M, E])."""
    M, K = x.shape
    E = gate_w.shape[0]
    assert 1 <= M <= 16 and K % bk == 0 and E % be == 0
    assert x.is_contiguous() and residual.is_contiguous() and gate_w.is_contiguous()
    out = torch.empty_like(x)
    rout = torch.empty_like(x)
    logits = torch.empty((M, E), dtype=torch.float32, device=x.device)
    MB = max(1, triton.next_power_of_2(M))
    _addnorm_router_m_kernel[(E // be,)](
        x, residual, gamma, gate_w, out, rout, logits, eps,
        M=M, MB=MB, E=E, K=K, BK=bk, BE=be, num_warps=warps,
    )
    return out, rout, logits
