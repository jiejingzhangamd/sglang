"""Decode (M <= 4) fused QKV GEMV + partial NeoX RoPE (first ROT dims of each head) + K/V
store to a token-major bf16 KV cache. One launch instead of qkv GEMM + rope/store.
Each program owns 8 output columns of one head: for j < ROT/8 the rope pairs
{4j..4j+3} U {4j+HALF..4j+HALF+3}, otherwise 8 consecutive non-rope columns."""
import torch
import triton
import triton.language as tl


@triton.jit
def _r(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rope_store(a, b, m, h, j, ca, cb, pos_ptr, cs_ptr, loc_ptr, out_ptr, kb_ptr, vb_ptr,
                kb_stride, cs_stride, QH: tl.constexpr, KH: tl.constexpr, D: tl.constexpr,
                ROT: tl.constexpr, HC: tl.constexpr):
    HALF: tl.constexpr = ROT // 2
    NROT: tl.constexpr = ROT // (2 * HC)
    NC: tl.constexpr = (QH + 2 * KH) * D
    a = _r(a)
    b = _r(b)
    if (j < NROT) & (h < QH + KH):
        p = tl.load(pos_ptr + m)
        i = HC * j + tl.arange(0, HC)
        cos = tl.load(cs_ptr + p * cs_stride + i).to(tl.float32)
        sin = tl.load(cs_ptr + p * cs_stride + HALF + i).to(tl.float32)
        na = _r(a * cos) - _r(b * sin)
        nb = _r(b * cos) + _r(a * sin)
        a = na
        b = nb
    a16 = a.to(tl.bfloat16)
    b16 = b.to(tl.bfloat16)
    tl.store(out_ptr + m * NC + ca, a16)
    tl.store(out_ptr + m * NC + cb, b16)
    if h >= QH:
        loc = tl.load(loc_ptr + m).to(tl.int64)
        if h < QH + KH:
            dst = kb_ptr + loc * kb_stride + (h - QH) * D
        else:
            dst = vb_ptr + loc * kb_stride + (h - QH - KH) * D
        tl.store(dst + (ca - h * D), a16)
        tl.store(dst + (cb - h * D), b16)


@triton.jit
def _qkv_rope_kernel(x_ptr, w_ptr, out_ptr, pos_ptr, cs_ptr, loc_ptr, kb_ptr, vb_ptr,
                     kb_stride, cs_stride, r_ptr, g_ptr, nout_ptr, rout_ptr, eps,
                     M: tl.constexpr, K: tl.constexpr, QH: tl.constexpr,
                     KH: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr, BK: tl.constexpr,
                     NORM: tl.constexpr, HC: tl.constexpr = 4):
    h = tl.program_id(0)
    j = tl.program_id(1)
    HALF: tl.constexpr = ROT // 2
    NROT: tl.constexpr = ROT // (2 * HC)
    r4 = tl.arange(0, HC)
    if j < NROT:
        ca = h * D + HC * j + r4
        cb = ca + HALF
    else:
        ca = h * D + ROT + 2 * HC * (j - NROT) + r4
        cb = ca + HC
    kk = tl.arange(0, BK)
    inv0 = 0.0
    inv1 = 0.0
    if NORM == 1:
        # residual add + RMSNorm prologue (aiter add_rmsnorm numerics: fp32 sum, fp32 RMS)
        ss0 = tl.zeros([BK], dtype=tl.float32)
        ss1 = tl.zeros([BK], dtype=tl.float32)
        for k0 in range(0, K, BK):
            s0 = tl.load(x_ptr + k0 + kk).to(tl.float32) + tl.load(r_ptr + k0 + kk).to(tl.float32)
            ss0 += s0 * s0
            if M > 1:
                s1 = (tl.load(x_ptr + K + k0 + kk).to(tl.float32)
                      + tl.load(r_ptr + K + k0 + kk).to(tl.float32))
                ss1 += s1 * s1
        inv0 = tl.rsqrt(tl.sum(ss0, axis=0) / K + eps)
        if M > 1:
            inv1 = tl.rsqrt(tl.sum(ss1, axis=0) / K + eps)
    first = (h == 0) & (j == 0)
    if NORM == 2:
        ss0 = tl.zeros([BK], dtype=tl.float32)
        ss1 = tl.zeros([BK], dtype=tl.float32)
    a0 = tl.zeros([HC, BK], dtype=tl.float32)
    b0 = tl.zeros([HC, BK], dtype=tl.float32)
    a1 = tl.zeros([HC, BK], dtype=tl.float32)
    b1 = tl.zeros([HC, BK], dtype=tl.float32)
    for k0 in range(0, K, BK):
        wa = tl.load(w_ptr + ca[:, None] * K + k0 + kk[None, :]).to(tl.float32)
        wb = tl.load(w_ptr + cb[:, None] * K + k0 + kk[None, :]).to(tl.float32)
        x0 = tl.load(x_ptr + k0 + kk).to(tl.float32)
        if NORM == 2:
            g = tl.load(g_ptr + k0 + kk).to(tl.float32)
            s0 = x0 + tl.load(r_ptr + k0 + kk).to(tl.float32)
            ss0 += s0 * s0
            if first:
                tl.store(rout_ptr + k0 + kk, s0.to(tl.bfloat16))
            x0 = s0 * g
        if NORM == 1:
            g = tl.load(g_ptr + k0 + kk).to(tl.float32)
            s0 = x0 + tl.load(r_ptr + k0 + kk).to(tl.float32)
            n0 = (s0 * inv0 * g).to(tl.bfloat16)
            if first:
                tl.store(rout_ptr + k0 + kk, s0.to(tl.bfloat16))
                tl.store(nout_ptr + k0 + kk, n0)
            x0 = n0.to(tl.float32)
        a0 += wa * x0[None, :]
        b0 += wb * x0[None, :]
        if M > 1:
            x1 = tl.load(x_ptr + K + k0 + kk).to(tl.float32)
            if NORM == 2:
                s1 = x1 + tl.load(r_ptr + K + k0 + kk).to(tl.float32)
                ss1 += s1 * s1
                if first:
                    tl.store(rout_ptr + K + k0 + kk, s1.to(tl.bfloat16))
                x1 = s1 * g
            if NORM == 1:
                s1 = x1 + tl.load(r_ptr + K + k0 + kk).to(tl.float32)
                n1 = (s1 * inv1 * g).to(tl.bfloat16)
                if first:
                    tl.store(rout_ptr + K + k0 + kk, s1.to(tl.bfloat16))
                    tl.store(nout_ptr + K + k0 + kk, n1)
                x1 = n1.to(tl.float32)
            a1 += wa * x1[None, :]
            b1 += wb * x1[None, :]
    sa0 = tl.sum(a0, axis=1)
    sb0 = tl.sum(b0, axis=1)
    sa1 = tl.sum(a1, axis=1)
    sb1 = tl.sum(b1, axis=1)
    if NORM == 2:
        inv0 = tl.rsqrt(tl.sum(ss0, axis=0) / K + eps)
        sa0 = sa0 * inv0
        sb0 = sb0 * inv0
        if M > 1:
            inv1 = tl.rsqrt(tl.sum(ss1, axis=0) / K + eps)
            sa1 = sa1 * inv1
            sb1 = sb1 * inv1
    _rope_store(sa0, sb0, 0, h, j, ca, cb, pos_ptr, cs_ptr, loc_ptr,
                out_ptr, kb_ptr, vb_ptr, kb_stride, cs_stride, QH, KH, D, ROT, HC)
    if M > 1:
        _rope_store(sa1, sb1, 1, h, j, ca, cb, pos_ptr, cs_ptr,
                    loc_ptr, out_ptr, kb_ptr, vb_ptr, kb_stride, cs_stride, QH, KH, D, ROT, HC)


def qkv_rope_store(x, w, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf,
                   num_q_heads, num_kv_heads, head_dim, rot_dim, bk=2048, warps=4,
                   residual=None, gamma=None, eps=1e-6, fold=False, hc=4):
    """x [M, K] bf16 (M <= 2), w [(QH+2KH)*D, K] bf16 -> qkv [M, (QH+2KH)*D] (q, k roped).
    With residual/gamma: x is the un-normed sum input; also returns (normed, residual_out).
    fold=True: one pass, RMS scale applied to the dot products (normed is not written/exact)."""
    M, K = x.shape
    assert M <= 2
    NH = num_q_heads + 2 * num_kv_heads
    assert w.shape == (NH * head_dim, K) and x.is_contiguous() and w.is_contiguous()
    assert K % bk == 0 and rot_dim % 8 == 0 and (head_dim - rot_dim) % 8 == 0
    assert k_buf.stride(0) == v_buf.stride(0) and k_buf.is_contiguous() and v_buf.is_contiguous()
    out = torch.empty((M, NH * head_dim), dtype=x.dtype, device=x.device)
    norm = residual is not None
    if norm:
        assert residual.is_contiguous() and residual.shape == x.shape
        nout = torch.empty_like(x)
        rout = torch.empty_like(x)
    else:
        residual = gamma = nout = rout = x
    _qkv_rope_kernel[(NH, head_dim // (2 * hc))](
        x, w, out, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf,
        k_buf.stride(0), cos_sin_cache.stride(0), residual, gamma, nout, rout, eps,
        M=M, K=K, QH=num_q_heads, KH=num_kv_heads, D=head_dim, ROT=rot_dim, BK=bk,
        NORM=(2 if fold else 1) if norm else 0, HC=hc, num_warps=warps,
    )
    if norm:
        return out, nout, rout
    return out
