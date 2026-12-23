"""Small-M (decode) bf16 GEMM y = x @ W^T with split-K and the tokens in the MMA N dim.
Two launches: fp32 partial sums per K split, then a reduce that rounds to bf16."""

import torch
import triton
import triton.language as tl


@triton.jit
def _skinny_part_kernel(x_ptr, w_ptr, part_ptr, M, N: tl.constexpr, K: tl.constexpr,
                        RB: tl.constexpr, BK: tl.constexpr, KPER: tl.constexpr,
                        MP: tl.constexpr):
    pb = tl.program_id(0)
    ks = tl.program_id(1)
    r = pb * RB + tl.arange(0, RB)
    m = tl.arange(0, MP)
    kk = tl.arange(0, BK)
    mm = m < M
    acc = tl.zeros([RB, MP], dtype=tl.float32)
    for k0 in tl.static_range(0, KPER, BK):
        kof = ks * KPER + k0 + kk
        w = tl.load(w_ptr + r[:, None].to(tl.int64) * K + kof[None, :])
        x = tl.load(x_ptr + m[:, None] * K + kof[None, :], mask=mm[:, None], other=0.0)
        acc += tl.dot(w, tl.trans(x))
    tl.store(part_ptr + (ks * M + m[None, :]) * N + r[:, None], acc, mask=mm[None, :])


@triton.jit
def _skinny_reduce_kernel(part_ptr, out_ptr, M, N: tl.constexpr, SPLITK: tl.constexpr,
                          SPP: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    nb = tl.program_id(1)
    n = nb * BN + tl.arange(0, BN)
    s = tl.arange(0, SPP)
    v = tl.load(part_ptr + (s[:, None] * M + m) * N + n[None, :], mask=(s < SPLITK)[:, None], other=0.0)
    tl.store(out_ptr + m * N + n, tl.sum(v, axis=0).to(tl.bfloat16))


def skinny_linear(x, w, splitk=16, rb=32, bk=128, warps=4, stages=1, bn=256):
    M, K = x.shape
    N = w.shape[0]
    assert K % (splitk * bk) == 0 and N % rb == 0
    if N % bn:
        bn = 64
    MP = max(16, triton.next_power_of_2(M))
    part = torch.empty((splitk, M, N), dtype=torch.float32, device=x.device)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _skinny_part_kernel[(N // rb, splitk)](x, w, part, M, N=N, K=K, RB=rb, BK=bk,
                                          KPER=K // splitk, MP=MP, num_warps=warps,
                                          num_stages=stages)
    _skinny_reduce_kernel[(M, N // bn)](part, out, M, N=N, SPLITK=splitk,
                                       SPP=triton.next_power_of_2(splitk), BN=bn, num_warps=4)
    return out


@triton.jit
def _rb(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _red_rope_kv_kernel(part_ptr, out_ptr, pos_ptr, cs_ptr, loc_ptr, kb_ptr, vb_ptr, M,
                        kb_stride, cs_stride, N: tl.constexpr, SPLITK: tl.constexpr,
                        SPP: tl.constexpr, QH: tl.constexpr, KH: tl.constexpr,
                        D: tl.constexpr, ROT: tl.constexpr):
    # split-K reduce of the qkv GEMM (rounded to bf16) + partial NeoX rope on q/k + K/V store;
    # same numerics as _skinny_reduce_kernel followed by k2h_rope_kv._rope_kv_kernel
    t = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = ROT // 2
    s = tl.arange(0, SPP)
    sm = (s < SPLITK)[:, None]
    i = tl.arange(0, HALF)
    p = tl.load(pos_ptr + t)
    cos = tl.load(cs_ptr + p * cs_stride + i).to(tl.float32)
    sin = tl.load(cs_ptr + p * cs_stride + HALF + i).to(tl.float32)
    col = h * D
    pb = part_ptr + (s[:, None] * M + t) * N + col
    x = _rb(tl.sum(tl.load(pb + i[None, :], mask=sm, other=0.0), axis=0))
    y = _rb(tl.sum(tl.load(pb + HALF + i[None, :], mask=sm, other=0.0), axis=0))
    xr = (_rb(x * cos) - _rb(y * sin)).to(tl.bfloat16)
    yr = (_rb(y * cos) + _rb(x * sin)).to(tl.bfloat16)
    ob = out_ptr + t * N + col
    tl.store(ob + i, xr)
    tl.store(ob + HALF + i, yr)
    if ROT < D:
        rr = tl.arange(0, D - ROT)
        rest = tl.sum(tl.load(pb + ROT + rr[None, :], mask=sm, other=0.0), axis=0).to(tl.bfloat16)
        tl.store(ob + ROT + rr, rest)
    if h >= QH:
        kh = h - QH
        loc = tl.load(loc_ptr + t).to(tl.int64)
        kd = kb_ptr + loc * kb_stride + kh * D
        tl.store(kd + i, xr)
        tl.store(kd + HALF + i, yr)
        if ROT < D:
            tl.store(kd + ROT + rr, rest)
        d = tl.arange(0, D)
        vcol = (QH + KH + kh) * D
        v = tl.sum(tl.load(part_ptr + (s[:, None] * M + t) * N + vcol + d[None, :], mask=sm,
                           other=0.0), axis=0).to(tl.bfloat16)
        tl.store(out_ptr + t * N + vcol + d, v)
        tl.store(vb_ptr + loc * kb_stride + kh * D + d, v)


def skinny_qkv_rope_kv(x, w, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf,
                       num_q_heads, num_kv_heads, head_dim, rot_dim, splitk=16, rb=32, bk=64,
                       warps=4, stages=1):
    """qkv = x @ w^T (split-K) with the reduce fused into rope(q, k) + K/V cache store.
    Returns qkv [M, (QH + 2 KH) D] bf16 with q/k roped."""
    M, K = x.shape
    N = w.shape[0]
    assert N == (num_q_heads + 2 * num_kv_heads) * head_dim
    assert K % (splitk * bk) == 0 and N % rb == 0
    assert k_buf.stride(0) == v_buf.stride(0) and k_buf.is_contiguous() and v_buf.is_contiguous()
    MP = max(16, triton.next_power_of_2(M))
    part = torch.empty((splitk, M, N), dtype=torch.float32, device=x.device)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _skinny_part_kernel[(N // rb, splitk)](x, w, part, M, N=N, K=K, RB=rb, BK=bk,
                                          KPER=K // splitk, MP=MP, num_warps=warps,
                                          num_stages=stages)
    _red_rope_kv_kernel[(M, num_q_heads + num_kv_heads)](
        part, out, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf, M,
        k_buf.stride(0), cos_sin_cache.stride(0), N=N, SPLITK=splitk,
        SPP=triton.next_power_of_2(splitk), QH=num_q_heads, KH=num_kv_heads, D=head_dim,
        ROT=rot_dim, num_warps=1,
    )
    return out


@triton.jit
def _skinny_reduce_act_kernel(part_ptr, out_ptr, M, N: tl.constexpr, H: tl.constexpr,
                              SPLITK: tl.constexpr, SPP: tl.constexpr, BN: tl.constexpr,
                              ROUND_SILU: tl.constexpr = True):
    # gate_up split-K reduce (each half rounded to bf16) + SiluAndMul -> bf16 [M, H]
    m = tl.program_id(0)
    nb = tl.program_id(1)
    n = nb * BN + tl.arange(0, BN)
    nm = n < H
    s = tl.arange(0, SPP)
    sm = (s < SPLITK)[:, None] & nm[None, :]
    base = part_ptr + (s[:, None] * M + m) * N + n[None, :]
    g = tl.sum(tl.load(base, mask=sm, other=0.0), axis=0).to(tl.bfloat16).to(tl.float32)
    u = tl.sum(tl.load(base + H, mask=sm, other=0.0), axis=0).to(tl.bfloat16).to(tl.float32)
    if ROUND_SILU:
        a = (g / (1.0 + tl.exp(-g))).to(tl.bfloat16).to(tl.float32)
    else:
        a = g / (1.0 + tl.exp(-g))
    tl.store(out_ptr + m * H + n, (a * u).to(tl.bfloat16), mask=nm)


def skinny_linear_act(x, w, splitk=32, rb=16, bk=64, warps=4, stages=1, bn=128):
    """silu(x @ w[:H]^T) * (x @ w[H:]^T) with w = [gate; up] ([2H, K]), split-K."""
    M, K = x.shape
    N = w.shape[0]
    H = N // 2
    assert K % (splitk * bk) == 0 and N % rb == 0
    MP = max(16, triton.next_power_of_2(M))
    part = torch.empty((splitk, M, N), dtype=torch.float32, device=x.device)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    _skinny_part_kernel[(N // rb, splitk)](x, w, part, M, N=N, K=K, RB=rb, BK=bk,
                                          KPER=K // splitk, MP=MP, num_warps=warps,
                                          num_stages=stages)
    _skinny_reduce_act_kernel[(M, triton.cdiv(H, bn))](part, out, M, N=N, H=H, SPLITK=splitk,
                                                      SPP=triton.next_power_of_2(splitk), BN=bn,
                                                      num_warps=4)
    return out


@triton.jit
def _skinny_gate_kernel(part_ptr, b_ptr, logit_ptr, w_ptr, i_ptr, M, scale,
                        E: tl.constexpr, BE: tl.constexpr, SPLITK: tl.constexpr,
                        SPP: tl.constexpr, TOPK: tl.constexpr, BTK: tl.constexpr,
                        APPLY_SCALE: tl.constexpr, x_ptr=None, xq_ptr=None, sx_ptr=None,
                        K: tl.constexpr = 128, QS: tl.constexpr = 1, QUANT: tl.constexpr = False):
    # router split-K reduce (logits rounded through bf16) + sigmoid/bias top-k/renorm gate
    # (same selection as moe_fused_gate: largest sigmoid+bias, ties -> lower index)
    # QUANT: programs (m, j) also write the 1x128 fp8 quant of token m's x (groups j, j+QS, ..)
    m = tl.program_id(0)
    if QUANT:
        # same numerics as aiter dynamic_per_group_scaled_quant: scale = max(amax, 1e-10) / 448
        # (as a multiply by the fp32 reciprocal), q = x * (1 / scale)
        j = tl.program_id(1)
        GPP: tl.constexpr = K // 128 // QS
        g = j * GPP + tl.arange(0, GPP)
        c = tl.arange(0, 128)
        offs = m * K + g[:, None] * 128 + c[None, :]
        xv = tl.load(x_ptr + offs).to(tl.float32)
        am = tl.maximum(tl.max(tl.abs(xv), axis=1), 1e-10)
        xs = am * (1.0 / 448.0)
        inv = tl.math.div_rn(tl.full([GPP], 1.0, tl.float32), xs)
        tl.store(xq_ptr + offs, (xv * inv[:, None]).to(tl.float8e4nv))
        tl.store(sx_ptr + m * (K // 128) + g, xs)
        if j > 0:
            return
    offs = tl.arange(0, BE)
    mk = offs < E
    s = tl.arange(0, SPP)
    v = tl.load(part_ptr + (s[:, None] * M + m) * E + offs[None, :],
                mask=(s < SPLITK)[:, None] & mk[None, :], other=0.0)
    sc = tl.sum(v, axis=0).to(tl.bfloat16).to(tl.float32)
    tl.store(logit_ptr + m * E + offs, sc, mask=mk)
    bias = tl.load(b_ptr + offs, mask=mk, other=0.0).to(tl.float32)
    act = tl.sigmoid(sc)
    biased = act + bias
    biased = tl.where(mk, biased, -float("inf"))
    biased = tl.where(biased == biased, biased, -1e30)
    ok = tl.arange(0, BTK)
    sel_v = tl.zeros([BTK], dtype=tl.float32)
    sel_i = tl.zeros([BTK], dtype=tl.int32)
    cur = biased
    rem = mk
    for k in tl.static_range(TOPK):
        mx = tl.max(cur, axis=0)
        ism = rem & (cur == mx)
        win = tl.min(tl.where(ism, offs, E + 1), axis=0).to(tl.int32)
        wa = tl.sum(tl.where(offs == win, act, 0.0), axis=0)
        sel_v = tl.where(ok == k, wa, sel_v)
        sel_i = tl.where(ok == k, win, sel_i)
        rem = rem & (offs != win)
        cur = tl.where(rem, cur, -float("inf"))
    tot = tl.sum(tl.where(ok < TOPK, sel_v, 0.0), axis=0)
    norm = tl.where(tot > 0.0, tot, 1.0)
    sel_v = sel_v / norm
    if APPLY_SCALE:
        sel_v = sel_v * scale
    km = ok < TOPK
    tl.store(w_ptr + m * TOPK + ok, sel_v, mask=km)
    tl.store(i_ptr + m * TOPK + ok, sel_i, mask=km)


def skinny_route(x, gate_w, bias, topk, scale, apply_scale, splitk=32, rb=16, bk=64, warps=4,
                 quant=False, qs=6):
    """Router logits (split-K) + fused reduce/gate. Returns (w fp32, ids int32, logits fp32),
    plus (xq fp8 [M, K], sx fp32 [M, K/128]) 1x128 quant of x when quant=True."""
    M, K = x.shape
    E = gate_w.shape[0]
    assert K % (splitk * bk) == 0 and E % rb == 0
    MP = max(16, triton.next_power_of_2(M))
    dev = x.device
    part = torch.empty((splitk, M, E), dtype=torch.float32, device=dev)
    logits = torch.empty((M, E), dtype=torch.float32, device=dev)
    w = torch.empty((M, topk), dtype=torch.float32, device=dev)
    ids = torch.empty((M, topk), dtype=torch.int32, device=dev)
    _skinny_part_kernel[(E // rb, splitk)](x, gate_w, part, M, N=E, K=K, RB=rb, BK=bk,
                                          KPER=K // splitk, MP=MP, num_warps=warps, num_stages=1)
    if quant:
        xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
        sx = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
        _skinny_gate_kernel[(M, qs)](part, bias, logits, w, ids, M, float(scale), E=E,
                                     BE=triton.next_power_of_2(E), SPLITK=splitk,
                                     SPP=triton.next_power_of_2(splitk), TOPK=topk,
                                     BTK=triton.next_power_of_2(topk), APPLY_SCALE=apply_scale,
                                     x_ptr=x, xq_ptr=xq, sx_ptr=sx, K=K, QS=qs, QUANT=True,
                                     num_warps=4)
        return w, ids, logits, xq, sx
    _skinny_gate_kernel[(M,)](part, bias, logits, w, ids, M, float(scale), E=E,
                              BE=triton.next_power_of_2(E), SPLITK=splitk,
                              SPP=triton.next_power_of_2(splitk), TOPK=topk,
                              BTK=triton.next_power_of_2(topk), APPLY_SCALE=apply_scale,
                              num_warps=4)
    return w, ids, logits


@triton.jit
def _down_add_kernel(a_ptr, w_ptr, r_ptr, o_ptr, M, N: tl.constexpr, K: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):
    # o = bf16(a @ w^T) + r (bf16 add as in `routed += shared`), small K (one K tile)
    pn = tl.program_id(0)
    n = pn * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    m = tl.arange(0, MP)
    mm = m < M
    km = k < K
    w = tl.load(w_ptr + n[:, None] * K + k[None, :], mask=km[None, :], other=0.0)
    a = tl.load(a_ptr + m[:, None] * K + k[None, :], mask=mm[:, None] & km[None, :], other=0.0)
    acc = tl.dot(a, tl.trans(w))
    offs = m[:, None] * N + n[None, :]
    r = tl.load(r_ptr + offs, mask=mm[:, None], other=0.0).to(tl.float32)
    y = acc.to(tl.bfloat16).to(tl.float32) + r
    tl.store(o_ptr + offs, y.to(tl.bfloat16), mask=mm[:, None])


def down_add_(a, w, r, bn=32, warps=4):
    """r += a @ w^T in place (bf16), for small M and small K (<= 256). Returns r."""
    M, K = a.shape
    N = w.shape[0]
    assert N % bn == 0 and K <= 256 and r.is_contiguous() and r.shape == (M, N)
    MP = max(16, triton.next_power_of_2(M))
    _down_add_kernel[(N // bn,)](a, w, r, r, M, N=N, K=K, BN=bn,
                                 BK=max(16, triton.next_power_of_2(K)), MP=MP, num_warps=warps)
    return r
