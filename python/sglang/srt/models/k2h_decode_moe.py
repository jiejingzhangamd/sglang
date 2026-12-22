"""Small-batch (decode) routed-expert MoE for block-fp8 (128x128) weights in the
AITER (16,16)-preshuffled layout, with expert parallelism handled in-kernel.

Two Triton kernels replace sort / quant / stage1 / act / quant / stage2 / memset:
  up:   h[s, n]   = silu(g) * u,  g/u = W13[e] . fp8q(x[m])   (per-128 dynamic act quant)
  down: out[m, k] = sum_s w[s] * (W2[e] . fp8q(h[s]))
Numerics follow the W8A8 block-scale path: activations are quantized per token per
128-wide group (scale = amax / 448), dot products accumulate in fp32 and are scaled
by act_scale * weight_block_scale.

Layout note: for 1-byte weights the (16,16) preshuffle stores every 16-row x 128-col
tile as one contiguous 2 KiB block ordered [j=8][row=16][ki=16] with col = 16*j + ki,
at byte offset (row_block * (K / 32) + col_block * 4) * 512.
"""

import torch
import triton
import triton.language as tl

DECODE_MOE_MAX_TOKENS = 8


@triton.jit
def _tile_dot(wbase, row_block, col_block, KB: tl.constexpr, q3):
    # q3: [8, 1, 16] fp32 activations for one 128-col block -> returns [16] row sums
    j = tl.arange(0, 8)
    r = tl.arange(0, 16)
    ki = tl.arange(0, 16)
    off = (row_block * KB + col_block * 4).to(tl.int64) * 512
    w = tl.load(wbase + off + j[:, None, None] * 256 + r[None, :, None] * 16 + ki[None, None, :])
    return tl.sum(tl.sum(w.to(tl.float32) * q3, axis=2), axis=0)


@triton.jit
def _quant_block(ptr):
    # load 128 bf16 as [8, 16], per-block fp8 quant (amax / 448); returns ([8,1,16] q, scale)
    j = tl.arange(0, 8)
    ki = tl.arange(0, 16)
    v = tl.load(ptr + j[:, None] * 16 + ki[None, :]).to(tl.float32)
    sc = tl.maximum(tl.max(tl.max(tl.abs(v), axis=1), axis=0) / 448.0, 1e-10)
    q = (v / sc).to(tl.float8e4nv).to(tl.float32)
    return tl.reshape(q, (8, 1, 16)), sc


@triton.jit
def _quant_blocks(ptr, KC: tl.constexpr):
    # KC consecutive 128-blocks as [KC, 8, 16]; per-block fp8 quant -> ([KC,8,1,16] q, [KC] scale)
    c = tl.arange(0, KC)
    j = tl.arange(0, 8)
    ki = tl.arange(0, 16)
    v = tl.load(ptr + c[:, None, None] * 128 + j[None, :, None] * 16 + ki[None, None, :]).to(tl.float32)
    sc = tl.maximum(tl.max(tl.max(tl.abs(v), axis=2), axis=1) / 448.0, 1e-10)
    q = (v / sc[:, None, None]).to(tl.float8e4nv).to(tl.float32)
    return tl.reshape(q, (KC, 8, 1, 16)), sc


@triton.jit
def _tiles_dot(wbase, row_block, col_block0, KB: tl.constexpr, KC: tl.constexpr, q4, sc):
    # KC consecutive 128-col tiles of a 16-row block; q4 [KC,8,1,16]; sc [KC] combined scales
    c = tl.arange(0, KC)
    j = tl.arange(0, 8)
    r = tl.arange(0, 16)
    ki = tl.arange(0, 16)
    off = (row_block * KB + col_block0 * 4).to(tl.int64) * 512
    w = tl.load(wbase + off + c[:, None, None, None] * 2048 + j[None, :, None, None] * 256
                + r[None, None, :, None] * 16 + ki[None, None, None, :])
    part = tl.sum(tl.sum(w.to(tl.float32) * q4, axis=3), axis=1)  # [KC, 16]
    return tl.sum(part * sc[:, None], axis=0)


@triton.jit
def _moe_up_kernel_kc(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, h_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, KC: tl.constexpr,
):
    s = tl.program_id(0)
    rb = tl.program_id(1)
    e = tl.load(ids_ptr + s) - e0
    if (e < 0) | (e >= EL):
        return
    m = s // TOPK
    KB: tl.constexpr = K // 32
    SK: tl.constexpr = K // 128
    wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
    sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
    rb_u = rb + N // 16
    acc_g = tl.zeros([16], dtype=tl.float32)
    acc_u = tl.zeros([16], dtype=tl.float32)
    cc = tl.arange(0, KC)
    for kb0 in range(0, SK, KC):
        q4, sx = _quant_blocks(x_ptr + m * K + kb0 * 128, KC)
        sg = tl.load(sbase + (rb // 8) * SK + kb0 + cc)
        su = tl.load(sbase + (rb_u // 8) * SK + kb0 + cc)
        acc_g += _tiles_dot(wbase, rb, kb0, KB, KC, q4, sx * sg)
        acc_u += _tiles_dot(wbase, rb_u, kb0, KB, KC, q4, sx * su)
    h = acc_g / (1.0 + tl.exp(-acc_g)) * acc_u
    tl.store(h_ptr + s * N + rb * 16 + tl.arange(0, 16), h.to(tl.bfloat16))


@triton.jit
def _moe_up_kernel_sk(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, h_ptr, gu_ptr, cnt_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, KC: tl.constexpr, SPLITK: tl.constexpr,
):
    # split-K over SPLITK programs; partial g/u summed with fp32 atomics into a persistent
    # zeroed buffer; the last arriving program applies silu*mul, stores h and re-zeroes.
    s = tl.program_id(0)
    rb = tl.program_id(1)
    ks = tl.program_id(2)
    e = tl.load(ids_ptr + s) - e0
    if (e < 0) | (e >= EL):
        return
    m = s // TOPK
    KB: tl.constexpr = K // 32
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
    sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
    rb_u = rb + N // 16
    acc_g = tl.zeros([16], dtype=tl.float32)
    acc_u = tl.zeros([16], dtype=tl.float32)
    cc = tl.arange(0, KC)
    for kb0 in range(ks * PER, ks * PER + PER, KC):
        q4, sx = _quant_blocks(x_ptr + m * K + kb0 * 128, KC)
        sg = tl.load(sbase + (rb // 8) * SK + kb0 + cc)
        su = tl.load(sbase + (rb_u // 8) * SK + kb0 + cc)
        acc_g += _tiles_dot(wbase, rb, kb0, KB, KC, q4, sx * sg)
        acc_u += _tiles_dot(wbase, rb_u, kb0, KB, KC, q4, sx * su)
    r = tl.arange(0, 16)
    gptr = gu_ptr + s * (2 * N) + rb * 16 + r
    tl.atomic_add(gptr, acc_g, sem="relaxed")
    tl.atomic_add(gptr + N, acc_u, sem="relaxed")
    done = tl.atomic_add(cnt_ptr + s * (N // 16) + rb, 1, sem="acq_rel")
    if done == SPLITK - 1:
        z = tl.zeros([16], dtype=tl.float32)
        g = tl.atomic_add(gptr, z, sem="acq_rel")
        u = tl.atomic_add(gptr + N, z, sem="acq_rel")
        h = g / (1.0 + tl.exp(-g)) * u
        tl.store(h_ptr + s * N + rb * 16 + r, h.to(tl.bfloat16))
        tl.store(gptr, z)
        tl.store(gptr + N, z)
        tl.store(cnt_ptr + s * (N // 16) + rb, 0)


@triton.jit
def _moe_up_part_kernel(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, part_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, KC: tl.constexpr, SPLITK: tl.constexpr,
):
    # writes un-activated fp32 partial sums part[s, ks, 0:2N] (gate | up)
    s = tl.program_id(0)
    rb = tl.program_id(1)
    ks = tl.program_id(2)
    e = tl.load(ids_ptr + s) - e0
    if (e < 0) | (e >= EL):
        return
    m = s // TOPK
    KB: tl.constexpr = K // 32
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
    sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
    rb_u = rb + N // 16
    acc_g = tl.zeros([16], dtype=tl.float32)
    acc_u = tl.zeros([16], dtype=tl.float32)
    cc = tl.arange(0, KC)
    for kb0 in range(ks * PER, ks * PER + PER, KC):
        q4, sx = _quant_blocks(x_ptr + m * K + kb0 * 128, KC)
        sg = tl.load(sbase + (rb // 8) * SK + kb0 + cc)
        su = tl.load(sbase + (rb_u // 8) * SK + kb0 + cc)
        acc_g += _tiles_dot(wbase, rb, kb0, KB, KC, q4, sx * sg)
        acc_u += _tiles_dot(wbase, rb_u, kb0, KB, KC, q4, sx * su)
    r = tl.arange(0, 16)
    pbase = part_ptr + (s * SPLITK + ks) * (2 * N) + rb * 16 + r
    tl.store(pbase, acc_g)
    tl.store(pbase + N, acc_u)


@triton.jit
def _act_quant_block(part_ptr, s, g, N: tl.constexpr, SPLITK: tl.constexpr):
    # sum SPLITK partials for 128 cols of gate/up, silu*mul -> bf16 round -> fp8 quant
    j = tl.arange(0, 8)
    ki = tl.arange(0, 16)
    col = g * 128 + j[:, None] * 16 + ki[None, :]
    gs = tl.zeros([8, 16], dtype=tl.float32)
    us = tl.zeros([8, 16], dtype=tl.float32)
    for ks in tl.static_range(SPLITK):
        base = part_ptr + (s * SPLITK + ks) * (2 * N)
        gs += tl.load(base + col)
        us += tl.load(base + N + col)
    v = (gs / (1.0 + tl.exp(-gs)) * us).to(tl.bfloat16).to(tl.float32)
    sc = tl.maximum(tl.max(tl.max(tl.abs(v), axis=1), axis=0) / 448.0, 1e-10)
    q = (v / sc).to(tl.float8e4nv).to(tl.float32)
    return tl.reshape(q, (8, 1, 16)), sc


@triton.jit
def _moe_down_part_kernel(
    part_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, out_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, SPLITK: tl.constexpr,
):
    m = tl.program_id(0)
    rb = tl.program_id(1)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    acc = tl.zeros([16], dtype=tl.float32)
    for j in range(0, TOPK):
        s = m * TOPK + j
        e = tl.load(ids_ptr + s) - e0
        if (e >= 0) & (e < EL):
            wt = tl.load(wt_ptr + s)
            wbase = w2_ptr + e.to(tl.int64) * (K * N)
            sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
            part = tl.zeros([16], dtype=tl.float32)
            for g in range(0, SN):
                q3, sh = _act_quant_block(part_ptr, s, g, N, SPLITK)
                sw = tl.load(sbase + (rb // 8) * SN + g)
                part += _tile_dot(wbase, rb, g, NB, q3) * (sh * sw)
            acc += wt * part
    tl.store(out_ptr + m * K + rb * 16 + tl.arange(0, 16), acc.to(tl.bfloat16))


@triton.jit
def _moe_up_kernel(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, h_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
):
    s = tl.program_id(0)
    rb = tl.program_id(1)  # 16-row block of the gate half
    e = tl.load(ids_ptr + s) - e0
    if (e < 0) | (e >= EL):
        return
    m = s // TOPK
    KB: tl.constexpr = K // 32
    SK: tl.constexpr = K // 128
    wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
    sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
    rb_u = rb + N // 16
    acc_g = tl.zeros([16], dtype=tl.float32)
    acc_u = tl.zeros([16], dtype=tl.float32)
    for kb in range(0, SK):
        q3, sx = _quant_block(x_ptr + m * K + kb * 128)
        sg = tl.load(sbase + (rb // 8) * SK + kb)
        su = tl.load(sbase + (rb_u // 8) * SK + kb)
        acc_g += _tile_dot(wbase, rb, kb, KB, q3) * (sx * sg)
        acc_u += _tile_dot(wbase, rb_u, kb, KB, q3) * (sx * su)
    h = acc_g / (1.0 + tl.exp(-acc_g)) * acc_u
    tl.store(h_ptr + s * N + rb * 16 + tl.arange(0, 16), h.to(tl.bfloat16))


@triton.jit
def _moe_down_kernel(
    h_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, out_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
):
    m = tl.program_id(0)
    rb = tl.program_id(1)  # 16-row block of the output (K rows of W2)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    acc = tl.zeros([16], dtype=tl.float32)
    for j in range(0, TOPK):
        s = m * TOPK + j
        e = tl.load(ids_ptr + s) - e0
        if (e >= 0) & (e < EL):
            wt = tl.load(wt_ptr + s)
            wbase = w2_ptr + e.to(tl.int64) * (K * N)
            sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
            part = tl.zeros([16], dtype=tl.float32)
            for g in range(0, SN):
                q3, sh = _quant_block(h_ptr + s * N + g * 128)
                sw = tl.load(sbase + (rb // 8) * SN + g)
                part += _tile_dot(wbase, rb, g, NB, q3) * (sh * sw)
            acc += wt * part
    tl.store(out_ptr + m * K + rb * 16 + tl.arange(0, 16), acc.to(tl.bfloat16))


def decode_moe_split(x, topk_ids, topk_weights, w13, s13, w2, s2, e0, splitk=2, kc=8,
                     up_warps=4, down_warps=1):
    M, K = x.shape
    TOPK = topk_ids.shape[1]
    EL, N2, _ = w13.shape
    N = N2 // 2
    SK = K // 128
    assert N % 128 == 0 and SK % (splitk * kc) == 0
    ids = topk_ids.to(torch.int32).contiguous()
    wts = topk_weights.to(torch.float32).contiguous()
    part = torch.empty((M * TOPK, splitk, 2 * N), dtype=torch.float32, device=x.device)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    _moe_up_part_kernel[(M * TOPK, N // 16, splitk)](
        x.contiguous(), ids, w13, s13, part, e0, EL,
        TOPK=TOPK, K=K, N=N, KC=kc, SPLITK=splitk, num_warps=up_warps,
    )
    _moe_down_part_kernel[(M, K // 16)](
        part, ids, wts, w2, s2, out, e0, EL,
        TOPK=TOPK, K=K, N=N, SPLITK=splitk, num_warps=down_warps,
    )
    return out


def decode_moe(x, topk_ids, topk_weights, w13, s13, w2, s2, e0, up_warps=1, down_warps=1):
    """x [M,K] bf16; topk_ids [M,TOPK] global ids; topk_weights [M,TOPK];
    w13 [EL,2N,K] fp8 (16,16)-shuffled; s13 [EL,2N/128,K/128] fp32;
    w2 [EL,K,N] fp8 shuffled; s2 [EL,K/128,N/128] fp32; e0 = first local global id."""
    M, K = x.shape
    TOPK = topk_ids.shape[1]
    EL, N2, _ = w13.shape
    N = N2 // 2
    assert N % 128 == 0 and K % 128 == 0
    ids = topk_ids.to(torch.int32).contiguous()
    wts = topk_weights.to(torch.float32).contiguous()
    h = torch.empty((M * TOPK, N), dtype=torch.bfloat16, device=x.device)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    _moe_up_kernel[(M * TOPK, N // 16)](
        x.contiguous(), ids, w13, s13, h, e0, EL,
        TOPK=TOPK, K=K, N=N, num_warps=up_warps,
    )
    _moe_down_kernel[(M, K // 16)](
        h, ids, wts, w2, s2, out, e0, EL,
        TOPK=TOPK, K=K, N=N, num_warps=down_warps,
    )
    return out


# ---------------------------------------------------------------- MFMA (tl.dot) variants
@triton.jit
def _wtile_offsets(RB: tl.constexpr):
    # [RB, 128] byte offsets inside a run of RB/16 consecutive 16-row tiles of one 128-col block,
    # relative to the first tile; row-block stride is added by the caller.
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    return (r[:, None] // 16) * 0 + (c[None, :] // 16) * 256 + (r[:, None] % 16) * 16 + (c[None, :] % 16)


@triton.jit
def _load_wtile(wbase, row0, kb, KB: tl.constexpr, RB: tl.constexpr):
    # rows row0..row0+RB of a (16,16)-shuffled fp8 matrix, cols kb*128..+128 -> [RB,128] fp8
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    rbk = (row0 // 16 + r // 16).to(tl.int64)
    off = (rbk[:, None] * KB + kb * 4) * 512 + (c[None, :] // 16) * 256 + (r[:, None] % 16) * 16 + (c[None, :] % 16)
    return tl.load(wbase + off)


@triton.jit
def _xq_col(ptr):
    # 128 bf16 -> fp8 quant column [128,16] (only col 0 non-zero) and scale
    c = tl.arange(0, 128)
    v = tl.load(ptr + c).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
    q = v / sc
    n = tl.arange(0, 16)
    qb = tl.where(n[None, :] == 0, q[:, None], 0.0).to(tl.float8e4nv)
    return qb, sc


@triton.jit
def _moe_up_dot_kernel(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, part_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, RB: tl.constexpr, SPLITK: tl.constexpr,
):
    s = tl.program_id(0)
    pb = tl.program_id(1)
    ks = tl.program_id(2)
    e = tl.load(ids_ptr + s) - e0
    if (e < 0) | (e >= EL):
        return
    m = s // TOPK
    KB: tl.constexpr = K // 32
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
    sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
    row_g = pb * RB
    row_u = row_g + N
    acc_g = tl.zeros([RB, 16], dtype=tl.float32)
    acc_u = tl.zeros([RB, 16], dtype=tl.float32)
    for kb in range(ks * PER, ks * PER + PER):
        xq, sx = _xq_col(x_ptr + m * K + kb * 128)
        wg = _load_wtile(wbase, row_g, kb, KB, RB)
        wu = _load_wtile(wbase, row_u, kb, KB, RB)
        sg = tl.load(sbase + (row_g // 128) * SK + kb)
        su = tl.load(sbase + (row_u // 128) * SK + kb)
        acc_g += tl.dot(wg, xq) * (sx * sg)
        acc_u += tl.dot(wu, xq) * (sx * su)
    r = tl.arange(0, RB)
    pbase = part_ptr + (s * SPLITK + ks) * (2 * N) + row_g + r
    tl.store(pbase, tl.sum(acc_g, axis=1))
    tl.store(pbase + N, tl.sum(acc_u, axis=1))


@triton.jit
def _hq_col(part_ptr, s, g, N: tl.constexpr, SPLITK: tl.constexpr):
    c = g * 128 + tl.arange(0, 128)
    gs = tl.zeros([128], dtype=tl.float32)
    us = tl.zeros([128], dtype=tl.float32)
    for ks in tl.static_range(SPLITK):
        base = part_ptr + (s * SPLITK + ks) * (2 * N)
        gs += tl.load(base + c)
        us += tl.load(base + N + c)
    v = (gs / (1.0 + tl.exp(-gs)) * us).to(tl.bfloat16).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
    n = tl.arange(0, 16)
    qb = tl.where(n[None, :] == 0, (v / sc)[:, None], 0.0).to(tl.float8e4nv)
    return qb, sc


@triton.jit
def _moe_down_dot_kernel(
    part_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, out_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, RB: tl.constexpr, SPLITK: tl.constexpr,
):
    m = tl.program_id(0)
    pb = tl.program_id(1)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    row0 = pb * RB
    acc = tl.zeros([RB, 16], dtype=tl.float32)
    for j in range(0, TOPK):
        s = m * TOPK + j
        e = tl.load(ids_ptr + s) - e0
        if (e >= 0) & (e < EL):
            wt = tl.load(wt_ptr + s)
            wbase = w2_ptr + e.to(tl.int64) * (K * N)
            sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
            for g in range(0, SN):
                hq, sh = _hq_col(part_ptr, s, g, N, SPLITK)
                w = _load_wtile(wbase, row0, g, NB, RB)
                sw = tl.load(sbase + (row0 // 128) * SN + g)
                acc += tl.dot(w, hq) * (sh * sw * wt)
    tl.store(out_ptr + m * K + row0 + tl.arange(0, RB), tl.sum(acc, axis=1).to(tl.bfloat16))


def decode_moe_dot(x, topk_ids, topk_weights, w13, s13, w2, s2, e0, splitk=3, rb_up=32, rb_dn=32,
                   up_warps=4, down_warps=4, up_stages=1, down_stages=1):
    M, K = x.shape
    TOPK = topk_ids.shape[1]
    EL, N2, _ = w13.shape
    N = N2 // 2
    SK = K // 128
    assert N % rb_up == 0 and SK % splitk == 0 and K % rb_dn == 0
    ids = topk_ids.to(torch.int32).contiguous()
    wts = topk_weights.to(torch.float32).contiguous()
    part = torch.empty((M * TOPK, splitk, 2 * N), dtype=torch.float32, device=x.device)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    _moe_up_dot_kernel[(M * TOPK, N // rb_up, splitk)](
        x.contiguous(), ids, w13, s13, part, e0, EL,
        TOPK=TOPK, K=K, N=N, RB=rb_up, SPLITK=splitk, num_warps=up_warps, num_stages=up_stages,
    )
    _moe_down_dot_kernel[(M, K // rb_dn)](
        part, ids, wts, w2, s2, out, e0, EL,
        TOPK=TOPK, K=K, N=N, RB=rb_dn, SPLITK=splitk, num_warps=down_warps, num_stages=down_stages,
    )
    return out


@triton.jit
def _noop_kernel(p):
    pass


@triton.jit
def _moe_mid_kernel(part_ptr, ids_ptr, hq_ptr, hs_ptr, e0, EL,
                    N: tl.constexpr, SPLITK: tl.constexpr, SPP: tl.constexpr):
    # sum split-K partials, silu*mul, bf16 round, per-128 fp8 quant -> hq [S,N] fp8, hs [S,N/128]
    s = tl.program_id(0)
    g = tl.program_id(1)
    e = tl.load(ids_ptr + s) - e0
    if (e < 0) | (e >= EL):
        return
    k = tl.arange(0, SPP)
    c = g * 128 + tl.arange(0, 128)
    base = part_ptr + s * SPLITK * (2 * N)
    msk = (k < SPLITK)[:, None]
    gs = tl.sum(tl.load(base + k[:, None] * (2 * N) + c[None, :], mask=msk, other=0.0), axis=0)
    us = tl.sum(tl.load(base + k[:, None] * (2 * N) + N + c[None, :], mask=msk, other=0.0), axis=0)
    v = (gs / (1.0 + tl.exp(-gs)) * us).to(tl.bfloat16).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
    tl.store(hq_ptr + s * N + c, (v / sc).to(tl.float8e4nv))
    tl.store(hs_ptr + s * (N // 128) + g, sc)


@triton.jit
def _moe_down_hq_kernel(
    hq_ptr, hs_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, out_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, RB: tl.constexpr,
):
    m = tl.program_id(0)
    pb = tl.program_id(1)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    row0 = pb * RB
    acc = tl.zeros([RB, 16], dtype=tl.float32)
    n = tl.arange(0, 16)
    c = tl.arange(0, 128)
    for j in range(0, TOPK):
        s = m * TOPK + j
        e = tl.load(ids_ptr + s) - e0
        if (e >= 0) & (e < EL):
            wt = tl.load(wt_ptr + s)
            wbase = w2_ptr + e.to(tl.int64) * (K * N)
            sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
            for g in range(0, SN):
                hv = tl.load(hq_ptr + s * N + g * 128 + c)
                hq = tl.where(n[None, :] == 0, hv[:, None], tl.zeros([128, 16], dtype=tl.float8e4nv))
                sh = tl.load(hs_ptr + s * SN + g)
                w = _load_wtile(wbase, row0, g, NB, RB)
                sw = tl.load(sbase + (row0 // 128) * SN + g)
                acc += tl.dot(w, hq) * (sh * sw * wt)
    tl.store(out_ptr + m * K + row0 + tl.arange(0, RB), tl.sum(acc, axis=1).to(tl.bfloat16))


def decode_moe3(x, topk_ids, topk_weights, w13, s13, w2, s2, e0, splitk=12, rb_up=32, rb_dn=32,
                up_warps=2, down_warps=2, up_stages=2, down_stages=2, parts=False):
    M, K = x.shape
    TOPK = topk_ids.shape[1]
    EL, N2, _ = w13.shape
    N = N2 // 2
    SK = K // 128
    S = M * TOPK
    assert N % rb_up == 0 and SK % splitk == 0 and K % rb_dn == 0
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    wts = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    part = torch.empty((S, splitk, 2 * N), dtype=torch.float32, device=x.device)
    hq = torch.empty((S, N), dtype=torch.float8_e4m3fn, device=x.device)
    hs = torch.empty((S, N // 128), dtype=torch.float32, device=x.device)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=x.device)
    _moe_up_dot_kernel[(S, N // rb_up, splitk)](
        x, ids, w13, s13, part, e0, EL,
        TOPK=TOPK, K=K, N=N, RB=rb_up, SPLITK=splitk, num_warps=up_warps, num_stages=up_stages,
    )
    _moe_mid_kernel[(S, N // 128)](part, ids, hq, hs, e0, EL, N=N, SPLITK=splitk,
                                   SPP=triton.next_power_of_2(splitk), num_warps=2)
    _moe_down_hq_kernel[(M, K // rb_dn)](
        hq, hs, ids, wts, w2, s2, out, e0, EL,
        TOPK=TOPK, K=K, N=N, RB=rb_dn, num_warps=down_warps, num_stages=down_stages,
    )
    return out


# ------------------------------------------------- fused routed + shared expert (decode)
@triton.jit
def _fz_up_kernel(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, sgu_ptr, part_ptr,
    e0, EL, M,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr,
    RB: tl.constexpr, SPLITK: tl.constexpr,
):
    # slots [0, M*TOPK): routed (fp8 block-scaled, shuffled); [M*TOPK, M*TOPK+M): shared (bf16)
    s = tl.program_id(0)
    pb = tl.program_id(1)
    ks = tl.program_id(2)
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    row_g = pb * RB
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    n = tl.arange(0, 16)
    pbase = part_ptr + (s * SPLITK + ks) * (2 * N) + row_g + r
    if s < M * TOPK:
        e = tl.load(ids_ptr + s) - e0
        if (e < 0) | (e >= EL):
            return
        m = s // TOPK
        KB: tl.constexpr = K // 32
        wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
        sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
        row_u = row_g + N
        acc_g = tl.zeros([RB, 16], dtype=tl.float32)
        acc_u = tl.zeros([RB, 16], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xq, sx = _xq_col(x_ptr + m * K + kb * 128)
            wg = _load_wtile(wbase, row_g, kb, KB, RB)
            wu = _load_wtile(wbase, row_u, kb, KB, RB)
            sg = tl.load(sbase + (row_g // 128) * SK + kb)
            su = tl.load(sbase + (row_u // 128) * SK + kb)
            acc_g += tl.dot(wg, xq) * (sx * sg)
            acc_u += tl.dot(wu, xq) * (sx * su)
        tl.store(pbase, tl.sum(acc_g, axis=1))
        tl.store(pbase + N, tl.sum(acc_u, axis=1))
    else:
        if row_g >= NS:
            return
        m = s - M * TOPK
        rmask = (row_g + r) < NS
        acc_g = tl.zeros([RB, 16], dtype=tl.float32)
        acc_u = tl.zeros([RB, 16], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xv = tl.load(x_ptr + m * K + kb * 128 + c)
            xb = tl.where(n[None, :] == 0, xv[:, None], tl.zeros([128, 16], dtype=tl.bfloat16))
            woff = (row_g + r)[:, None].to(tl.int64) * K + kb * 128 + c[None, :]
            wg = tl.load(sgu_ptr + woff, mask=rmask[:, None], other=0.0)
            wu = tl.load(sgu_ptr + NS * K + woff, mask=rmask[:, None], other=0.0)
            acc_g += tl.dot(wg, xb)
            acc_u += tl.dot(wu, xb)
        tl.store(pbase, tl.sum(acc_g, axis=1), mask=rmask)
        tl.store(pbase + N, tl.sum(acc_u, axis=1), mask=rmask)


@triton.jit
def _fz_up2_kernel(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, sgu_ptr, part_ptr,
    e0, EL, M,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr,
    RB: tl.constexpr, SPLITK: tl.constexpr,
):
    # slots [0, M*TOPK): routed (fp8 block-scaled, shuffled); [M*TOPK, M*TOPK+M): shared (bf16)
    s = tl.program_id(0)
    pb = tl.program_id(1)
    ks = tl.program_id(2)
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    row_g = pb * RB
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    n = tl.arange(0, 16)
    pbase = part_ptr + (s * SPLITK + ks) * (2 * N) + row_g + r
    if s < M * TOPK:
        e = tl.load(ids_ptr + s) - e0
        if (e < 0) | (e >= EL):
            return
        m = s // TOPK
        KB: tl.constexpr = K // 32
        wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
        sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
        row_u = row_g + N
        acc_g = tl.zeros([RB, 16], dtype=tl.float32)
        acc_u = tl.zeros([RB, 16], dtype=tl.float32)
        for kk in tl.static_range(PER):
            kb = ks * PER + kk
            xq, sx = _xq_col(x_ptr + m * K + kb * 128)
            wg = _load_wtile(wbase, row_g, kb, KB, RB)
            wu = _load_wtile(wbase, row_u, kb, KB, RB)
            sg = tl.load(sbase + (row_g // 128) * SK + kb)
            su = tl.load(sbase + (row_u // 128) * SK + kb)
            acc_g += tl.dot(wg, xq) * (sx * sg)
            acc_u += tl.dot(wu, xq) * (sx * su)
        tl.store(pbase, tl.sum(acc_g, axis=1))
        tl.store(pbase + N, tl.sum(acc_u, axis=1))
    else:
        if row_g >= NS:
            return
        m = s - M * TOPK
        rmask = (row_g + r) < NS
        acc_g = tl.zeros([RB, 16], dtype=tl.float32)
        acc_u = tl.zeros([RB, 16], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xv = tl.load(x_ptr + m * K + kb * 128 + c)
            xb = tl.where(n[None, :] == 0, xv[:, None], tl.zeros([128, 16], dtype=tl.bfloat16))
            woff = (row_g + r)[:, None].to(tl.int64) * K + kb * 128 + c[None, :]
            wg = tl.load(sgu_ptr + woff, mask=rmask[:, None], other=0.0)
            wu = tl.load(sgu_ptr + NS * K + woff, mask=rmask[:, None], other=0.0)
            acc_g += tl.dot(wg, xb)
            acc_u += tl.dot(wu, xb)
        tl.store(pbase, tl.sum(acc_g, axis=1), mask=rmask)
        tl.store(pbase + N, tl.sum(acc_u, axis=1), mask=rmask)


@triton.jit
def _fz_mid_kernel(part_ptr, ids_ptr, hq_ptr, hs_ptr, hb_ptr, e0, EL, M,
                   TOPK: tl.constexpr, N: tl.constexpr, NS: tl.constexpr,
                   SPLITK: tl.constexpr, SPP: tl.constexpr):
    s = tl.program_id(0)
    g = tl.program_id(1)
    k = tl.arange(0, SPP)
    c = g * 128 + tl.arange(0, 128)
    base = part_ptr + s * SPLITK * (2 * N)
    if s < M * TOPK:
        e = tl.load(ids_ptr + s) - e0
        if (e < 0) | (e >= EL):
            return
        msk = (k < SPLITK)[:, None]
        gs = tl.sum(tl.load(base + k[:, None] * (2 * N) + c[None, :], mask=msk, other=0.0), axis=0)
        us = tl.sum(tl.load(base + k[:, None] * (2 * N) + N + c[None, :], mask=msk, other=0.0), axis=0)
        v = (gs / (1.0 + tl.exp(-gs)) * us).to(tl.bfloat16).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
        tl.store(hq_ptr + s * N + c, (v / sc).to(tl.float8e4nv))
        tl.store(hs_ptr + s * (N // 128) + g, sc)
    else:
        if g * 128 >= NS:
            return
        m = s - M * TOPK
        cm = c < NS
        msk2 = (k < SPLITK)[:, None] & cm[None, :]
        # shared: gate_up output is bf16 in the reference path, so round each half first
        gs2 = tl.sum(tl.load(base + k[:, None] * (2 * N) + c[None, :], mask=msk2, other=0.0), axis=0)
        us2 = tl.sum(tl.load(base + k[:, None] * (2 * N) + N + c[None, :], mask=msk2, other=0.0), axis=0)
        gs = gs2.to(tl.bfloat16).to(tl.float32)
        us = us2.to(tl.bfloat16).to(tl.float32)
        v2 = gs / (1.0 + tl.exp(-gs)) * us
        tl.store(hb_ptr + m * NS + c, v2.to(tl.bfloat16), mask=cm)


@triton.jit
def _fz_down_kernel(
    hq_ptr, hs_ptr, hb_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, sd_ptr, out_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr,
    RB: tl.constexpr,
):
    m = tl.program_id(0)
    pb = tl.program_id(1)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    row0 = pb * RB
    r = tl.arange(0, RB)
    acc = tl.zeros([RB, 16], dtype=tl.float32)
    n = tl.arange(0, 16)
    c = tl.arange(0, 128)
    for j in range(0, TOPK):
        s = m * TOPK + j
        e = tl.load(ids_ptr + s) - e0
        if (e >= 0) & (e < EL):
            wt = tl.load(wt_ptr + s)
            wbase = w2_ptr + e.to(tl.int64) * (K * N)
            sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
            for g in range(0, SN):
                hv = tl.load(hq_ptr + s * N + g * 128 + c)
                hq = tl.where(n[None, :] == 0, hv[:, None], tl.zeros([128, 16], dtype=tl.float8e4nv))
                sh = tl.load(hs_ptr + s * SN + g)
                w = _load_wtile(wbase, row0, g, NB, RB)
                sw = tl.load(sbase + (row0 // 128) * SN + g)
                acc += tl.dot(w, hq) * (sh * sw * wt)
    if NS > 0:
        cs = tl.arange(0, NSP)
        cm = cs < NS
        hv = tl.load(hb_ptr + m * NS + cs, mask=cm, other=0.0)
        hb = tl.where(n[None, :] == 0, hv[:, None], tl.zeros([NSP, 16], dtype=tl.bfloat16))
        w = tl.load(sd_ptr + (row0 + r)[:, None].to(tl.int64) * NS + cs[None, :], mask=cm[None, :], other=0.0)
        # reference rounds the shared down output to bf16 before the add
        sacc = tl.dot(w, hb)
        acc = acc.to(tl.bfloat16).to(tl.float32) + sacc.to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + m * K + row0 + r, tl.sum(acc, axis=1).to(tl.bfloat16))


@triton.jit
def _fz_down2_kernel(
    hq_ptr, hs_ptr, hb_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, sd_ptr, out_ptr,
    e0, EL,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr,
    RB: tl.constexpr,
):
    m = tl.program_id(0)
    pb = tl.program_id(1)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    row0 = pb * RB
    r = tl.arange(0, RB)
    acc = tl.zeros([RB, 16], dtype=tl.float32)
    n = tl.arange(0, 16)
    c = tl.arange(0, 128)
    for j in range(0, TOPK):
        s = m * TOPK + j
        e = tl.load(ids_ptr + s) - e0
        if (e >= 0) & (e < EL):
            wt = tl.load(wt_ptr + s)
            wbase = w2_ptr + e.to(tl.int64) * (K * N)
            sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
            for g in tl.static_range(SN):
                hv = tl.load(hq_ptr + s * N + g * 128 + c)
                hq = tl.where(n[None, :] == 0, hv[:, None], tl.zeros([128, 16], dtype=tl.float8e4nv))
                sh = tl.load(hs_ptr + s * SN + g)
                w = _load_wtile(wbase, row0, g, NB, RB)
                sw = tl.load(sbase + (row0 // 128) * SN + g)
                acc += tl.dot(w, hq) * (sh * sw * wt)
    if NS > 0:
        cs = tl.arange(0, NSP)
        cm = cs < NS
        hv = tl.load(hb_ptr + m * NS + cs, mask=cm, other=0.0)
        hb = tl.where(n[None, :] == 0, hv[:, None], tl.zeros([NSP, 16], dtype=tl.bfloat16))
        w = tl.load(sd_ptr + (row0 + r)[:, None].to(tl.int64) * NS + cs[None, :], mask=cm[None, :], other=0.0)
        # reference rounds the shared down output to bf16 before the add
        sacc = tl.dot(w, hb)
        acc = acc.to(tl.bfloat16).to(tl.float32) + sacc.to(tl.bfloat16).to(tl.float32)
    tl.store(out_ptr + m * K + row0 + r, tl.sum(acc, axis=1).to(tl.bfloat16))


def decode_moe_fused(x, topk_ids, topk_weights, w13, s13, w2, s2, e0, sgu=None, sd=None,
                     splitk=6, rb_up=64, rb_dn=32, up_warps=2, down_warps=2, up_stages=2,
                     down_stages=2, unroll=0):
    """Routed experts (+ optional shared expert, added) for M <= 8 tokens, in 3 kernels.
    sgu: shared gate_up weight [2*NS, K] bf16 (gate rows then up rows); sd: shared down [K, NS] bf16."""
    M, K = x.shape
    TOPK = topk_ids.shape[1]
    EL, N2, _ = w13.shape
    N = N2 // 2
    SK = K // 128
    NS = 0 if sgu is None else sgu.shape[0] // 2
    assert NS <= N and N % rb_up == 0 and SK % splitk == 0 and K % rb_dn == 0
    S = M * TOPK + (M if NS else 0)
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    wts = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    dev = x.device
    part = torch.empty((S, splitk, 2 * N), dtype=torch.float32, device=dev)
    hq = torch.empty((M * TOPK, N), dtype=torch.float8_e4m3fn, device=dev)
    hs = torch.empty((M * TOPK, N // 128), dtype=torch.float32, device=dev)
    hb = torch.empty((M, max(NS, 1)), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    dummy = x
    (_fz_up2_kernel if unroll & 1 else _fz_up_kernel)[(S, N // rb_up, splitk)](
        x, ids, w13, s13, sgu if NS else dummy, part, e0, EL, M,
        TOPK=TOPK, K=K, N=N, NS=NS, RB=rb_up, SPLITK=splitk,
        num_warps=up_warps, num_stages=up_stages,
    )
    _fz_mid_kernel[(S, N // 128)](part, ids, hq, hs, hb, e0, EL, M, TOPK=TOPK, N=N, NS=NS,
                                  SPLITK=splitk, SPP=triton.next_power_of_2(splitk), num_warps=2)
    (_fz_down2_kernel if unroll & 2 else _fz_down_kernel)[(M, K // rb_dn)](
        hq, hs, hb, ids, wts, w2, s2, sd if NS else dummy, out, e0, EL,
        TOPK=TOPK, K=K, N=N, NS=NS, NSP=max(16, triton.next_power_of_2(max(NS, 1))), RB=rb_dn,
        num_warps=down_warps, num_stages=down_stages,
    )
    return out


@triton.jit
def _fz_mid_z_kernel(part_ptr, ids_ptr, hq_ptr, hs_ptr, hb_ptr, out_ptr, e0, EL, M,
                     TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr,
                     SPLITK: tl.constexpr, SPP: tl.constexpr):
    # same as _fz_mid_kernel, plus zeroes out[M, K] (program (s, g) zeroes a slice)
    s = tl.program_id(0)
    g = tl.program_id(1)
    nprog = tl.num_programs(0) * tl.num_programs(1)
    pid = s * tl.num_programs(1) + g
    CH: tl.constexpr = 1024
    for off in range(pid * CH, M * K, nprog * CH):
        z = off + tl.arange(0, CH)
        tl.store(out_ptr + z, tl.zeros([CH], dtype=tl.bfloat16), mask=z < M * K)
    k = tl.arange(0, SPP)
    c = g * 128 + tl.arange(0, 128)
    base = part_ptr + s * SPLITK * (2 * N)
    if s < M * TOPK:
        e = tl.load(ids_ptr + s) - e0
        if (e < 0) | (e >= EL):
            return
        msk = (k < SPLITK)[:, None]
        gs = tl.sum(tl.load(base + k[:, None] * (2 * N) + c[None, :], mask=msk, other=0.0), axis=0)
        us = tl.sum(tl.load(base + k[:, None] * (2 * N) + N + c[None, :], mask=msk, other=0.0), axis=0)
        v = (gs / (1.0 + tl.exp(-gs)) * us).to(tl.bfloat16).to(tl.float32)
        sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
        tl.store(hq_ptr + s * N + c, (v / sc).to(tl.float8e4nv))
        tl.store(hs_ptr + s * (N // 128) + g, sc)
    else:
        if g * 128 >= NS:
            return
        m = s - M * TOPK
        cm = c < NS
        msk2 = (k < SPLITK)[:, None] & cm[None, :]
        gs2 = tl.sum(tl.load(base + k[:, None] * (2 * N) + c[None, :], mask=msk2, other=0.0), axis=0)
        us2 = tl.sum(tl.load(base + k[:, None] * (2 * N) + N + c[None, :], mask=msk2, other=0.0), axis=0)
        gb = gs2.to(tl.bfloat16).to(tl.float32)
        ub = us2.to(tl.bfloat16).to(tl.float32)
        v2 = gb / (1.0 + tl.exp(-gb)) * ub
        tl.store(hb_ptr + m * NS + c, v2.to(tl.bfloat16), mask=cm)


@triton.jit
def _fz_down_at_kernel(
    hq_ptr, hs_ptr, hb_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, sd_ptr, out_ptr,
    e0, EL, M,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr,
    RB: tl.constexpr,
):
    # one program per (slot, row block); bf16 atomic accumulation into zeroed out
    s = tl.program_id(0)
    pb = tl.program_id(1)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    row0 = pb * RB
    r = tl.arange(0, RB)
    n = tl.arange(0, 16)
    c = tl.arange(0, 128)
    if s < M * TOPK:
        e = tl.load(ids_ptr + s) - e0
        if (e < 0) | (e >= EL):
            return
        m = s // TOPK
        wt = tl.load(wt_ptr + s)
        wbase = w2_ptr + e.to(tl.int64) * (K * N)
        sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
        acc = tl.zeros([RB, 16], dtype=tl.float32)
        for g in range(0, SN):
            hv = tl.load(hq_ptr + s * N + g * 128 + c)
            hq = tl.where(n[None, :] == 0, hv[:, None], tl.zeros([128, 16], dtype=tl.float8e4nv))
            sh = tl.load(hs_ptr + s * SN + g)
            w = _load_wtile(wbase, row0, g, NB, RB)
            sw = tl.load(sbase + (row0 // 128) * SN + g)
            acc += tl.dot(w, hq) * (sh * sw * wt)
        tl.atomic_add(out_ptr + m * K + row0 + r, tl.sum(acc, axis=1).to(tl.bfloat16), sem="relaxed")
    else:
        m = s - M * TOPK
        cs = tl.arange(0, NSP)
        cm = cs < NS
        hv = tl.load(hb_ptr + m * NS + cs, mask=cm, other=0.0)
        hb = tl.where(n[None, :] == 0, hv[:, None], tl.zeros([NSP, 16], dtype=tl.bfloat16))
        w = tl.load(sd_ptr + (row0 + r)[:, None].to(tl.int64) * NS + cs[None, :], mask=cm[None, :], other=0.0)
        sacc = tl.sum(tl.dot(w, hb), axis=1)
        tl.atomic_add(out_ptr + m * K + row0 + r, sacc.to(tl.bfloat16), sem="relaxed")


def decode_moe_fused_at(x, topk_ids, topk_weights, w13, s13, w2, s2, e0, sgu, sd,
                        splitk=6, rb_up=32, rb_dn=32, up_warps=2, down_warps=2, up_stages=2,
                        down_stages=2):
    M, K = x.shape
    TOPK = topk_ids.shape[1]
    EL, N2, _ = w13.shape
    N = N2 // 2
    NS = sgu.shape[0] // 2
    S = M * TOPK + M
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    wts = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    dev = x.device
    part = torch.empty((S, splitk, 2 * N), dtype=torch.float32, device=dev)
    hq = torch.empty((M * TOPK, N), dtype=torch.float8_e4m3fn, device=dev)
    hs = torch.empty((M * TOPK, N // 128), dtype=torch.float32, device=dev)
    hb = torch.empty((M, NS), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    _fz_up_kernel[(S, N // rb_up, splitk)](
        x, ids, w13, s13, sgu, part, e0, EL, M,
        TOPK=TOPK, K=K, N=N, NS=NS, RB=rb_up, SPLITK=splitk,
        num_warps=up_warps, num_stages=up_stages,
    )
    _fz_mid_z_kernel[(S, N // 128)](part, ids, hq, hs, hb, out, e0, EL, M, TOPK=TOPK, K=K, N=N,
                                    NS=NS, SPLITK=splitk, SPP=triton.next_power_of_2(splitk),
                                    num_warps=2)
    _fz_down_at_kernel[(S, K // rb_dn)](
        hq, hs, hb, ids, wts, w2, s2, sd, out, e0, EL, M,
        TOPK=TOPK, K=K, N=N, NS=NS, NSP=max(16, triton.next_power_of_2(NS)), RB=rb_dn,
        num_warps=down_warps, num_stages=down_stages,
    )
    return out


# ------------------------------------------- gate (sigmoid+bias top-k, renorm) folded into up
@triton.jit
def _gate_sel(lg_ptr, b_ptr, m, kk, E: tl.constexpr, BE: tl.constexpr, TOPK: tl.constexpr,
              BTK: tl.constexpr):
    # mirrors sglang _router_triton_kernel (sigmoid scoring, bias for ranking, renormalize)
    offs = tl.arange(0, BE)
    mk = offs < E
    sc = tl.load(lg_ptr + m * E + offs, mask=mk, other=0.0).to(tl.float32)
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
    eid = tl.sum(tl.where(ok == kk, sel_i, 0), axis=0)
    ew = tl.sum(tl.where(ok == kk, sel_v, 0.0), axis=0)
    return eid, ew


@triton.jit
def _fzg_up_kernel(
    x_ptr, lg_ptr, b_ptr, ids_ptr, wt_ptr, w13_ptr, s13_ptr, sgu_ptr, part_ptr,
    e0, EL, M,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr,
    RB: tl.constexpr, SPLITK: tl.constexpr, E: tl.constexpr, BE: tl.constexpr, BTK: tl.constexpr,
):
    s = tl.program_id(0)
    pb = tl.program_id(1)
    ks = tl.program_id(2)
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    row_g = pb * RB
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    n = tl.arange(0, 16)
    pbase = part_ptr + (s * SPLITK + ks) * (2 * N) + row_g + r
    if s < M * TOPK:
        m = s // TOPK
        eid, ew = _gate_sel(lg_ptr, b_ptr, m, s % TOPK, E, BE, TOPK, BTK)
        if (pb == 0) & (ks == 0):
            tl.store(ids_ptr + s, eid)
            tl.store(wt_ptr + s, ew)
        e = eid - e0
        if (e < 0) | (e >= EL):
            return
        KB: tl.constexpr = K // 32
        wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
        sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
        row_u = row_g + N
        acc_g = tl.zeros([RB, 16], dtype=tl.float32)
        acc_u = tl.zeros([RB, 16], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xq, sx = _xq_col(x_ptr + m * K + kb * 128)
            wg = _load_wtile(wbase, row_g, kb, KB, RB)
            wu = _load_wtile(wbase, row_u, kb, KB, RB)
            sg = tl.load(sbase + (row_g // 128) * SK + kb)
            su = tl.load(sbase + (row_u // 128) * SK + kb)
            acc_g += tl.dot(wg, xq) * (sx * sg)
            acc_u += tl.dot(wu, xq) * (sx * su)
        tl.store(pbase, tl.sum(acc_g, axis=1))
        tl.store(pbase + N, tl.sum(acc_u, axis=1))
    else:
        if row_g >= NS:
            return
        m = s - M * TOPK
        rmask = (row_g + r) < NS
        acc_g = tl.zeros([RB, 16], dtype=tl.float32)
        acc_u = tl.zeros([RB, 16], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xv = tl.load(x_ptr + m * K + kb * 128 + c)
            xb = tl.where(n[None, :] == 0, xv[:, None], tl.zeros([128, 16], dtype=tl.bfloat16))
            woff = (row_g + r)[:, None].to(tl.int64) * K + kb * 128 + c[None, :]
            wg = tl.load(sgu_ptr + woff, mask=rmask[:, None], other=0.0)
            wu = tl.load(sgu_ptr + NS * K + woff, mask=rmask[:, None], other=0.0)
            acc_g += tl.dot(wg, xb)
            acc_u += tl.dot(wu, xb)
        tl.store(pbase, tl.sum(acc_g, axis=1), mask=rmask)
        tl.store(pbase + N, tl.sum(acc_u, axis=1), mask=rmask)


def decode_moe_gate_at(x, logits, bias, topk, w13, s13, w2, s2, e0, sgu, sd,
                       splitk=6, rb_up=32, rb_dn=32, up_warps=2, down_warps=2, up_stages=2,
                       down_stages=2):
    """decode_moe_fused_at with the router gate (sigmoid+bias top-k, renormalize, no scaling)
    computed inside the up kernel from fp32 router logits [M, E]."""
    M, K = x.shape
    E = logits.shape[1]
    TOPK = topk
    EL, N2, _ = w13.shape
    N = N2 // 2
    NS = sgu.shape[0] // 2
    S = M * TOPK + M
    dev = x.device
    ids = torch.empty((M, TOPK), dtype=torch.int32, device=dev)
    wts = torch.empty((M, TOPK), dtype=torch.float32, device=dev)
    part = torch.empty((S, splitk, 2 * N), dtype=torch.float32, device=dev)
    hq = torch.empty((M * TOPK, N), dtype=torch.float8_e4m3fn, device=dev)
    hs = torch.empty((M * TOPK, N // 128), dtype=torch.float32, device=dev)
    hb = torch.empty((M, NS), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    _fzg_up_kernel[(S, N // rb_up, splitk)](
        x, logits, bias, ids, wts, w13, s13, sgu, part, e0, EL, M,
        TOPK=TOPK, K=K, N=N, NS=NS, RB=rb_up, SPLITK=splitk, E=E,
        BE=triton.next_power_of_2(E), BTK=triton.next_power_of_2(TOPK),
        num_warps=up_warps, num_stages=up_stages,
    )
    _fz_mid_z_kernel[(S, N // 128)](part, ids, hq, hs, hb, out, e0, EL, M, TOPK=TOPK, K=K, N=N,
                                    NS=NS, SPLITK=splitk, SPP=triton.next_power_of_2(splitk),
                                    num_warps=2)
    _fz_down_at_kernel[(S, K // rb_dn)](
        hq, hs, hb, ids, wts, w2, s2, sd, out, e0, EL, M,
        TOPK=TOPK, K=K, N=N, NS=NS, NSP=max(16, triton.next_power_of_2(NS)), RB=rb_dn,
        num_warps=down_warps, num_stages=down_stages,
    )
    return out, ids, wts
