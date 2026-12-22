"""Expert-grouped small-batch decode MoE (routed + shared + add) for block-fp8 weights.

Same numerics as k2h_decode_moe.decode_moe_fused_at, but the up / down kernels run one
program per (local expert, row block[, k split]) and multiply that expert's weight tile
by all tokens of the batch at once (the MMA N dimension holds the tokens), so each
expert's weights are streamed once per step no matter how many tokens route to it.
Programs of experts with no routed token exit immediately.
"""

import torch
import triton
import triton.language as tl

try:
    from sglang.srt.models.k2h_decode_moe import _fz_mid_z_kernel, _load_wtile
except ImportError:
    from k2h_decode_moe import _fz_mid_z_kernel, _load_wtile


@triton.jit
def _route(ids_ptr, e_glob, M, MP: tl.constexpr, TOPK: tl.constexpr):
    m = tl.arange(0, MP)
    j = tl.arange(0, TOPK)
    ids = tl.load(ids_ptr + m[:, None] * TOPK + j[None, :], mask=(m < M)[:, None], other=-1)
    eq = (ids == e_glob).to(tl.int32)
    hit = tl.max(eq, axis=1) > 0
    slot = tl.argmax(eq, axis=1)
    return m, hit, slot


@triton.jit
def _eg_up_kernel(
    x_ptr, ids_ptr, w13_ptr, s13_ptr, sgu_ptr, part_ptr,
    e0, EL, M,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr,
    RB: tl.constexpr, SPLITK: tl.constexpr, MP: tl.constexpr,
):
    e = tl.program_id(0)
    pb = tl.program_id(1)
    ks = tl.program_id(2)
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    row_g = pb * RB
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    if e < EL:
        m, hit, slot = _route(ids_ptr, e + e0, M, MP, TOPK)
        if tl.max(hit.to(tl.int32), axis=0) == 0:
            return
        KB: tl.constexpr = K // 32
        wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
        sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
        row_u = row_g + N
        acc_g = tl.zeros([RB, MP], dtype=tl.float32)
        acc_u = tl.zeros([RB, MP], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xv = tl.load(x_ptr + m[:, None] * K + kb * 128 + c[None, :], mask=hit[:, None],
                         other=0.0).to(tl.float32)
            sx = tl.maximum(tl.max(tl.abs(xv), axis=1) / 448.0, 1e-10)
            xq = tl.trans((xv / sx[:, None]).to(tl.float8e4nv))
            wg = _load_wtile(wbase, row_g, kb, KB, RB)
            wu = _load_wtile(wbase, row_u, kb, KB, RB)
            sg = tl.load(sbase + (row_g // 128) * SK + kb)
            su = tl.load(sbase + (row_u // 128) * SK + kb)
            acc_g += tl.dot(wg, xq) * (sx[None, :] * sg)
            acc_u += tl.dot(wu, xq) * (sx[None, :] * su)
        srow = (m * TOPK + slot) * SPLITK + ks
        p = part_ptr + srow[None, :].to(tl.int64) * (2 * N) + (row_g + r)[:, None]
        tl.store(p, acc_g, mask=hit[None, :])
        tl.store(p + N, acc_u, mask=hit[None, :])
    else:
        if row_g >= NS:
            return
        m = tl.arange(0, MP)
        mm = m < M
        rmask = (row_g + r) < NS
        acc_g = tl.zeros([RB, MP], dtype=tl.float32)
        acc_u = tl.zeros([RB, MP], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xb = tl.trans(tl.load(x_ptr + m[:, None] * K + kb * 128 + c[None, :], mask=mm[:, None],
                                  other=0.0))
            woff = (row_g + r)[:, None].to(tl.int64) * K + kb * 128 + c[None, :]
            wg = tl.load(sgu_ptr + woff, mask=rmask[:, None], other=0.0)
            wu = tl.load(sgu_ptr + NS * K + woff, mask=rmask[:, None], other=0.0)
            acc_g += tl.dot(wg, xb)
            acc_u += tl.dot(wu, xb)
        srow = (M * TOPK + m) * SPLITK + ks
        p = part_ptr + srow[None, :].to(tl.int64) * (2 * N) + (row_g + r)[:, None]
        msk = rmask[:, None] & mm[None, :]
        tl.store(p, acc_g, mask=msk)
        tl.store(p + N, acc_u, mask=msk)


@triton.jit
def _eg_down_kernel(
    hq_ptr, hs_ptr, hb_ptr, ids_ptr, wt_ptr, w2_ptr, s2_ptr, sd_ptr, out_ptr,
    e0, EL, M,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr, NSP: tl.constexpr,
    RB: tl.constexpr, MP: tl.constexpr, DSTATIC: tl.constexpr = False,
):
    e = tl.program_id(0)
    pb = tl.program_id(1)
    NB: tl.constexpr = N // 32
    SN: tl.constexpr = N // 128
    row0 = pb * RB
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    if e < EL:
        m, hit, slot = _route(ids_ptr, e + e0, M, MP, TOPK)
        if tl.max(hit.to(tl.int32), axis=0) == 0:
            return
        s = m * TOPK + slot
        wt = tl.load(wt_ptr + s, mask=hit, other=0.0)
        wbase = w2_ptr + e.to(tl.int64) * (K * N)
        sbase = s2_ptr + e.to(tl.int64) * ((K // 128) * SN)
        acc = tl.zeros([RB, MP], dtype=tl.float32)
        if DSTATIC:
            for g in tl.static_range(SN):
                wd = _load_wtile(wbase, row0, g, NB, RB)
                hv = tl.trans(tl.load(hq_ptr + s[:, None] * N + g * 128 + c[None, :],
                                      mask=hit[:, None], other=0.0))
                sh = tl.load(hs_ptr + s * SN + g, mask=hit, other=0.0)
                sw = tl.load(sbase + (row0 // 128) * SN + g)
                acc += tl.dot(wd, hv) * (sh * wt * sw)[None, :]
        else:
            for g in range(0, SN):
                hv = tl.trans(tl.load(hq_ptr + s[:, None] * N + g * 128 + c[None, :],
                                      mask=hit[:, None], other=0.0))
                sh = tl.load(hs_ptr + s * SN + g, mask=hit, other=0.0)
                wd = _load_wtile(wbase, row0, g, NB, RB)
                sw = tl.load(sbase + (row0 // 128) * SN + g)
                acc += tl.dot(wd, hv) * (sh * wt * sw)[None, :]
        tl.atomic_add(out_ptr + m[None, :] * K + (row0 + r)[:, None], acc.to(tl.bfloat16),
                      mask=hit[None, :], sem="relaxed")
    else:
        m = tl.arange(0, MP)
        mm = m < M
        cs = tl.arange(0, NSP)
        cm = cs < NS
        hb = tl.trans(tl.load(hb_ptr + m[:, None] * NS + cs[None, :], mask=mm[:, None] & cm[None, :],
                              other=0.0))
        ws = tl.load(sd_ptr + (row0 + r)[:, None].to(tl.int64) * NS + cs[None, :], mask=cm[None, :],
                     other=0.0)
        sacc = tl.dot(ws, hb)
        tl.atomic_add(out_ptr + m[None, :] * K + (row0 + r)[:, None], sacc.to(tl.bfloat16),
                      mask=mm[None, :], sem="relaxed")


@triton.jit
def _xquant_kernel(x_ptr, xq_ptr, sx_ptr, K: tl.constexpr):
    m = tl.program_id(0)
    kb = tl.program_id(1)
    c = tl.arange(0, 128)
    v = tl.load(x_ptr + m * K + kb * 128 + c).to(tl.float32)
    sc = tl.maximum(tl.max(tl.abs(v), axis=0) / 448.0, 1e-10)
    tl.store(xq_ptr + m * K + kb * 128 + c, (v / sc).to(tl.float8e4nv))
    tl.store(sx_ptr + m * (K // 128) + kb, sc)


@triton.jit
def _eg_upq_kernel(
    xq_ptr, sx_ptr, x_ptr, ids_ptr, w13_ptr, s13_ptr, sgu_ptr, part_ptr,
    e0, EL, M,
    TOPK: tl.constexpr, K: tl.constexpr, N: tl.constexpr, NS: tl.constexpr,
    RB: tl.constexpr, SPLITK: tl.constexpr, MP: tl.constexpr, STATIC: tl.constexpr,
):
    e = tl.program_id(0)
    pb = tl.program_id(1)
    ks = tl.program_id(2)
    SK: tl.constexpr = K // 128
    PER: tl.constexpr = SK // SPLITK
    row_g = pb * RB
    r = tl.arange(0, RB)
    c = tl.arange(0, 128)
    if e < EL:
        m, hit, slot = _route(ids_ptr, e + e0, M, MP, TOPK)
        if tl.max(hit.to(tl.int32), axis=0) == 0:
            return
        KB: tl.constexpr = K // 32
        wbase = w13_ptr + e.to(tl.int64) * (2 * N * K)
        sbase = s13_ptr + e.to(tl.int64) * ((2 * N // 128) * SK)
        row_u = row_g + N
        acc_g = tl.zeros([RB, MP], dtype=tl.float32)
        acc_u = tl.zeros([RB, MP], dtype=tl.float32)
        if STATIC:
            for kk in tl.static_range(PER):
                kb = ks * PER + kk
                wg = _load_wtile(wbase, row_g, kb, KB, RB)
                wu = _load_wtile(wbase, row_u, kb, KB, RB)
                xq = tl.trans(tl.load(xq_ptr + m[:, None] * K + kb * 128 + c[None, :], mask=hit[:, None], other=0.0))
                sx = tl.load(sx_ptr + m * SK + kb, mask=hit, other=0.0)
                sg = tl.load(sbase + (row_g // 128) * SK + kb)
                su = tl.load(sbase + (row_u // 128) * SK + kb)
                acc_g += tl.dot(wg, xq) * (sx[None, :] * sg)
                acc_u += tl.dot(wu, xq) * (sx[None, :] * su)
        else:
            for kb in range(ks * PER, ks * PER + PER):
                wg = _load_wtile(wbase, row_g, kb, KB, RB)
                wu = _load_wtile(wbase, row_u, kb, KB, RB)
                xq = tl.trans(tl.load(xq_ptr + m[:, None] * K + kb * 128 + c[None, :], mask=hit[:, None], other=0.0))
                sx = tl.load(sx_ptr + m * SK + kb, mask=hit, other=0.0)
                sg = tl.load(sbase + (row_g // 128) * SK + kb)
                su = tl.load(sbase + (row_u // 128) * SK + kb)
                acc_g += tl.dot(wg, xq) * (sx[None, :] * sg)
                acc_u += tl.dot(wu, xq) * (sx[None, :] * su)
        srow = (m * TOPK + slot) * SPLITK + ks
        p = part_ptr + srow[None, :].to(tl.int64) * (2 * N) + (row_g + r)[:, None]
        tl.store(p, acc_g, mask=hit[None, :])
        tl.store(p + N, acc_u, mask=hit[None, :])
    else:
        if row_g >= NS:
            return
        m = tl.arange(0, MP)
        mm = m < M
        rmask = (row_g + r) < NS
        acc_g = tl.zeros([RB, MP], dtype=tl.float32)
        acc_u = tl.zeros([RB, MP], dtype=tl.float32)
        for kb in range(ks * PER, ks * PER + PER):
            xb = tl.trans(tl.load(x_ptr + m[:, None] * K + kb * 128 + c[None, :], mask=mm[:, None],
                                  other=0.0))
            woff = (row_g + r)[:, None].to(tl.int64) * K + kb * 128 + c[None, :]
            wg = tl.load(sgu_ptr + woff, mask=rmask[:, None], other=0.0)
            wu = tl.load(sgu_ptr + NS * K + woff, mask=rmask[:, None], other=0.0)
            acc_g += tl.dot(wg, xb)
            acc_u += tl.dot(wu, xb)
        srow = (M * TOPK + m) * SPLITK + ks
        p = part_ptr + srow[None, :].to(tl.int64) * (2 * N) + (row_g + r)[:, None]
        msk = rmask[:, None] & mm[None, :]
        tl.store(p, acc_g, mask=msk)
        tl.store(p + N, acc_u, mask=msk)


def decode_moe_eg(x, topk_ids, topk_weights, w13, s13, w2, s2, e0, sgu, sd,
                  splitk=12, rb_up=32, rb_dn=32, up_warps=2, down_warps=2, up_stages=2,
                  down_stages=2, preq=False, static=False, dstatic=False, xq=None, sx=None):
    M, K = x.shape
    TOPK = topk_ids.shape[1]
    EL, N2, _ = w13.shape
    N = N2 // 2
    NS = sgu.shape[0] // 2
    S = M * TOPK + M
    MP = max(16, triton.next_power_of_2(M))
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    wts = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.float()
    dev = x.device
    part = torch.empty((S, splitk, 2 * N), dtype=torch.float32, device=dev)
    hq = torch.empty((M * TOPK, N), dtype=torch.float8_e4m3fn, device=dev)
    hs = torch.empty((M * TOPK, N // 128), dtype=torch.float32, device=dev)
    hb = torch.empty((M, NS), dtype=torch.bfloat16, device=dev)
    out = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    if preq or xq is not None:
        if xq is None:
            xq = torch.empty((M, K), dtype=torch.float8_e4m3fn, device=dev)
            sx = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
            _xquant_kernel[(M, K // 128)](x, xq, sx, K=K, num_warps=1)
        _eg_upq_kernel[(EL + 1, N // rb_up, splitk)](
            xq, sx, x, ids, w13, s13, sgu, part, e0, EL, M,
            TOPK=TOPK, K=K, N=N, NS=NS, RB=rb_up, SPLITK=splitk, MP=MP, STATIC=static,
            num_warps=up_warps, num_stages=up_stages,
        )
    else:
        _eg_up_kernel[(EL + 1, N // rb_up, splitk)](
            x, ids, w13, s13, sgu, part, e0, EL, M,
            TOPK=TOPK, K=K, N=N, NS=NS, RB=rb_up, SPLITK=splitk, MP=MP,
            num_warps=up_warps, num_stages=up_stages,
        )
    _fz_mid_z_kernel[(S, N // 128)](part, ids, hq, hs, hb, out, e0, EL, M, TOPK=TOPK, K=K, N=N,
                                    NS=NS, SPLITK=splitk, SPP=triton.next_power_of_2(splitk),
                                    num_warps=2)
    _eg_down_kernel[(EL + 1, K // rb_dn)](
        hq, hs, hb, ids, wts, w2, s2, sd, out, e0, EL, M,
        TOPK=TOPK, K=K, N=N, NS=NS, NSP=max(16, triton.next_power_of_2(NS)), RB=rb_dn, MP=MP, DSTATIC=dstatic,
        num_warps=down_warps, num_stages=down_stages,
    )
    return out
