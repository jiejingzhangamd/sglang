"""Small-M (decode) block-fp8 GEMM y = x @ dequant(W)^T for 128x128 block-scaled fp8 weights
(bf16 weights take the same kernels without scales).

The activation stays bf16 (no activation quantization); each 128x128 weight block is
converted to bf16 and its scale is applied to the partial dot product. Split-K partial
sums go to an fp32 workspace and a second launch reduces and rounds to bf16."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fp8_skinny_part_kernel(x_ptr, w_ptr, s_ptr, part_ptr, M, N: tl.constexpr, K: tl.constexpr,
                            KB: tl.constexpr, RB: tl.constexpr, KPER: tl.constexpr,
                            MP: tl.constexpr, SHUF: tl.constexpr, SCALED: tl.constexpr):
    pb = tl.program_id(0)
    ks = tl.program_id(1)
    r = pb * RB + tl.arange(0, RB)
    m = tl.arange(0, MP)
    kk = tl.arange(0, 128)
    mm = m < M
    nblk = (pb * RB) // 128
    acc = tl.zeros([RB, MP], dtype=tl.float32)
    for k0 in tl.static_range(0, KPER, 128):
        kof = ks * KPER + k0 + kk
        if SHUF:
            # aiter shuffle_weight(w, (16, 16)) for fp8: each 16x32 tile is stored as
            # [2][16 rows][16 cols], tiles row-major over (N/16, K/32). Load each row's
            # 128 k values as 8 contiguous 16-byte chunks; chunk c covers k = 16c..16c+15.
            c = tl.arange(0, 8)
            q = tl.arange(0, 16)
            k0b = (ks * KPER + k0) // 32
            off = ((r // 16) * (K // 32) * 512 + (r % 16) * 16)[:, None, None] \
                + ((k0b + c // 2) * 512 + (c % 2) * 256)[None, :, None] + q[None, None, :]
            w = tl.reshape(tl.load(w_ptr + off), (RB, 128)).to(tl.bfloat16)
        else:
            w = tl.load(w_ptr + r[:, None].to(tl.int64) * K + kof[None, :]).to(tl.bfloat16)
        x = tl.load(x_ptr + m[:, None] * K + kof[None, :], mask=mm[:, None], other=0.0)
        if SCALED:
            sc = tl.load(s_ptr + nblk * KB + (ks * KPER + k0) // 128)
            acc += tl.dot(w, tl.trans(x)) * sc
        else:
            acc += tl.dot(w, tl.trans(x))
    tl.store(part_ptr + (ks * M + m[None, :]) * N + r[:, None], acc, mask=mm[None, :])


@triton.jit
def _reduce_kernel(part_ptr, out_ptr, M, N: tl.constexpr, SPLITK: tl.constexpr,
                   SPP: tl.constexpr, BN: tl.constexpr):
    m = tl.program_id(0)
    nb = tl.program_id(1)
    n = nb * BN + tl.arange(0, BN)
    s = tl.arange(0, SPP)
    v = tl.load(part_ptr + (s[:, None] * M + m) * N + n[None, :],
                mask=(s < SPLITK)[:, None] & (n < N)[None, :], other=0.0)
    tl.store(out_ptr + m * N + n, tl.sum(v, axis=0).to(tl.bfloat16), mask=n < N)


def _pick_splitk(N, K, rb):
    # Aim for >= ~2 waves of programs on 256 CUs while keeping K chunks of whole 128 blocks.
    kb = K // 128
    best = 1
    for s in range(1, kb + 1):
        if kb % s:
            continue
        best = s
        if (N // rb) * s >= 2048:
            break
    return best


# (N, K, weight bytes) -> (rb, warps, stages, splitk), measured on MI355X with a cold L2
# at M=1.
_TUNED = {
    (10240, 5120, 1): (32, 1, 1, 8),
    (5120, 8192, 1): (32, 1, 2, 64),
    (53248, 5120, 1): (32, 1, 2, 4),
    (5120, 26624, 1): (32, 1, 2, 16),
    (6144, 4096, 1): (16, 1, 1, 32),
    (4096, 4096, 1): (16, 1, 2, 32),
    (24576, 4096, 1): (32, 1, 1, 2),
    (4096, 12288, 1): (16, 1, 1, 32),
    # TP-sharded fp8 shapes (32B and 7B at TP2/4/8)
    (768, 4096, 1): (32, 1, 1, 32),
    (1280, 5120, 1): (16, 1, 1, 20),
    (1536, 4096, 1): (32, 1, 2, 32),
    (2560, 5120, 1): (16, 1, 2, 20),
    (3072, 4096, 1): (16, 1, 2, 32),
    (4096, 512, 1): (32, 1, 2, 4),
    (4096, 1024, 1): (32, 1, 1, 8),
    (4096, 1536, 1): (16, 1, 1, 12),
    (4096, 2048, 1): (16, 1, 1, 16),
    (4096, 3072, 1): (16, 1, 2, 24),
    (4096, 6144, 1): (16, 1, 1, 24),
    (5120, 1024, 1): (16, 1, 2, 8),
    (5120, 2048, 1): (16, 1, 1, 16),
    (5120, 3328, 1): (16, 1, 1, 26),
    (5120, 4096, 1): (16, 1, 2, 32),
    (5120, 5120, 1): (16, 1, 2, 40),
    (5120, 6656, 1): (16, 1, 2, 52),
    (5120, 13312, 1): (32, 1, 1, 26),
    (6656, 5120, 1): (16, 1, 1, 40),
    (12288, 4096, 1): (32, 1, 2, 32),
    (13312, 5120, 1): (32, 1, 1, 8),
    (26624, 5120, 1): (32, 1, 1, 10),
    # bf16 weights (3.7B at TP1/2/4/8)
    (768, 2560, 2): (16, 2, 2, 20),
    (1536, 2560, 2): (16, 1, 2, 20),
    (2560, 512, 2): (64, 2, 1, 4),
    (2560, 1024, 2): (16, 1, 1, 8),
    (2560, 1280, 2): (16, 1, 1, 10),
    (2560, 2048, 2): (32, 2, 2, 16),
    (2560, 2560, 2): (16, 2, 2, 20),
    (2560, 4096, 2): (16, 1, 1, 16),
    (2560, 5120, 2): (16, 1, 2, 40),
    (2560, 10240, 2): (32, 2, 2, 16),
    (3072, 2560, 2): (32, 2, 1, 10),
    (5120, 2560, 2): (16, 1, 2, 20),
    (6144, 2560, 2): (16, 2, 1, 4),
    (10240, 2560, 2): (32, 2, 1, 4),
    (20480, 2560, 2): (32, 1, 2, 2),
}

# Deferred split-K reduce: (out.data_ptr(), part, splitk, all_reduce) of the last linear
# whose reduce is left to its consumer (the next grouped RMSNorm). Under TP the group's
# all-reduce is folded into that norm too (all_reduce=True) when AR_NORM is set up.
DEFER = [None]
AR_NORM = [None]


def _fp8_part(x, w, w_scale, splitk, rb, warps, stages, shuffled):
    M, K = x.shape
    N = w.shape[0]
    if rb is None and splitk is None:
        cfg = _TUNED.get((N, K, w.element_size()))
        if cfg is not None:
            rb, warps, stages, splitk = cfg
        else:
            warps = 1
    if rb is None:
        rb = 32
    assert K % 128 == 0 and N % rb == 0 and 128 % rb == 0
    if splitk is None:
        splitk = _pick_splitk(N, K, rb)
    if x.stride(-1) != 1 or x.stride(0) != K:
        x = x.contiguous()
    MP = max(16, triton.next_power_of_2(M))
    part = torch.empty((splitk, M, N), dtype=torch.float32, device=x.device)
    scaled = w_scale is not None
    _fp8_skinny_part_kernel[(N // rb, splitk)](
        x, w, w_scale if scaled else w, part, M, N=N, K=K,
        KB=w_scale.shape[1] if scaled else 1, RB=rb, KPER=K // splitk,
        MP=MP, SHUF=shuffled, SCALED=scaled, num_warps=warps, num_stages=stages)
    return part, splitk


def fp8_skinny_linear(x, w, w_scale, splitk=None, rb=None, warps=2, stages=1, shuffled=False,
                      defer=0):
    """x: [M, K] bf16, w: [N, K] fp8 (row-major, or aiter (16, 16)-shuffled when
    ``shuffled``), w_scale: [N/128, K/128] fp32. With ``defer`` (the largest split
    count to leave) the split-K reduce is left to the consumer, which must call
    ``take_deferred`` on the returned tensor."""
    M = x.shape[0]
    N = w.shape[0]
    if defer and splitk is None:
        # the consumer reduces the partials per (row, group): keep the split count small
        cfg = _TUNED.get((N, x.shape[1], w.element_size()))
        if cfg is None:
            rb, warps, stages = 32, 1, 1
            splitk = _pick_splitk(N, x.shape[1], 32)
        else:
            rb, warps, stages, splitk = cfg
        splitk = min(splitk, int(defer))
        while x.shape[1] % (splitk * 128):
            splitk -= 1
    part, splitk = _fp8_part(x, w, w_scale, splitk, rb, warps, stages, shuffled)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if defer:
        assert DEFER[0] is None, "previous deferred reduce was not consumed"
        DEFER[0] = (out.data_ptr(), part, splitk, False)
        return out
    bn = 256
    _reduce_kernel[(M, triton.cdiv(N, bn))](part, out, M, N=N, SPLITK=splitk,
                                            SPP=triton.next_power_of_2(splitk), BN=bn,
                                            num_warps=4)
    return out


def fp8_skinny_linear_act(x, w, w_scale, shuffled=False):
    """silu(x @ W[:H]^T) * (x @ W[H:]^T) for a merged [gate; up] block-fp8 weight."""
    from sglang.srt.models.k2h_skinny import _skinny_reduce_act_kernel

    M = x.shape[0]
    N = w.shape[0]
    H = N // 2
    part, splitk = _fp8_part(x, w, w_scale, None, None, 1, 1, shuffled)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
    bn = 128
    _skinny_reduce_act_kernel[(M, triton.cdiv(H, bn))](
        part, out, M, N=N, H=H, SPLITK=splitk, SPP=triton.next_power_of_2(splitk), BN=bn,
        num_warps=4)
    return out


def fp8_skinny_qkv_rope_kv(x, w, w_scale, positions, cos_sin_cache, out_cache_loc, k_buf,
                           v_buf, num_q_heads, num_kv_heads, head_dim, rot_dim, shuffled=False):
    """qkv GEMM whose split-K reduce also applies NeoX rope to q/k and stores K/V."""
    from sglang.srt.models.k2h_skinny import _red_rope_kv_kernel

    M = x.shape[0]
    N = w.shape[0]
    assert N == (num_q_heads + 2 * num_kv_heads) * head_dim
    part, splitk = _fp8_part(x, w, w_scale, None, None, 1, 1, shuffled)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    _red_rope_kv_kernel[(M, num_q_heads + num_kv_heads)](
        part, out, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf, M,
        k_buf.stride(0), cos_sin_cache.stride(0), N=N, SPLITK=splitk,
        SPP=triton.next_power_of_2(splitk), QH=num_q_heads, KH=num_kv_heads, D=head_dim,
        ROT=rot_dim, num_warps=1,
    )
    return out


def fp8_skinny_eligible(layer, x, max_m=16):
    w = layer.weight
    if not (
        x.dim() == 2 and x.shape[0] <= max_m and x.dtype == torch.bfloat16
        and w.dim() == 2 and w.shape[1] % 128 == 0 and w.shape[0] % 64 == 0
    ):
        return False
    if w.dtype == torch.bfloat16:
        return True
    return w.dtype == torch.float8_e4m3fn and layer.weight_scale.dtype == torch.float32


def skinny_scale(layer):
    """The weight scale to pass to the skinny kernels (None for bf16 weights)."""
    return None if layer.weight.dtype == torch.bfloat16 else layer.weight_scale


def defer_all_reduce(t, coordinator):
    """Called by a group all-reduce: if ``t`` is the pending deferred output and the
    fused all-reduce + norm serves this group, leave the reduce to the norm."""
    d = DEFER[0]
    ar = AR_NORM[0]
    if d is None or d[0] != t.data_ptr() or ar is None or ar.name != coordinator.unique_name:
        return False
    DEFER[0] = (d[0], d[1], d[2], True)
    return True


def take_deferred(t):
    """Return (part, splitk, all_reduce) if ``t`` is the pending deferred output."""
    d = DEFER[0]
    if d is not None and d[0] == t.data_ptr():
        DEFER[0] = None
        return d[1], d[2], d[3]
    return None
