"""Decode (M <= 2) fused residual add + RMSNorm + router GEMV. Every program recomputes the
row's RMS (row is L2-resident; fp32 sum like aiter add_rmsnorm) and program 0 writes normed/residual_out, so the separate
add_rmsnorm launch disappears. Logits are rounded through bf16 like F.linear(bf16).float()."""
import torch
import triton
import triton.language as tl


@triton.jit
def _addnorm_router_kernel(x_ptr, r_ptr, g_ptr, w_ptr, out_ptr, rout_ptr, logit_ptr, eps,
                           M: tl.constexpr, E: tl.constexpr, K: tl.constexpr,
                           BLOCK_E: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr):
    eb = tl.program_id(0)
    offs_e = eb * BLOCK_E + tl.arange(0, BLOCK_E)
    kk = tl.arange(0, BK)
    for m in tl.static_range(M):
        ss = tl.zeros([BK], dtype=tl.float32)
        for k0 in range(0, K, BK):
            s = (tl.load(x_ptr + m * K + k0 + kk).to(tl.float32)
                 + tl.load(r_ptr + m * K + k0 + kk).to(tl.float32))
            if MODE == 1:
                s = s.to(tl.bfloat16).to(tl.float32)
            ss += s * s
        inv = tl.rsqrt(tl.sum(ss, axis=0) / K + eps)
        acc = tl.zeros([BLOCK_E, BK], dtype=tl.float32)
        for k0 in range(0, K, BK):
            sf = (tl.load(x_ptr + m * K + k0 + kk).to(tl.float32)
                  + tl.load(r_ptr + m * K + k0 + kk).to(tl.float32))
            s16 = sf.to(tl.bfloat16)
            if MODE == 1:
                sf = s16.to(tl.float32)
            g = tl.load(g_ptr + k0 + kk).to(tl.float32)
            n16 = (sf * inv * g).to(tl.bfloat16)
            if eb == 0:
                tl.store(rout_ptr + m * K + k0 + kk, s16)
                tl.store(out_ptr + m * K + k0 + kk, n16)
            w = tl.load(w_ptr + offs_e[:, None] * K + k0 + kk[None, :]).to(tl.float32)
            acc += w * n16.to(tl.float32)[None, :]
        logit = tl.sum(acc, axis=1).to(tl.bfloat16).to(tl.float32)
        tl.store(logit_ptr + m * E + offs_e, logit)


def addnorm_router(x, residual, gamma, eps, gate_w, block_e=4, bk=2048, warps=8, mode=0):
    """x, residual [M, K] bf16 (M <= 2) -> (normed bf16, residual_out bf16, logits fp32 [M, E])."""
    M, K = x.shape
    E = gate_w.shape[0]
    assert M <= 2 and K % bk == 0 and E % block_e == 0
    assert x.is_contiguous() and residual.is_contiguous() and gate_w.is_contiguous()
    out = torch.empty_like(x)
    rout = torch.empty_like(x)
    logits = torch.empty((M, E), dtype=torch.float32, device=x.device)
    _addnorm_router_kernel[(E // block_e,)](
        x, residual, gamma, gate_w, out, rout, logits, eps,
        M=M, E=E, K=K, BLOCK_E=block_e, BK=bk, MODE=mode, num_warps=warps,
    )
    return out, rout, logits
