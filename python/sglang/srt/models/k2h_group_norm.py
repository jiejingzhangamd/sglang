"""Fused (residual add +) grouped RMSNorm for K2-Horizon models with layernorm_num_groups > 1.

Matches XllmGroupRMSNorm: the residual add is rounded to the activation dtype, the
normalization runs in fp32 per group, and the fp32 result is scaled by the weight
before the cast back.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _group_rmsnorm_kernel(
    x_ptr, r_ptr, w_ptr, out_ptr, rout_ptr,
    stride_x, stride_r, stride_o, stride_ro,
    eps, M,
    GS: tl.constexpr, BS: tl.constexpr, H: tl.constexpr,
    HAS_RES: tl.constexpr, ZERO_CENTERED: tl.constexpr, SPLITK: tl.constexpr = 0,
):
    # one program per (row, group): grouped RMSNorm normalizes each group independently
    row = tl.program_id(0)
    g = tl.program_id(1)
    s = tl.arange(0, BS)
    mask = s < GS
    offs = g * GS + s
    if SPLITK > 0:
        # x is the fp32 split-K partial buffer [SPLITK, M, H]: reduce and round to bf16
        acc = tl.zeros([BS], dtype=tl.float32)
        for k in tl.static_range(SPLITK):
            acc += tl.load(x_ptr + (k * M + row) * H + offs, mask=mask, other=0.0)
        x = acc.to(out_ptr.dtype.element_ty)
    else:
        x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0)
    if HAS_RES:
        r = tl.load(r_ptr + row * stride_r + offs, mask=mask, other=0.0)
        x = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
        tl.store(rout_ptr + row * stride_ro + offs, x, mask=mask)
    xf = x.to(tl.float32)
    var = tl.sum(xf * xf, axis=0) / GS
    y = xf * tl.rsqrt(var + eps)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if ZERO_CENTERED:
        w = w + 1.0
    tl.store(out_ptr + row * stride_o + offs, (w * y).to(out_ptr.dtype.element_ty), mask=mask)


def group_rmsnorm(x, weight, n_groups, eps, residual=None, zero_centered=False):
    """Return normed x (and the updated residual when ``residual`` is given)."""
    shape = x.shape
    H = shape[-1]
    splitk = 0
    d = None
    if x.is_cuda and x.dim() == 2:
        from sglang.srt.models.k2h_fp8_skinny import take_deferred

        d = take_deferred(x)
    if d is not None and d[2]:
        from sglang.srt.models.k2h_fp8_skinny import AR_NORM

        # the TP all-reduce of the producing linear happens here, fused with the norm
        r = AR_NORM[0](d[0], d[1], None if residual is None else residual.reshape(-1, H),
                       weight, n_groups, eps, zero_centered)
        if residual is not None:
            return r[0].view(shape), r[1].view(shape)
        return r.view(shape)
    if d is not None:
        x2, splitk = d[0], d[1]
        M = x.shape[0]
    else:
        x2 = x.reshape(-1, H)
        if x2.stride(-1) != 1:
            x2 = x2.contiguous()
        M = x2.shape[0]
    out = torch.empty((M, H), dtype=x.dtype, device=x.device)
    gs = H // n_groups
    bs = triton.next_power_of_2(gs)
    if residual is not None:
        r2 = residual.reshape(-1, H)
        if r2.stride(-1) != 1:
            r2 = r2.contiguous()
        rout = torch.empty_like(out)
    else:
        r2 = rout = out
    if M:
        _group_rmsnorm_kernel[(M, n_groups)](
            x2, r2, weight, out, rout,
            x2.stride(0) if not splitk else H, r2.stride(0), out.stride(0), rout.stride(0),
            eps, M, GS=gs, BS=bs, H=H,
            HAS_RES=residual is not None, ZERO_CENTERED=zero_centered, SPLITK=splitk,
            num_warps=4,
        )
    if residual is not None:
        return out.view(shape), rout.view(shape)
    return out.view(shape)
