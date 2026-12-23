"""Fused partial NeoX RoPE (first ROT dims of each head) on q/k in place + K/V store to a
token-major bf16 KV cache (k_buf/v_buf [slots, KH, D]). One launch instead of rope + store."""
import torch
import triton
import triton.language as tl


@triton.jit
def _r(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _rope_kv_kernel(q_ptr, k_ptr, v_ptr, pos_ptr, cs_ptr, loc_ptr, kb_ptr, vb_ptr,
                    q_stride, k_stride, v_stride, kb_stride, cs_stride,
                    QH: tl.constexpr, KH: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr):
    t = tl.program_id(0)
    h = tl.program_id(1)
    HALF: tl.constexpr = ROT // 2
    # c10::BFloat16 arithmetic rounds every product to bf16: mirror it for bit-exact output
    i = tl.arange(0, HALF)
    p = tl.load(pos_ptr + t)
    cos = tl.load(cs_ptr + p * cs_stride + i).to(tl.float32)
    sin = tl.load(cs_ptr + p * cs_stride + HALF + i).to(tl.float32)
    if h < QH:
        base = q_ptr + t * q_stride + h * D
        x = tl.load(base + i).to(tl.float32)
        y = tl.load(base + HALF + i).to(tl.float32)
        tl.store(base + i, (_r(x * cos) - _r(y * sin)).to(tl.bfloat16))
        tl.store(base + HALF + i, (_r(y * cos) + _r(x * sin)).to(tl.bfloat16))
    else:
        kh = h - QH
        base = k_ptr + t * k_stride + kh * D
        x = tl.load(base + i).to(tl.float32)
        y = tl.load(base + HALF + i).to(tl.float32)
        xr = (_r(x * cos) - _r(y * sin)).to(tl.bfloat16)
        yr = (_r(y * cos) + _r(x * sin)).to(tl.bfloat16)
        tl.store(base + i, xr)
        tl.store(base + HALF + i, yr)
        loc = tl.load(loc_ptr + t).to(tl.int64)
        kd = kb_ptr + loc * kb_stride + kh * D
        tl.store(kd + i, xr)
        tl.store(kd + HALF + i, yr)
        if ROT < D:
            r = tl.arange(0, D - ROT)
            tl.store(kd + ROT + r, tl.load(base + ROT + r))
        d = tl.arange(0, D)
        tl.store(vb_ptr + loc * kb_stride + kh * D + d, tl.load(v_ptr + t * v_stride + kh * D + d))


def rope_and_store_kv(positions, q, k, v, cos_sin_cache, out_cache_loc, k_buf, v_buf,
                      num_q_heads, num_kv_heads, head_dim, rot_dim):
    """q/k/v: [T, H*D] views (row-strided ok, unit inner stride); cos_sin_cache [P, rot_dim] bf16
    (cos | sin); k_buf/v_buf [slots, KH, D] bf16."""
    T = positions.shape[0]
    assert q.stride(1) == 1 and k.stride(1) == 1 and v.stride(1) == 1
    assert k_buf.stride(0) == v_buf.stride(0) and k_buf.is_contiguous() and v_buf.is_contiguous()
    _rope_kv_kernel[(T, num_q_heads + num_kv_heads)](
        q, k, v, positions, cos_sin_cache, out_cache_loc, k_buf, v_buf,
        q.stride(0), k.stride(0), v.stride(0), k_buf.stride(0), cos_sin_cache.stride(0),
        QH=num_q_heads, KH=num_kv_heads, D=head_dim, ROT=rot_dim, num_warps=1,
    )
    return q, k
