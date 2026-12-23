# Sequence-split prefill for dense K2-Horizon models under tensor parallelism.
#
# Tensor-parallel prefill moves two full all-reduces of the hidden states per
# layer. On MI355X a TP2 pair shares one xGMI link (about 50 GB/s each way), so
# a long prefill is bound by that traffic. Here every rank instead owns a slice
# of the tokens for the attention block and runs it with replicated (gathered)
# attention weights, so no all-reduce follows o_proj. Only three collectives
# remain per layer:
#   - all-gather of the new K/V (all heads), which every rank needs for causal
#     attention and for its own head slice of the KV cache;
#   - all-gather of the MLP input, already quantized to fp8 1x128 groups for
#     block-fp8 models (the GEMM quantizes it anyway, so this is exact);
#   - reduce-scatter of the tensor-parallel MLP output back to token owners.
# That is half the bytes of the two all-reduces for fp8 models.
#
# Tokens of each sequence are cut into 2W chunks and rank r owns chunks r and
# 2W-1-r (zigzag), which balances causal attention work. The two chunk sets
# form microbatches A and B; collectives of one run on a side stream while the
# other computes.
import os

import torch

ENABLED = os.environ.get("K2H_SP_PREFILL", "1") != "0"
MIN_TOKENS = 4096
# 7B TP2 prefill ms, split vs two-microbatch path: 8341 tokens 95.8 vs 103.2, 16500
# 192.6 vs 204.5, 32900 445.4 vs 448.7, 49152 743.5 vs 729.4; and a following prefix
# chunk ran slower after a split 65536-token chunk
MAX_TOKENS = 32768
ALIGN = 64
def _gather_dim0(t, group, world):
    out = torch.empty((world * t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=t.device)
    if t.element_size() == 1:
        torch.distributed.all_gather_into_tensor(out.view(torch.uint8), t.contiguous().view(torch.uint8), group=group)
    else:
        torch.distributed.all_gather_into_tensor(out, t.contiguous(), group=group)
    return out.view(world, *t.shape)


def _full_linear_weights(lin, world, group, along_k, sections=None):
    """Gather a TP-sharded linear into the full weight (and block scale).
    along_k: row-parallel shard (concatenate along K), else column-parallel (along N).
    sections: per-rank output sections of a column-parallel shard (e.g. q, k, v) to
    regroup as [all ranks' section 0, all ranks' section 1, ...]."""
    w = lin.weight
    fp8 = w.element_size() == 1
    shuffled = bool(getattr(lin, "aiter_bpreshuffled", False))
    s = getattr(lin, "weight_scale", None) if fp8 else None
    if fp8 and (s is None or s.dim() != 2):
        return None
    if getattr(lin, "bias", None) is not None:
        return None
    N, K = w.shape
    gw = _gather_dim0(w.data, group, world)  # [W, N, K]
    gs = _gather_dim0(s.data, group, world) if fp8 else None  # [W, N/128, K/128]
    if along_k:
        if shuffled:
            # (16, 16) shuffle stores 16-row x 32-col tiles row-major over (N/16, K/32)
            gw = gw.view(world, N // 16, K // 32, 512).permute(1, 0, 2, 3).reshape(N, world * K)
        else:
            gw = gw.permute(1, 0, 2).reshape(N, world * K)
        if fp8:
            gs = gs.permute(1, 0, 2).reshape(gs.shape[1], world * gs.shape[2])
    else:
        sec = sections or [N]
        ws, ss, o = [], [], 0
        for n in sec:
            assert n % 128 == 0 or not fp8
            ws.append(gw[:, o : o + n].reshape(world * n, K))
            if fp8:
                ss.append(gs[:, o // 128 : (o + n) // 128].reshape(world * n // 128, -1))
            o += n
        # shuffled tiles are 16 rows tall, so whole-row-tile regrouping keeps the layout
        gw = torch.cat(ws)
        gs = torch.cat(ss) if fp8 else None
    return gw.contiguous(), (gs.contiguous() if fp8 else None), shuffled


def _prepare(model, tp):
    st = getattr(model, "_k2h_sp_state", None)
    if st is not None:
        return st or None
    from sglang.srt.layers.quantization.fp8_utils import use_aiter_triton_gemm_w8a8_tuned_gfx950

    W, g = tp.world_size, tp.device_group
    layers = []
    ok = True
    for layer in model.layers:
        at = layer.self_attn
        if at.use_xllm_partial_rope and not getattr(at, "k2h_perm_rope", False):
            ok = False
            break
        qkv = _full_linear_weights(at.qkv_proj, W, g, False, [at.q_size, at.kv_size, at.kv_size])
        o = _full_linear_weights(at.o_proj, W, g, True)
        if qkv is None or o is None:
            ok = False
            break
        for wt, sc, sh in (qkv, o):
            if sc is not None and (not sh or use_aiter_triton_gemm_w8a8_tuned_gfx950(*wt.shape)):
                ok = False
        layers.append((qkv, o))
    st = layers if ok else False
    model._k2h_sp_state = st
    return st or None


def _linear(x, w):
    wt, sc, _ = w
    if sc is None:
        return torch.nn.functional.linear(x, wt)
    from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear

    return aiter_w8a8_block_fp8_linear(x, wt, [128, 128], sc)


def _eligible(model, input_ids, forward_batch, input_embeds, pp_proxy_tensors):
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.models import k2h_mb_prefill

    tp = get_tp_group()
    # TP2 only: one shared link makes the all-reduce bytes the limit there; at TP4 the
    # quarter-size token pieces cost more GEMM efficiency (7B 8192:32 53495 vs 59078)
    if not ENABLED or tp.world_size != 2 or not MIN_TOKENS <= input_ids.shape[0] <= MAX_TOKENS:
        return False
    # the MLP input is gathered as fp8 only for block-fp8 models; gathering bf16 left
    # too little saving (3.7B TP2 8192:32: 49887 vs 50954 tok/s)
    if model.layers[0].mlp.gate_up_proj.weight.element_size() != 1:
        return False
    if not k2h_mb_prefill._eligible(model, input_ids, forward_batch, input_embeds, pp_proxy_tensors):
        return False
    if any(forward_batch.extend_prefix_lens_cpu):
        return False
    return min(forward_batch.extend_seq_lens_cpu) >= 2 * tp.world_size


def try_forward(model, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
    """Return the final normed hidden states, or None when not applicable."""
    if not _eligible(model, input_ids, forward_batch, input_embeds, pp_proxy_tensors):
        return None
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    st = _prepare(model, tp)
    if st is None:
        return None
    from aiter import flash_attn_varlen_func

    from sglang.srt.models import k2h_mb_prefill

    W, R = tp.world_size, tp.rank_in_group
    nccl = tp.pynccl_comm
    main = torch.cuda.current_stream()
    # the two-microbatch path's side stream: alternating RCCL between two streams made
    # whichever path ran second about 25% slower
    comm = k2h_mb_prefill._comm_stream()
    dev = input_ids.device
    n = input_ids.shape[0]
    hid = model.config.hidden_size

    # zigzag ownership: per microbatch m, per rank, the (seq start, chunk lo, chunk hi) pieces
    pieces = [[[] for _ in range(W)] for _ in range(2)]
    s0 = 0
    for L in forward_batch.extend_seq_lens_cpu:
        b = [s0 + L * i // (2 * W) for i in range(2 * W + 1)]
        for r in range(W):
            pieces[0][r].append((s0, b[r], b[r + 1]))
            pieces[1][r].append((s0, b[2 * W - 1 - r], b[2 * W - r]))
        s0 += L
    mb = []
    for m in range(2):
        cnt = [sum(hi - lo for _, lo, hi in pieces[m][r]) for r in range(W)]
        nm = -(-max(cnt) // ALIGN) * ALIGN
        gidx, rows = [], []
        for r in range(W):
            for _, lo, hi in pieces[m][r]:
                gidx.append(torch.arange(lo, hi))
            rows.append(torch.arange(r * nm, r * nm + cnt[r]))
        gidx = torch.cat(gidx).to(dev)  # global index of each valid gathered row
        rows = torch.cat(rows).to(dev)  # position of each valid row in the gathered layout
        own = torch.cat([torch.arange(lo, hi) for _, lo, hi in pieces[m][R]]).to(dev)
        att, q0 = [], 0
        for s, lo, hi in pieces[m][R]:
            # cu_seqlens built once here: a per-layer host-to-device copy stalls the CPU
            cu_q = torch.tensor([0, hi - lo], dtype=torch.int32, device=dev)
            cu_k = torch.tensor([0, hi - s], dtype=torch.int32, device=dev)
            att.append((q0, q0 + hi - lo, s, hi, cu_q, cu_k))
            q0 += hi - lo
        mb.append(dict(nm=nm, n_own=cnt[R], gidx=gidx, rows=rows, own=own, att=att))
    loc = forward_batch.out_cache_loc.to(torch.int64)

    h0 = model.embed_tokens(input_ids)
    pos = []
    hs = []
    for d in mb:
        h = h0.new_zeros(d["nm"], hid)
        h[: d["n_own"]] = h0.index_select(0, d["own"])
        hs.append(h)
        p = positions.new_zeros(d["nm"])
        p[: d["n_own"]] = positions.index_select(0, d["own"])
        pos.append(p)
        d["loc"] = loc.index_select(0, d["gidx"])
    del h0
    res = [None, None]
    pend = [None, None]
    keep = [None, None]

    def coll(m, fn, *ts):
        # run a collective on the comm stream once the main stream produced its inputs
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            with nccl.change_state(enable=True):
                fn()
            ev = torch.cuda.Event()
            ev.record(comm)
        # the tensors stay referenced until the main stream has waited (no record_stream)
        keep[m] = ts
        pend[m] = ev

    def wait(m):
        if pend[m] is not None:
            main.wait_event(pend[m])
            pend[m] = None
            keep[m] = None

    def all_gather(m, t):
        out = torch.empty((W * t.shape[0],) + tuple(t.shape[1:]), dtype=t.dtype, device=dev)
        if t.element_size() == 1:
            coll(m, lambda: nccl.all_gather(out.view(torch.uint8), t.view(torch.uint8)), t, out)
        else:
            coll(m, lambda: nccl.all_gather(out, t), t, out)
        return out

    fp8_mlp = model.layers[0].mlp.gate_up_proj.weight.element_size() == 1
    if fp8_mlp:
        from sglang.srt.layers.quantization.fp8_utils import aiter_per1x128_quant
        import aiter

    at0 = model.layers[0].self_attn
    H, KVH, D = at0.num_heads * W, at0.num_kv_heads * W, at0.head_dim
    kvh = at0.num_kv_heads
    kg = torch.empty((n, KVH, D), dtype=hs[0].dtype, device=dev)
    vg = torch.empty_like(kg)

    for li, layer in enumerate(model.layers):
        at = layer.self_attn
        wqkv, wo = st[li]
        qs = []
        gkv = [None, None]
        # attention input: norm, full-head qkv, rope; gather the new K/V of all heads
        for m in range(2):
            wait(m)
            h = hs[m]
            if res[m] is None:
                res[m] = h
                x = layer.input_layernorm(h)
            else:
                x, res[m] = layer.input_layernorm(h, res[m])
            qkv = _linear(x, wqkv)
            q, k, v = qkv.split([H * D, KVH * D, KVH * D], dim=-1)
            q, k = at.rotary_emb(pos[m], q, k)
            kv = torch.cat([k.reshape(-1, KVH * D), v.reshape(-1, KVH * D)], dim=-1)
            qs.append(q)
            gkv[m] = all_gather(m, kv)
        xs = [None, None]
        for m in range(2):
            d = mb[m]
            wait(m)
            kvv = gkv[m].index_select(0, d["rows"])
            kvv = kvv.view(-1, 2, KVH, D)
            kg.index_copy_(0, d["gidx"], kvv[:, 0])
            vg.index_copy_(0, d["gidx"], kvv[:, 1])
            kc, vc = at._k2h_kv_bufs()
            kc.index_copy_(0, d["loc"], kvv[:, 0, R * kvh : (R + 1) * kvh])
            vc.index_copy_(0, d["loc"], kvv[:, 1, R * kvh : (R + 1) * kvh])
            q = qs[m].reshape(-1, H, D)
            o = q.new_zeros(d["nm"], H, D)
            for a, b, s, hi, cu_q, cu_k in d["att"]:
                r = flash_attn_varlen_func(
                    q[a:b].contiguous(), kg[s:hi], vg[s:hi], cu_q, cu_k, b - a, hi - s,
                    softmax_scale=at.attn.scaling, causal=True,
                )
                o[a:b] = r[0] if isinstance(r, (tuple, list)) else r
            ha = _linear(o.view(d["nm"], H * D), wo)
            x2, res[m] = layer.post_attention_layernorm(ha, res[m])
            if fp8_mlp:
                xq, xsc = aiter_per1x128_quant(x2, quant_dtype=aiter.dtypes.fp8, transpose_scale=False)
                gq = all_gather(m, xq)
                keep_q = keep[m]
                gs = all_gather(m, xsc.contiguous())
                keep[m] = keep[m] + keep_q
                xs[m] = (gq, gs)
            else:
                xs[m] = all_gather(m, x2)
        for m in range(2):
            wait(m)
            mlp = layer.mlp
            gu, _ = mlp.gate_up_proj(xs[m])
            part, _ = mlp.down_proj(mlp.act_fn(gu))
            out = part.new_empty(mb[m]["nm"], hid)
            coll(m, lambda part=part, out=out: nccl.reduce_scatter(out, part), part, out)
            hs[m] = out
    outs = []
    for m in range(2):
        wait(m)
        x, _ = model.norm(hs[m], res[m])
        outs.append(all_gather(m, x))
    final = outs[0].new_empty(n, hid)
    for m in range(2):
        wait(m)
        final.index_copy_(0, mb[m]["gidx"], outs[m].index_select(0, mb[m]["rows"]))
    return final
