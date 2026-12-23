# Two-microbatch prefill for dense K2-Horizon models under tensor parallelism.
#
# A long prefill batch is split into two token halves A and B (a sequence may
# straddle the cut). Each sublayer (attention, MLP) runs A then B, and the
# tensor-parallel all-reduce of one half runs on a side stream while the other
# half computes. Tokens in B attend over their prefix plus their part of A plus
# themselves, so causal results match the unsplit pass.
#
# At TP1 with fp8 weights the batch runs as one piece padded to a multiple of
# PAD tokens: the block-scale GEMMs lose 6% on unaligned token counts (7B TP1:
# 8341 tokens 118.5 ms, 8448 tokens 110.4 ms). Pad tokens extend the last
# sequence, so causal attention keeps real tokens from seeing them; their KV is
# not cached and their outputs are dropped. Under TP the split halves are not
# padded (the padded second half measured slower).
import torch

MIN_TOKENS = 4096
PAD = 256
# at TP8 (cheap all-reduce) below about this many tokens x hidden the split costs
# more than the hidden all-reduce saves (3.7B/7B at 8192 tokens); TP2/TP4 always gain
MIN_TOKEN_HIDDEN_TP8 = 40_000_000
_COMM = [None]


def _comm_stream():
    if _COMM[0] is None:
        _COMM[0] = torch.cuda.Stream()
    return _COMM[0]


def _eligible(model, input_ids, forward_batch, input_embeds, pp_proxy_tensors):
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.models.xllm import XllmAttention, XllmGroupRMSNorm, XllmMLP

    if input_embeds is not None or pp_proxy_tensors is not None:
        return False
    tp = get_tp_group().world_size
    if input_ids.shape[0] < MIN_TOKENS:
        return False
    if tp == 1 and (
        input_ids.shape[0] % PAD == 0
        # the unaligned-M penalty is in the fp8 block-scale GEMMs; bf16 GEMMs do not
        # lose on it and the padded pass is then a little slower (3.7B: 82.2 -> 83.8 ms)
        or model.layers[0].mlp.gate_up_proj.weight.dtype.itemsize != 1
    ):
        return False
    if (
        get_tp_group().world_size >= 8
        and input_ids.shape[0] * model.config.hidden_size < MIN_TOKEN_HIDDEN_TP8
    ):
        return False
    fm = forward_batch.forward_mode
    if not fm.is_extend() or fm.is_target_verify() or forward_batch.spec_info is not None:
        return False
    if forward_batch.extend_prefix_lens_cpu is None or forward_batch.extend_seq_lens_cpu is None:
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    if not isinstance(forward_batch.out_cache_loc, torch.Tensor):
        return False
    ok = getattr(model, "_k2h_mb_ok", None)
    if ok is None:
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled

        ok = (
            not is_dp_attention_enabled()
            and model.pp_group.world_size == 1
            and isinstance(model.norm, XllmGroupRMSNorm)
            and all(
                type(l.self_attn) is XllmAttention
                and isinstance(l.mlp, XllmMLP)
                and isinstance(l.input_layernorm, XllmGroupRMSNorm)
                and isinstance(l.post_attention_layernorm, XllmGroupRMSNorm)
                and l.self_attn.head_dim == 128
                for l in model.layers
            )
        )
        model._k2h_mb_ok = ok
    if not ok:
        return False
    if tp > 1 and getattr(get_tp_group(), "pynccl_comm", None) is None:
        return False
    kb, _ = model.layers[0].self_attn._k2h_kv_bufs()
    return kb is not None


def try_forward(model, input_ids, positions, forward_batch, input_embeds=None, pp_proxy_tensors=None):
    """Return the final normed hidden states, or None when not applicable."""
    if not _eligible(model, input_ids, forward_batch, input_embeds, pp_proxy_tensors):
        return None
    from aiter import flash_attn_varlen_func
    from sglang.srt.models.k2h_rope_kv import rope_and_store_kv
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    single = tp.world_size == 1
    nccl = None if single else tp.pynccl_comm
    main = torch.cuda.current_stream()
    comm = None if single else _comm_stream()
    dev = input_ids.device

    n = input_ids.shape[0]
    pad = -n % PAD if single else 0
    if single:
        spans = ((0, n),)
    else:
        cut = (n // 2) // PAD * PAD
        spans = ((0, cut), (cut, n))
    from sglang.srt.model_executor.forward_context import get_req_to_token_pool

    r2t = get_req_to_token_pool().req_to_token
    rows = [
        r2t.index_select(0, forward_batch.req_pool_indices[i : i + 1])[0]
        for i in range(forward_batch.batch_size)
    ]
    meta = []
    for a, b in spans:
        # per sequence: the part of its extend tokens inside [a, b) and the KV it sees
        qs, ks, kidx, s0 = [0], [0], [], 0
        for i, (p, e) in enumerate(
            zip(forward_batch.extend_prefix_lens_cpu, forward_batch.extend_seq_lens_cpu)
        ):
            lo, hi = max(a, s0), min(b, s0 + e)
            if lo < hi:
                kl = p + hi - s0
                qs.append(qs[-1] + hi - lo)
                ks.append(ks[-1] + kl)
                kidx.append(rows[i][:kl])
            s0 += e
        if b == n:
            # pad tokens extend the last sequence; their K/V come from the pass itself
            qs[-1] += pad
            ks[-1] += pad
        cu_q = torch.tensor(qs, dtype=torch.int32, device=dev)
        cu_k = torch.tensor(ks, dtype=torch.int32, device=dev)
        mq = max(x - y for x, y in zip(qs[1:], qs))
        mk = max(x - y for x, y in zip(ks[1:], ks))
        # the first piece without cached prefixes attends exactly its own K/V
        own = a == 0 and not any(forward_batch.extend_prefix_lens_cpu)
        kidx = None if own else torch.cat(kidx).to(torch.int64)
        meta.append((a, b, cu_q, cu_k, kidx, mq, mk))
    loc = forward_batch.out_cache_loc.to(torch.int64)

    if pad:
        input_ids = torch.cat([input_ids, input_ids.new_zeros(pad)])
        tail = positions[-1:] + torch.arange(1, pad + 1, device=dev, dtype=positions.dtype)
        positions = torch.cat([positions, tail])
    h0 = model.embed_tokens(input_ids)
    spans_p = [(a, b + pad if b == n else b) for a, b in spans]
    hs = [h0[a:b] for a, b in spans_p]
    res = [None, None]
    pend = [None, None]

    def reduce_async(m, t):
        if single:
            hs[m] = t
            return
        # all-reduce half m on the comm stream; the main stream waits only when it consumes it
        comm.wait_stream(main)
        with torch.cuda.stream(comm):
            # RCCL holds fewer CUs than the IPC all-reduce kernels while GEMMs run;
            # pynccl, unlike c10d, does not stash the tensor until a watchdog poll
            with nccl.change_state(enable=True):
                nccl.all_reduce(t)
            ev = torch.cuda.Event()
            ev.record(comm)
        # no record_stream: the CPU runs far ahead, so blocks pinned to the comm
        # stream stay unreusable and the allocator keeps growing. hs[m] keeps t
        # alive until take(m) has made the main stream wait for the reduce.
        hs[m] = t
        pend[m] = ev

    def take(m):
        if pend[m] is not None:
            main.wait_event(pend[m])
            pend[m] = None
        return hs[m]

    def norm(layer_norm, m):
        h = take(m)
        if res[m] is None:
            res[m] = h
            return layer_norm(h)
        out, res[m] = layer_norm(h, res[m])
        return out

    for layer in model.layers:
        at = layer.self_attn
        ra = at.attn
        H, KVH, D = at.num_heads, at.num_kv_heads, at.head_dim
        for m, (a, b, cu_q, cu_k, kidx, mq, mk) in enumerate(meta):
            pb = b + pad if b == n else b
            x = norm(layer.input_layernorm, m)
            qkv, _ = at.qkv_proj(x)
            q, k, v = qkv.split([at.q_size, at.kv_size, at.kv_size], dim=-1)
            kc, vc = at._k2h_kv_bufs()
            if getattr(at, "k2h_perm_rope", False):
                # one launch: rope on q/k in place + K/V store for the real tokens
                # (pad tokens keep un-roped q/k; only pad rows read them)
                rope_and_store_kv(
                    positions[a:b], q, k, v, at.rotary_emb.cos_sin_cache_as(q.dtype),
                    loc[a:b], kc, vc, H, KVH, D, at.rotary_emb.rotary_dim,
                )
                k = k.reshape(-1, KVH, D)
                v = v.reshape(-1, KVH, D)
            else:
                if at.use_xllm_partial_rope:
                    q, k = at._apply_partial_rope(positions[a:pb], q, k)
                else:
                    q, k = at.rotary_emb(positions[a:pb], q, k)
                k = k.reshape(-1, KVH, D)
                v = v.reshape(-1, KVH, D)
                kc.index_copy_(0, loc[a:b], k[: b - a])
                vc.index_copy_(0, loc[a:b], v[: b - a])
            if kidx is None:
                ks_, vs_ = k, v
            else:
                # pad tokens only ever extend a piece that attends its own K/V
                ks_, vs_ = kc.index_select(0, kidx), vc.index_select(0, kidx)
            o = flash_attn_varlen_func(
                q.contiguous().view(-1, H, D),
                ks_,
                vs_,
                cu_q, cu_k, mq, mk,
                softmax_scale=ra.scaling, causal=True,
            )
            if isinstance(o, (tuple, list)):
                o = o[0]
            out, _ = at.o_proj(o.reshape(-1, H * D))
            reduce_async(m, out)
        for m in range(len(spans)):
            x = norm(layer.post_attention_layernorm, m)
            reduce_async(m, layer.mlp(x))
    outs = [norm(model.norm, m) for m in range(len(spans))]
    if pad:
        outs[-1] = outs[-1][: outs[-1].shape[0] - pad]
    return outs[0] if single else torch.cat(outs, dim=0)
