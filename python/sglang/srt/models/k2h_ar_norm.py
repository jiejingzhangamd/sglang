"""Decode-sized all-reduce fused with residual add and grouped RMSNorm.

Each rank holds fp32 split-K partials [SPLITK, M, H] of a row-parallel linear. For
every (row, norm group) and destination rank a program sums its splits and writes
the slice into the destination's uncached IPC buffer as 64-bit words carrying the
epoch, so no separate flags or fences are needed. The destination's own program
polls until all words are current, then reduces, adds the residual and normalizes.
Per-program epoch counters live on the device, so the kernel replays inside CUDA
graphs; slots alternate by epoch parity (a source can only run one epoch ahead)."""

import ctypes

import torch
import triton
import triton.language as tl

MMAX = 16
GMAX = 8


@triton.jit
def _ar_norm_kernel(part_ptr, res_ptr, w_ptr, out_ptr, rout_ptr, data_ptrs, flag_ptrs, cnt_ptr,
                    M, eps, RANK: tl.constexpr, W: tl.constexpr, H: tl.constexpr,
                    G: tl.constexpr, GS: tl.constexpr, BS: tl.constexpr, SPLITK: tl.constexpr,
                    MM: tl.constexpr, HAS_RES: tl.constexpr, ZC: tl.constexpr):
    # program (pid, dst): send this (row, group) slice to rank dst and raise its flag;
    # the dst == RANK program also gathers all sources and finishes the norm.
    pid = tl.program_id(0)
    dst = tl.program_id(1)
    m = pid // G
    g = pid % G
    c = cnt_ptr + pid * W + dst
    e = tl.load(c) + 1
    par = e % 2
    i = tl.arange(0, BS)
    msk = i < GS
    offs = g * GS + i
    x = tl.zeros([BS], dtype=tl.float32)
    for s in tl.static_range(SPLITK):
        x += tl.load(part_ptr + (s * M + m) * H + offs, mask=msk, other=0.0)
    base = tl.load(data_ptrs + dst).to(tl.pointer_type(tl.float32))
    tl.store(base + ((par * W + RANK) * MM + m) * H + offs, x, mask=msk)
    # all threads' data stores retire before the release flag write
    tl.debug_barrier()
    fb = tl.load(flag_ptrs + dst).to(tl.pointer_type(tl.int32))
    tl.atomic_xchg(fb + pid * W + RANK, e, sem="release", scope="sys")
    tl.store(c, e)
    if dst == RANK:
        mf = tl.load(flag_ptrs + RANK).to(tl.pointer_type(tl.int32))
        for s in tl.static_range(W):
            while tl.atomic_add(mf + pid * W + s, 0, sem="acquire", scope="sys") < e:
                pass
        mine = tl.load(data_ptrs + RANK).to(tl.pointer_type(tl.float32))
        acc = tl.zeros([BS], dtype=tl.float32)
        for s in tl.static_range(W):
            acc += tl.load(mine + ((par * W + s) * MM + m) * H + offs, mask=msk, other=0.0,
                           cache_modifier=".cv")
        h = acc.to(tl.bfloat16).to(tl.float32)
        if HAS_RES:
            h = h + tl.load(res_ptr + m * H + offs, mask=msk, other=0.0).to(tl.float32)
            h = h.to(tl.bfloat16).to(tl.float32)
            tl.store(rout_ptr + m * H + offs, h.to(tl.bfloat16), mask=msk)
        var = tl.sum(tl.where(msk, h * h, 0.0), axis=0) / GS
        w = tl.load(w_ptr + offs, mask=msk, other=0.0).to(tl.float32)
        if ZC:
            w = w + 1.0
        tl.store(out_ptr + m * H + offs, (h * tl.rsqrt(var + eps) * w).to(tl.bfloat16), mask=msk)


class _IpcHandle(ctypes.Structure):
    _fields_ = [("reserved", ctypes.c_byte * 64)]


class _Hip:
    def __init__(self):
        # bind to the HIP runtime this process already uses (torch's), not a second copy
        torch.cuda.init()
        path = "libamdhip64.so"
        with open("/proc/self/maps") as f:
            for line in f:
                if "libamdhip64.so" in line:
                    path = line.split()[-1]
                    break
        self.lib = ctypes.CDLL(path)

    def check(self, r, what):
        if r != 0:
            raise RuntimeError(f"{what} failed: {r}")

    def malloc_uncached(self, size):
        p = ctypes.c_void_p()
        # hipDeviceMallocUncached = 0x3
        self.check(self.lib.hipExtMallocWithFlags(ctypes.byref(p), ctypes.c_size_t(size), 3),
                   "hipExtMallocWithFlags")
        self.check(self.lib.hipMemset(p, 0, ctypes.c_size_t(size)), "hipMemset")
        return p.value

    def ipc_handle(self, ptr):
        h = _IpcHandle()
        self.check(self.lib.hipIpcGetMemHandle(ctypes.byref(h), ctypes.c_void_p(ptr)),
                   "hipIpcGetMemHandle")
        return bytes(h.reserved)

    def ipc_open(self, handle):
        p = ctypes.c_void_p()
        h = _IpcHandle.from_buffer_copy(handle)
        # hipIpcMemLazyEnablePeerAccess = 1
        self.check(self.lib.hipIpcOpenMemHandle(ctypes.byref(p), h, ctypes.c_uint(1)),
                   "hipIpcOpenMemHandle")
        return p.value


class ArNorm:
    """Fused decode all-reduce + residual + grouped RMSNorm over a tensor-parallel group.
    Must be constructed on every rank of the group (it exchanges IPC handles)."""

    def __init__(self, coordinator, hidden):
        import torch.distributed as dist

        group = coordinator.cpu_group
        self.name = coordinator.unique_name
        self.rank, self.world, self.hidden = coordinator.rank_in_group, coordinator.world_size, hidden
        device = torch.device("cuda", torch.cuda.current_device())
        hip = _Hip()
        mine = [hip.malloc_uncached(2 * self.world * MMAX * hidden * 4),
                hip.malloc_uncached(MMAX * GMAX * self.world * 4)]
        hs = [None] * self.world
        dist.all_gather_object(hs, [hip.ipc_handle(p) for p in mine], group=group)
        ptrs = [[mine[k] if r == self.rank else hip.ipc_open(hs[r][k])
                 for r in range(self.world)] for k in range(2)]
        self.data_ptrs = torch.tensor(ptrs[0], dtype=torch.int64, device=device)
        self.flag_ptrs = torch.tensor(ptrs[1], dtype=torch.int64, device=device)
        self.cnt = torch.zeros(MMAX * GMAX * self.world, dtype=torch.int32, device=device)
        torch.cuda.synchronize()
        dist.barrier(group=group)

    def __call__(self, part, splitk, residual, weight, n_groups, eps, zero_centered=False):
        M, H = part.shape[-2], part.shape[-1]
        assert M <= MMAX and n_groups <= GMAX and H == self.hidden
        gs = H // n_groups
        out = torch.empty((M, H), dtype=torch.bfloat16, device=part.device)
        rout = torch.empty_like(out) if residual is not None else out
        _ar_norm_kernel[(M * n_groups, self.world)](
            part, residual if residual is not None else out, weight, out, rout,
            self.data_ptrs, self.flag_ptrs, self.cnt, M, eps,
            RANK=self.rank, W=self.world, H=H, G=n_groups, GS=gs,
            BS=triton.next_power_of_2(gs), SPLITK=splitk, MM=MMAX,
            HAS_RES=residual is not None, ZC=zero_centered, num_warps=4)
        return (out, rout) if residual is not None else out
