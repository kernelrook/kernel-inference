"""GPU <-> host doorbell for the NVMe expert tier (the host side is ``ExpertTier`` in ``csrc/row_store/expert_tier.cpp``).

Every word has one writer and carries a sequence number, so nothing is ever reset:

  GPU   seq += 1 (device memory); req := [layer, n, ids...] each tagged seq; ready := seq
  host  once req's words all carry ready's seq: resp[i] := RAM slot, tagged seq; done := seq
  GPU   spin until done >= seq and every resp word carries seq; src_indices[i] := slot

With SDMA the GPU sends a negative layer code and tagged GPU destination slots alongside the expert IDs.
The host publishes a completion sequence for each bank group once its copies finish.

On ROCm the host saw a request flag beside an earlier request's layer (an L2 write-back of a line the host
had reset in the 0/1 protocol), a WAIT then read the previous answer, and plain or volatile kernel loads of
host memory hit stale cache lines; copy nodes around stream memops were out of order on graph replay too. A
stale word now shows an old tag and is waited out. Host memory is read with system-scope acquire loads
(``atomic_add(p, 0)``, which lowers to a ``scope:SCOPE_SYS`` load), and the request is written back with a
system-scope release before and after the flag (without the second the flag can sit in L2 until an unrelated
write-back: 36 ms per resolve on gfx1201).

Loading a kernel's module inside a graph capture can invalidate it, so the kernels take no value specialization
(one compiled variant per call shape, whatever the layer or address) and ``warm_doorbell`` loads them up front.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_REQUEST_ARGS = ["src_ptr", "dst_ptr", "count_ptr", "seq_ptr", "fence_ptr", "req_addr", "ready_addr", "layer", "n_max"]
_PREFETCH_ARGS = ["src_ptr", "seq_ptr", "fence_ptr", "ids_addr", "flag_addr", "n"]
_ANSWER_ARGS = ["dst_ptr", "count_ptr", "seq_ptr", "done_addr", "resp_addr", "n_max"]
# any length: the kernels loop over blocks, so the block size does not follow the request
_BLOCK = 512
# tags are the low 31 bits of the sequence number, in the high half of each 64-bit word
_TAG_MASK = tl.constexpr(0x7FFFFFFF)
_LOW = tl.constexpr(0xFFFFFFFF)


@triton.jit
def _release_sys(fence_ptr):
    tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")


@triton.jit(do_not_specialize=_REQUEST_ARGS, do_not_specialize_on_alignment=_REQUEST_ARGS)
def _post_request_kernel(src_ptr, dst_ptr, count_ptr, seq_ptr, fence_ptr, req_addr, ready_addr, layer, n_max,
                         DMA: tl.constexpr, BLOCK: tl.constexpr):
    seq = tl.load(seq_ptr) + 1
    tl.store(seq_ptr, seq)
    tag = (seq & _TAG_MASK) << 32
    n = tl.minimum(tl.load(count_ptr), n_max)
    req = req_addr.to(tl.pointer_type(tl.int64))
    offs = tl.arange(0, BLOCK)
    for start in range(0, n, BLOCK):
        mask = start + offs < n
        ids = tl.load(src_ptr + start + offs, mask=mask).to(tl.int64) & _LOW
        tl.store(req + 2 + start + offs, tag | ids, mask=mask)
        if DMA:
            slots = tl.load(dst_ptr + start + offs, mask=mask).to(tl.int64) & _LOW
            tl.store(req + 2 + n_max + start + offs, tag | slots, mask=mask)
    if DMA:
        layer = -1 - layer
    tl.store(req, tag | (layer.to(tl.int64) & _LOW))
    tl.store(req + 1, tag | n)
    tl.debug_barrier()
    _release_sys(fence_ptr)
    tl.store(ready_addr.to(tl.pointer_type(tl.int64)), seq)
    _release_sys(fence_ptr)


@triton.jit(do_not_specialize=_PREFETCH_ARGS, do_not_specialize_on_alignment=_PREFETCH_ARGS)
def _post_prefetch_kernel(src_ptr, seq_ptr, fence_ptr, ids_addr, flag_addr, n, BLOCK: tl.constexpr):
    # a hint: the host reads the ids when the flag moves on, and a stale id only mispredicts
    seq = tl.load(seq_ptr) + 1
    tl.store(seq_ptr, seq)
    ids = ids_addr.to(tl.pointer_type(tl.int32))
    offs = tl.arange(0, BLOCK)
    for start in range(0, n, BLOCK):
        mask = start + offs < n
        tl.store(ids + start + offs, tl.load(src_ptr + start + offs, mask=mask).to(tl.int32), mask=mask)
    tl.debug_barrier()
    _release_sys(fence_ptr)
    tl.store(flag_addr.to(tl.pointer_type(tl.int64)), seq)
    _release_sys(fence_ptr)


@triton.jit(do_not_specialize=_ANSWER_ARGS, do_not_specialize_on_alignment=_ANSWER_ARGS)
def _wait_answer_kernel(dst_ptr, count_ptr, seq_ptr, done_addr, resp_addr, n_max, BLOCK: tl.constexpr):
    seq = tl.load(seq_ptr)
    tag = seq & _TAG_MASK
    done = done_addr.to(tl.pointer_type(tl.int64))
    while tl.atomic_add(done, 0, sem="acquire", scope="sys") < seq:
        pass
    n = tl.minimum(tl.load(count_ptr), n_max)
    resp = resp_addr.to(tl.pointer_type(tl.int64))
    offs = tl.arange(0, BLOCK)
    for start in range(0, n, BLOCK):
        mask = start + offs < n
        words = tl.atomic_add(resp + start + offs, 0, mask=mask, sem="acquire", scope="sys")
        while tl.sum(((words >> 32) != tag) & mask, axis=0) > 0:
            words = tl.atomic_add(resp + start + offs, 0, mask=mask, sem="acquire", scope="sys")
        tl.store(dst_ptr + start + offs, (words & _LOW).to(tl.int32), mask=mask)


def post_request(src: torch.Tensor, count: torch.Tensor, seq: torch.Tensor, fence: torch.Tensor, req_addr: int,
                 ready_addr: int, layer: int, n_max: int, *, dma_dst: torch.Tensor | None = None) -> None:
    """Tag ``[layer, n, src[:n]]`` (n = ``min(count[0], n_max)``) into pinned ``req_addr``, then ready := the new seq."""
    _post_request_kernel[(1,)](src, src if dma_dst is None else dma_dst, count, seq, fence, req_addr, ready_addr,
                              layer, n_max, DMA=dma_dst is not None, BLOCK=_BLOCK, num_warps=1)


def post_prefetch_ids(src: torch.Tensor, n: int, seq: torch.Tensor, fence: torch.Tensor, ids_addr: int,
                      flag_addr: int) -> None:
    """``src[:n]`` as int32 into pinned ``ids_addr``, then flag := this layer's next seq (``seq`` is its device counter)."""
    _post_prefetch_kernel[(1,)](src, seq, fence, ids_addr, flag_addr, n, BLOCK=_BLOCK, num_warps=1)


def wait_answer(dst: torch.Tensor, count: torch.Tensor, seq: torch.Tensor, done_addr: int, resp_addr: int,
                n_max: int) -> None:
    """Spin until the host answered the current seq, then ``dst[:n]`` := the answer's slots."""
    _wait_answer_kernel[(1,)](dst, count, seq, done_addr, resp_addr, n_max, BLOCK=_BLOCK, num_warps=1)


@triton.jit(do_not_specialize=["seq_ptr", "done_addr"], do_not_specialize_on_alignment=["seq_ptr", "done_addr"])
def _wait_dma_kernel(seq_ptr, done_addr):
    seq = tl.load(seq_ptr)
    done = done_addr.to(tl.pointer_type(tl.int64))
    while tl.atomic_add(done, 0, sem="acquire", scope="sys") < seq:
        pass


def wait_dma(seq: torch.Tensor, done_addr: int) -> None:
    _wait_dma_kernel[(1,)](seq, done_addr, num_warps=1)


def warm_doorbell(device: torch.device, *, decode_dma: bool = False) -> None:
    """Load every doorbell variant now (int32 / int64 source ids) against scratch memory: an answered request of
    no experts, so nothing spins."""
    scratch = torch.zeros(4, dtype=torch.int64, pin_memory=True)
    base = scratch.data_ptr()
    fence = torch.zeros(1, dtype=torch.int32, device=device)
    seq = torch.zeros(1, dtype=torch.int64, device=device)
    none = torch.zeros(1, dtype=torch.int64, device=device)
    scratch[3] = 1  # done for seq 1
    for dtype in (torch.int32, torch.int64):
        src = torch.zeros(1, dtype=dtype, device=device)
        post_prefetch_ids(src, 1, seq, fence, base, base + 8)
    seq.zero_()
    post_request(torch.zeros(1, dtype=torch.int32, device=device), none, seq, fence, base, base + 16, 0, 0)
    wait_answer(torch.zeros(1, dtype=torch.int32, device=device), none, seq, base + 24, base, 0)
    if decode_dma:
        seq.zero_()
        src = torch.zeros(1, dtype=torch.int32, device=device)
        post_request(src, none, seq, fence, base, base + 16, 0, 0, dma_dst=src)
        wait_dma(seq, base + 24)
    torch.cuda.synchronize(device)


__all__ = ["post_request", "post_prefetch_ids", "wait_answer", "wait_dma", "warm_doorbell"]
