"""Research: GPU real-time stamps (100 MHz on RDNA) at fixed points of a decode forward, CUDA-graph safe.

``FREETOKEN_DSV41_STAMPS=1``: each decode MoE layer stamps ``POINTS`` moments into a device ring of ``RING``
forwards; the forward counter bumps at layer 0's first point. ``snapshot()`` returns (counter, stamps
[RING, layers, POINTS], tier seq [RING, layers]) for offline analysis."""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("FREETOKEN_DSV41_STAMPS") == "1"
POINTS = 16  # 0 MoE start, 1 router + post, 2 shared, 3 tier answer, 4 copy done, 5 routed done,
# 6 block entry, 7 attention input, 8 q/kv, 9 compressor/indexer, 10 attend, 11 wo,
# 12 compressor + stores, 13 indexer select (temporary research split)
RING = 4096


@triton.jit
def _stamp_kernel(buf, ctr, seqs, seq_src, layer, point, LAYERS: tl.constexpr, POINTS_: tl.constexpr,
                  RING_: tl.constexpr, BUMP: tl.constexpr, HAS_SEQ: tl.constexpr):
    c = tl.load(ctr)
    if BUMP:
        c = c + 1
        tl.store(ctr, c)
    t = tl.inline_asm_elementwise("s_sendmsg_rtn_b64 $0, sendmsg(MSG_RTN_GET_REALTIME)\ns_wait_kmcnt 0x0", "=s",
                                  [], dtype=tl.int64, is_pure=False, pack=1)
    slot = c % RING_
    tl.store(buf + (slot * LAYERS + layer) * POINTS_ + point, t)
    if HAS_SEQ:
        tl.store(seqs + slot * LAYERS + layer, tl.load(seq_src))


class GpuStamps:
    def __init__(self, layers: int, device):
        self.layers = layers
        self.buf = torch.zeros(RING, layers, POINTS, dtype=torch.int64, device=device)
        self.seqs = torch.zeros(RING, layers, dtype=torch.int64, device=device)
        self.ctr = torch.zeros(1, dtype=torch.int64, device=device)

    def stamp(self, layer: int, point: int, seq: torch.Tensor | None = None) -> None:
        if not 0 <= layer < self.layers:
            return
        _stamp_kernel[(1,)](self.buf, self.ctr, self.seqs, seq if seq is not None else self.ctr, layer, point,
                            LAYERS=self.layers, POINTS_=POINTS, RING_=RING, BUMP=layer == 0 and point == 0,
                            HAS_SEQ=seq is not None)

    def snapshot(self):
        return int(self.ctr.item()), self.buf.cpu(), self.seqs.cpu()


STAMPS: GpuStamps | None = None


def stamp(layer: int, point: int, seq: torch.Tensor | None = None) -> None:
    if STAMPS is not None and not get_prefill():
        STAMPS.stamp(layer, point, seq)


def get_prefill() -> bool:
    from kernel_inference.core import get_global_ctx

    return get_global_ctx().batch.is_prefill
