"""Row-invariant mode for the DeepSeek-V4 / V4.1 decode kernels.

Inside :func:`rows_invariant`, a batch of decode rows gives every row the bits a one-row decode of it would: the
kernels whose arithmetic otherwise follows the batch (the fp8 GEMV's GEMM fallback above one row, the router's
GEMV, the paged attention's split count, ...) run each row the one-row way. A speculative verify needs it: its rows
must reproduce the plain decode step at their positions exactly. The flag is read when a kernel is launched, so a
CUDA graph captured inside the mode keeps it.
"""

from __future__ import annotations

from contextlib import contextmanager

import os

import torch

_active = False


@contextmanager
def rows_invariant():
    global _active
    previous, _active = _active, True
    try:
        yield
    finally:
        _active = previous


def rows_invariant_active() -> bool:
    return _active


# BLAS picks a GEMM's algorithm, and so each row's rounding, from the row count. Prefill runs those GEMMs on
# pieces of at most this many rows, so a prompt chunked at any multiple of it computes every row exactly as
# chunks of this size do: a bigger --max-prefill-length changes speed, not bits.
PREFILL_PIECE_ROWS = 2048
# A layer-major prefill runs the routed experts of this many consecutive rows (whole pieces) in one launch: each
# row's bits are those of its own piece (the grouped fp4 GEMM is row-independent), the expert dequant is shared.
# research: FREETOKEN_PREFILL_MOE_GROUP_ROWS (a multiple of PREFILL_PIECE_ROWS); more rows per expert per launch
PREFILL_MOE_GROUP_ROWS = int(os.environ.get("FREETOKEN_PREFILL_MOE_GROUP_ROWS", "4096"))
assert PREFILL_MOE_GROUP_ROWS % PREFILL_PIECE_ROWS == 0, PREFILL_MOE_GROUP_ROWS


def in_row_pieces(fn, x: torch.Tensor):
    """``fn(x)`` evaluated on consecutive ``PREFILL_PIECE_ROWS``-row pieces of ``x`` and concatenated along
    dim 0; ``fn`` may return a tensor or a tuple of tensors."""
    n = x.shape[0]
    if n <= PREFILL_PIECE_ROWS:
        return fn(x)
    parts = [fn(x[i : i + PREFILL_PIECE_ROWS]) for i in range(0, n, PREFILL_PIECE_ROWS)]
    if isinstance(parts[0], tuple):
        return tuple(torch.cat(p) for p in zip(*parts))
    return torch.cat(parts)


__all__ = ["rows_invariant", "rows_invariant_active", "in_row_pieces", "PREFILL_PIECE_ROWS", "PREFILL_MOE_GROUP_ROWS"]
