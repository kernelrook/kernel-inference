"""bf16 single-row GEMV for decode, where hipBLASLt's skinny GEMMs read far below HBM bandwidth.

``out[0, :n] = x[0] @ weight[:n].T`` with fp32 accumulation and one bf16 rounding at the store,
like ``F.linear``; only the accumulation order differs. On the R9700 the Qwen3.8 hyper-connection
down projection (336 x 10240) drops from ~63 to ~14 us per call.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch
import triton
import triton.language as tl

from kernel_inference.kernel.triton.activation import _LOG2E, _fast_ex2


@triton.jit
def _decode_gemv_kernel(x_ptr, w_ptr, out_ptr, gate_ptr, N, stride_w, K: tl.constexpr,
                        BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, SILU_INPUT: tl.constexpr = False,
                        GATE_HEAD_DIM: tl.constexpr = 0):
    pid = tl.program_id(0)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + n[:, None] * stride_w + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0.0)
        if SILU_INPUT:
            # x_ptr holds [gate | up]; _act_and_mul_kernel's SiLU and bf16 store, recomputed per program.
            gate = tl.load(x_ptr + k, k < K, 0.0).to(tl.float32)
            up = tl.load(x_ptr + K + k, k < K, 0.0).to(tl.float32)
            x = (gate / (1.0 + _fast_ex2(-gate * _LOG2E)) * up).to(tl.bfloat16)
        elif GATE_HEAD_DIM > 0:
            # x * sigmoid(gate) as torch computes it (bf16 sigmoid, bf16 product); gate rows interleave with q per head.
            o = tl.load(x_ptr + k, k < K, 0.0).to(tl.float32)
            g = tl.load(gate_ptr + (k // GATE_HEAD_DIM) * (2 * GATE_HEAD_DIM) + k % GATE_HEAD_DIM, k < K, 0.0)
            x = (o * tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        else:
            x = tl.load(x_ptr + k, k < K, 0.0)
        acc += w.to(tl.float32) * x.to(tl.float32)[None, :]
    tl.store(out_ptr + n, tl.sum(acc, 1).to(out_ptr.dtype.element_ty), n < N)


def decode_gemv(x: torch.Tensor, weight: torch.Tensor, n: int | None = None, *, silu_input: bool = False,
                gate: torch.Tensor | None = None) -> torch.Tensor:
    """``x [1, K]`` bf16, ``weight [N, K]`` bf16 (unit inner stride) -> ``[1, n]`` bf16; rows past ``n`` are not read.

    ``silu_input``: ``x`` is ``[1, 2K]`` gate|up and the GEMV reads ``silu_and_mul(x)``, bit-identical to that pair.
    ``gate``: ``[1, heads, head_dim]`` view whose head stride is ``2 * head_dim``; the GEMV reads
    ``x * sigmoid(gate)``, bit-identical to that pair."""
    rows, K = x.shape
    K = K // 2 if silu_input else K
    assert rows == 1 and x.is_contiguous() and weight.stride(1) == 1 and weight.shape[1] == K
    assert not silu_input or x.dtype == torch.bfloat16
    gate_head_dim = 0
    if gate is not None:
        gate_head_dim = gate.shape[-1]
        assert not silu_input and x.dtype == gate.dtype == torch.bfloat16 and gate.shape[0] == 1
        assert gate.numel() == K and gate.stride(-1) == 1 and gate.stride(-2) == 2 * gate_head_dim
    n = weight.shape[0] if n is None else n
    out = x.new_empty((1, n))
    # R9700 sweep: one row per program for the 10240-wide mixer input, four rows of 512 otherwise.
    block_n, block_k = (1, 1024) if K >= 8192 else (4, 512)
    _decode_gemv_kernel[(triton.cdiv(n, block_n),)](x, weight, out, x if gate is None else gate, n, weight.stride(0), K=K,
                                                    BLOCK_N=block_n, BLOCK_K=block_k, SILU_INPUT=silu_input,
                                                    GATE_HEAD_DIM=gate_head_dim, num_warps=4)
    return out


@triton.jit
def _decode_gemv_pair_kernel(x_ptr, first_ptr, second_ptr, out_ptr, N, stride_first, stride_second,
                             FIRST_N: tl.constexpr, K: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    if pid * BLOCK_N < FIRST_N:
        w_ptr, rows, stride_w = first_ptr, n, stride_first
    else:
        w_ptr, rows, stride_w = second_ptr, n - FIRST_N, stride_second
    acc = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + rows[:, None] * stride_w + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0.0)
        x = tl.load(x_ptr + k, k < K, 0.0)
        acc += w.to(tl.float32) * x.to(tl.float32)[None, :]
    tl.store(out_ptr + n, tl.sum(acc, 1).to(out_ptr.dtype.element_ty), n < N)


def decode_gemv_pair(x: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """Apply two decode projections in one launch, preserving their original weight storage."""
    K = x.shape[1]
    block_n, block_k = (1, 1024) if K >= 8192 else (4, 512)
    assert x.shape[0] == 1 and x.is_contiguous()
    assert first.shape[1] == second.shape[1] == K and first.stride(1) == second.stride(1) == 1
    assert x.dtype == first.dtype == second.dtype == torch.bfloat16 and first.shape[0] % block_n == 0
    n = first.shape[0] + second.shape[0]
    out = x.new_empty((1, n))
    # The boundary aligns to a row tile, so both projections keep decode_gemv's reduction order.
    _decode_gemv_pair_kernel[(triton.cdiv(n, block_n),)](
        x, first, second, out, n, first.stride(0), second.stride(0), FIRST_N=first.shape[0], K=K,
        BLOCK_N=block_n, BLOCK_K=block_k, num_warps=4)
    return out


@triton.jit
def _hc_up_gate_mix_kernel(lora_ptr, rn_ptr, w_ptr, out_ptr, stride_w, LOWRANK: tl.constexpr, HC_DIM: tl.constexpr,
                           HC: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_I: tl.constexpr = 1):
    # A program owns hidden indices i: the HC up-projection rows {s * HC_DIM + i} feed exactly out[i].
    s = tl.arange(0, HC)
    k = tl.arange(0, BLOCK_K)
    x = tl.load(lora_ptr + k, k < LOWRANK, 0.0).to(tl.float32) / HC
    # Every intermediate is rounded to bf16 where the unfused hc_silu / gemv / hc_gate_mix chain stores it.
    x = (x * tl.sigmoid(x)).to(tl.bfloat16)
    for j in tl.static_range(BLOCK_I):
        # Each index keeps its own [HC, BLOCK_K] tile, so every row sums in the same order as one index per program.
        i = tl.program_id(0) * BLOCK_I + j
        rows = s * HC_DIM + i
        acc = tl.zeros((HC, BLOCK_K), tl.float32)
        w = tl.load(w_ptr + rows[:, None] * stride_w + k[None, :], (rows[:, None] >= 0) & (k[None, :] < LOWRANK), 0.0)
        acc += w.to(tl.float32) * x.to(tl.float32)[None, :]
        gate = tl.sum(acc, 1).to(tl.bfloat16).to(tl.float32)
        rn = tl.load(rn_ptr + rows).to(tl.float32)
        total = tl.zeros((), tl.float32)
        for stream in tl.static_range(HC):
            g = tl.sum(tl.where(s == stream, gate, 0.0))
            r = tl.sum(tl.where(s == stream, rn, 0.0))
            total += tl.sigmoid(g) * r
        total /= HC
        tl.store(out_ptr + i, total.to(out_ptr.dtype.element_ty))


def hc_up_gate_mix(lora: torch.Tensor, rn: torch.Tensor, weight: torch.Tensor, hc_count: int,
                   block_i: int = 1) -> torch.Tensor:
    """Decode ``hc_gate_mix(rn, decode_gemv(hc_silu(lora)), hc)`` in one launch, bit-identical to that chain."""
    lowrank, width = lora.shape[1], rn.shape[1]
    assert lora.shape[0] == rn.shape[0] == 1 and lora.stride(1) == 1 and rn.is_contiguous()
    assert weight.shape == (width, lowrank) and weight.stride(1) == 1 and lowrank < 8192
    hc_dim = width // hc_count
    out = rn.new_empty((1, hc_dim))
    # BLOCK_K matches decode_gemv's tile for this K, so each row sums in the same order.
    assert hc_dim % block_i == 0
    _hc_up_gate_mix_kernel[(hc_dim // block_i,)](lora, rn, weight, out, weight.stride(0), LOWRANK=lowrank,
                                                 HC_DIM=hc_dim, HC=hc_count, BLOCK_K=512, BLOCK_I=block_i, num_warps=2)
    return out


# ----- several rows (MTP verify) -------------------------------------------------------------------------------------
# Each row keeps its own [BLOCK_N, BLOCK_K] accumulator built by the same ops as the one-row kernels above, so row r of a
# multi-row call is bit-identical to a one-row call on row r while every weight tile is read once for all rows.
_MAX_ROWS = 4
_ROWS_MODE = False


@contextmanager
def gemv_rows_mode():
    """Within this block the decode-GEMV call sites take up to four rows (one MTP verify step) through the multi-row
    kernels; outside it a multi-row call keeps its original path."""
    global _ROWS_MODE
    previous, _ROWS_MODE = _ROWS_MODE, True
    try:
        yield
    finally:
        _ROWS_MODE = previous


def rows_mode(rows: int) -> bool:
    return _ROWS_MODE and 1 < rows <= _MAX_ROWS


@triton.jit
def _gemv_row_input(x_ptr, gate_ptr, k, K: tl.constexpr, SILU_INPUT: tl.constexpr, GATE_HEAD_DIM: tl.constexpr):
    if SILU_INPUT:
        gate = tl.load(x_ptr + k, k < K, 0.0).to(tl.float32)
        up = tl.load(x_ptr + K + k, k < K, 0.0).to(tl.float32)
        x = (gate / (1.0 + _fast_ex2(-gate * _LOG2E)) * up).to(tl.bfloat16)
    elif GATE_HEAD_DIM > 0:
        o = tl.load(x_ptr + k, k < K, 0.0).to(tl.float32)
        g = tl.load(gate_ptr + (k // GATE_HEAD_DIM) * (2 * GATE_HEAD_DIM) + k % GATE_HEAD_DIM, k < K, 0.0)
        x = (o * tl.sigmoid(g.to(tl.float32)).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    else:
        x = tl.load(x_ptr + k, k < K, 0.0)
    return x


@triton.jit
def _decode_gemv_rows_kernel(x_ptr, w_ptr, out_ptr, gate_ptr, N, stride_w, stride_x, stride_out, stride_gate,
                             K: tl.constexpr, ROWS: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                             SILU_INPUT: tl.constexpr = False, GATE_HEAD_DIM: tl.constexpr = 0):
    pid = tl.program_id(0)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    acc0 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    acc2 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    acc3 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + n[:, None] * stride_w + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0.0)
        x = _gemv_row_input(x_ptr, gate_ptr, k, K, SILU_INPUT, GATE_HEAD_DIM)
        acc0 += w.to(tl.float32) * x.to(tl.float32)[None, :]
        if ROWS > 1:
            x = _gemv_row_input(x_ptr + stride_x, gate_ptr + stride_gate, k, K, SILU_INPUT, GATE_HEAD_DIM)
            acc1 += w.to(tl.float32) * x.to(tl.float32)[None, :]
        if ROWS > 2:
            x = _gemv_row_input(x_ptr + 2 * stride_x, gate_ptr + 2 * stride_gate, k, K, SILU_INPUT, GATE_HEAD_DIM)
            acc2 += w.to(tl.float32) * x.to(tl.float32)[None, :]
        if ROWS > 3:
            x = _gemv_row_input(x_ptr + 3 * stride_x, gate_ptr + 3 * stride_gate, k, K, SILU_INPUT, GATE_HEAD_DIM)
            acc3 += w.to(tl.float32) * x.to(tl.float32)[None, :]
    tl.store(out_ptr + n, tl.sum(acc0, 1).to(out_ptr.dtype.element_ty), n < N)
    if ROWS > 1:
        tl.store(out_ptr + stride_out + n, tl.sum(acc1, 1).to(out_ptr.dtype.element_ty), n < N)
    if ROWS > 2:
        tl.store(out_ptr + 2 * stride_out + n, tl.sum(acc2, 1).to(out_ptr.dtype.element_ty), n < N)
    if ROWS > 3:
        tl.store(out_ptr + 3 * stride_out + n, tl.sum(acc3, 1).to(out_ptr.dtype.element_ty), n < N)


def decode_gemv_rows(x: torch.Tensor, weight: torch.Tensor, n: int | None = None, *, silu_input: bool = False,
                     gate: torch.Tensor | None = None) -> torch.Tensor:
    """:func:`decode_gemv` for ``x [rows <= 4, K]``: each output row equals a one-row call on that row, bit for bit."""
    rows, K = x.shape
    K = K // 2 if silu_input else K
    assert 1 <= rows <= _MAX_ROWS and x.stride(1) == 1 and weight.stride(1) == 1 and weight.shape[1] == K
    assert not silu_input or x.dtype == torch.bfloat16
    gate_head_dim, stride_gate = 0, 0
    if gate is not None:
        gate_head_dim = gate.shape[-1]
        assert not silu_input and x.dtype == gate.dtype == torch.bfloat16 and gate.shape[0] == rows
        assert gate[0].numel() == K and gate.stride(-1) == 1 and gate.stride(-2) == 2 * gate_head_dim
        stride_gate = gate.stride(0)
    n = weight.shape[0] if n is None else n
    out = x.new_empty((rows, n))
    block_n, block_k = (1, 1024) if K >= 8192 else (4, 512)
    _decode_gemv_rows_kernel[(triton.cdiv(n, block_n),)](
        x, weight, out, x if gate is None else gate, n, weight.stride(0), x.stride(0), out.stride(0), stride_gate,
        K=K, ROWS=rows, BLOCK_N=block_n, BLOCK_K=block_k, SILU_INPUT=silu_input, GATE_HEAD_DIM=gate_head_dim,
        num_warps=4)
    return out


@triton.jit
def _decode_gemv_pair_rows_kernel(x_ptr, first_ptr, second_ptr, out_ptr, N, stride_first, stride_second, stride_x,
                                  stride_out, FIRST_N: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr,
                                  BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid = tl.program_id(0)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    if pid * BLOCK_N < FIRST_N:
        w_ptr, rows, stride_w = first_ptr, n, stride_first
    else:
        w_ptr, rows, stride_w = second_ptr, n - FIRST_N, stride_second
    acc0 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    acc1 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    acc2 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    acc3 = tl.zeros((BLOCK_N, BLOCK_K), tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + rows[:, None] * stride_w + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0.0)
        x = tl.load(x_ptr + k, k < K, 0.0)
        acc0 += w.to(tl.float32) * x.to(tl.float32)[None, :]
        if ROWS > 1:
            x = tl.load(x_ptr + stride_x + k, k < K, 0.0)
            acc1 += w.to(tl.float32) * x.to(tl.float32)[None, :]
        if ROWS > 2:
            x = tl.load(x_ptr + 2 * stride_x + k, k < K, 0.0)
            acc2 += w.to(tl.float32) * x.to(tl.float32)[None, :]
        if ROWS > 3:
            x = tl.load(x_ptr + 3 * stride_x + k, k < K, 0.0)
            acc3 += w.to(tl.float32) * x.to(tl.float32)[None, :]
    tl.store(out_ptr + n, tl.sum(acc0, 1).to(out_ptr.dtype.element_ty), n < N)
    if ROWS > 1:
        tl.store(out_ptr + stride_out + n, tl.sum(acc1, 1).to(out_ptr.dtype.element_ty), n < N)
    if ROWS > 2:
        tl.store(out_ptr + 2 * stride_out + n, tl.sum(acc2, 1).to(out_ptr.dtype.element_ty), n < N)
    if ROWS > 3:
        tl.store(out_ptr + 3 * stride_out + n, tl.sum(acc3, 1).to(out_ptr.dtype.element_ty), n < N)


def decode_gemv_pair_rows(x: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """:func:`decode_gemv_pair` for ``x [rows <= 4, K]``, bit-identical per row."""
    rows, K = x.shape
    block_n, block_k = (1, 1024) if K >= 8192 else (4, 512)
    assert 1 <= rows <= _MAX_ROWS and x.stride(1) == 1
    assert first.shape[1] == second.shape[1] == K and first.stride(1) == second.stride(1) == 1
    assert x.dtype == first.dtype == second.dtype == torch.bfloat16 and first.shape[0] % block_n == 0
    n = first.shape[0] + second.shape[0]
    out = x.new_empty((rows, n))
    _decode_gemv_pair_rows_kernel[(triton.cdiv(n, block_n),)](
        x, first, second, out, n, first.stride(0), second.stride(0), x.stride(0), out.stride(0),
        FIRST_N=first.shape[0], K=K, ROWS=rows, BLOCK_N=block_n, BLOCK_K=block_k, num_warps=4)
    return out


@triton.jit
def _hc_up_gate_mix_rows_kernel(lora_ptr, rn_ptr, w_ptr, out_ptr, stride_w, stride_lora, stride_rn, stride_out,
                                LOWRANK: tl.constexpr, HC_DIM: tl.constexpr, HC: tl.constexpr, ROWS: tl.constexpr,
                                BLOCK_K: tl.constexpr, BLOCK_I: tl.constexpr = 1, MAX_ROWS: tl.constexpr = 4):
    s = tl.arange(0, HC)
    k = tl.arange(0, BLOCK_K)
    r_idx = tl.arange(0, MAX_ROWS)
    # each row's silu input once per program, not once per index: the kernel is latency-bound, not weight-bound
    xs = tl.zeros((MAX_ROWS, BLOCK_K), tl.bfloat16)
    for r in tl.static_range(ROWS):
        x = tl.load(lora_ptr + r * stride_lora + k, k < LOWRANK, 0.0).to(tl.float32) / HC
        x = (x * tl.sigmoid(x)).to(tl.bfloat16)
        xs = tl.where(r_idx[:, None] == r, x[None, :], xs)
    for j in tl.static_range(BLOCK_I):
        i = tl.program_id(0) * BLOCK_I + j
        rows = s * HC_DIM + i
        w = tl.load(w_ptr + rows[:, None] * stride_w + k[None, :], (rows[:, None] >= 0) & (k[None, :] < LOWRANK), 0.0)
        for r in tl.static_range(ROWS):
            x = tl.sum(tl.where(r_idx[:, None] == r, xs, 0.0).to(tl.float32), 0)
            acc = tl.zeros((HC, BLOCK_K), tl.float32)
            acc += w.to(tl.float32) * x[None, :]
            gate = tl.sum(acc, 1).to(tl.bfloat16).to(tl.float32)
            rn = tl.load(rn_ptr + r * stride_rn + rows).to(tl.float32)
            total = tl.zeros((), tl.float32)
            for stream in tl.static_range(HC):
                g = tl.sum(tl.where(s == stream, gate, 0.0))
                v = tl.sum(tl.where(s == stream, rn, 0.0))
                total += tl.sigmoid(g) * v
            total /= HC
            tl.store(out_ptr + r * stride_out + i, total.to(out_ptr.dtype.element_ty))


def hc_up_gate_mix_rows(lora: torch.Tensor, rn: torch.Tensor, weight: torch.Tensor, hc_count: int,
                        block_i: int = 1) -> torch.Tensor:
    """:func:`hc_up_gate_mix` for ``rows <= 4``, bit-identical per row; each up tile is read once for all rows."""
    rows, lowrank = lora.shape
    width = rn.shape[1]
    assert rn.shape[0] == rows and 1 <= rows <= _MAX_ROWS and lora.stride(1) == 1 and rn.stride(1) == 1
    assert weight.shape == (width, lowrank) and weight.stride(1) == 1 and lowrank < 8192
    hc_dim = width // hc_count
    out = rn.new_empty((rows, hc_dim))
    assert hc_dim % block_i == 0
    _hc_up_gate_mix_rows_kernel[(hc_dim // block_i,)](
        lora, rn, weight, out, weight.stride(0), lora.stride(0), rn.stride(0), out.stride(0), LOWRANK=lowrank,
        HC_DIM=hc_dim, HC=hc_count, ROWS=rows, BLOCK_K=512, BLOCK_I=block_i, MAX_ROWS=_MAX_ROWS, num_warps=2)
    return out


__all__ = ["decode_gemv", "decode_gemv_pair", "decode_gemv_pair_rows", "decode_gemv_rows", "gemv_rows_mode",
           "hc_up_gate_mix", "hc_up_gate_mix_rows", "rows_mode"]
