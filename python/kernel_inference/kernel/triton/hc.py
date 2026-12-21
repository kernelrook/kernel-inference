# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from vLLM (vllm/models/qwen4_exp/nvidia/ops/hc.py)
"""NVIDIA HyperConnection kernels for Qwen4Exp."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from kernel_inference.utils.arch import is_sm90_supported


@functools.cache
def _pdl_supported() -> bool:
    return is_sm90_supported()


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)

    pid = tl.program_id(0)
    group_id = pid % NUM_GROUPS
    # row * stride can overflow int32 for large token counts.
    row = (pid // NUM_GROUPS).to(tl.int64)

    offs_g = tl.arange(0, BLOCK_SIZE)
    offsets = group_id * GROUP_DIM + offs_g
    mask = offs_g < GROUP_DIM
    # A [GROUP_DIM] affine is shared; a [DIM] affine follows the grouped
    # checkpoint layout.
    w_offs = offs_g if W_SHARED else offsets

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_offs, mask, other=0.0)

    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    # Gemma's (1 + w) affine is written this way to lower to an FMA.
    y = x * rrms
    y += y * w.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offsets, y, mask)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    N, DIM = x.shape
    assert x.stride(1) == 1, "grouped Gemma RMSNorm requires unit inner stride"
    assert weight.is_contiguous(), "grouped Gemma RMSNorm weight must be contiguous"
    assert DIM % num_groups == 0
    group_dim = DIM // num_groups
    assert weight.numel() in (group_dim, DIM)

    y = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_kernel[(N * num_groups,)](
        x,
        weight,
        y,
        x.stride(0),
        y.stride(0),
        DIM,
        num_groups,
        W_SHARED=weight.numel() == group_dim,
        EPS=eps,
        launch_pdl=_pdl_supported(),
    )
    return y


@triton.jit
def _hc_silu_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)

    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    num_tokens, DIM = x.shape
    assert x.stride(1) == 1

    output = x.new_empty(x.shape)
    _hc_silu_kernel[(num_tokens,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        DIM=DIM,
        HC=hc_count,
        launch_pdl=_pdl_supported(),
    )
    return output


@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_DIM: tl.constexpr = DIM // HC

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # The constexpr loop is unrolled and keeps one stream live at a time.
    # Materializing [HC, BLOCK_SIZE] more than doubles latency at large M.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    N, DIM = gate.shape
    assert x.shape == gate.shape
    assert DIM % hc_count == 0
    assert x.stride(1) == 1
    assert gate.stride(1) == 1

    HC_DIM = DIM // hc_count
    out = x.new_empty(N, HC_DIM)
    BLOCK_SIZE = 512
    _hc_gate_mix_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gate,
        out,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        DIM,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=_pdl_supported(),
    )
    return out


@triton.jit
def _hc_combine_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    out_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)

    # Keeping HC as a broadcast dimension is faster here than four separate
    # residual load/store sequences.
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    out = res.to(tl.float32) + block.to(tl.float32)[None, :] * inj[:, None]

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        block_output,
        residual,
        injection_logits,
        out,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
        out.stride(0),
        hc_dim,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=_pdl_supported(),
    )
    return out


@triton.jit
def _hc_combine_norm_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)
    NUM_TILES: tl.constexpr = triton.cdiv(HC_DIM, BLOCK_SIZE)
    NUM_TILES_PAD: tl.constexpr = triton.next_power_of_2(NUM_TILES)

    row = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    tile_ids = tl.arange(0, NUM_TILES_PAD)
    offs_inner = tile_ids[:, None] * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)[None, :]
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    # Shared norm weights repeat across streams; per-branch weights use the
    # same flattened HC layout as the residual.
    w_offs = offs_inner if W_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    inj = tl.sum(tl.where(offs_hc == stream, inj, 0.0))
    # Round the materialized combine result before normalization. This matches
    # the unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    # Keep the two-axis reduction: flattening the padded tile is ~40% slower
    # at decode sizes.
    sum_sq = tl.sum(tl.sum(out * out, axis=1), axis=0)
    rrms = tl.rsqrt(sum_sq / HC_DIM + EPS)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    # Loading the weight earlier helps decode but keeps the tile live across
    # the reduction and regresses larger batches, so defer it to the norm.
    w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert injection_logits.shape == (N, hc_count)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_norm_kernel[(N, hc_count)](
        block_output,
        residual,
        injection_logits,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        injection_logits.stride(0),
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=_pdl_supported(),
    )
    return out, y


@triton.jit
def _hc_combine_then_rmsnorm_kernel(res_ptr, blk_ptr, inj_ptr, w_ptr, out_ptr, y_ptr, GROUP_DIM: tl.constexpr,
                                    HC: tl.constexpr, W_SHARED: tl.constexpr, EPS: tl.constexpr):
    # One program per stream of a single row: _hc_combine_kernel's arithmetic and bf16 store, then
    # _grouped_gemma_rmsnorm_kernel's reduction over the stored values, so both outputs are bit-identical.
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)
    stream = tl.program_id(0)
    offs_g = tl.arange(0, BLOCK_SIZE)
    mask = offs_g < GROUP_DIM
    offsets = stream * GROUP_DIM + offs_g
    inj = 2.0 * tl.sigmoid(tl.load(inj_ptr + stream).to(tl.float32) / HC)
    block = tl.load(blk_ptr + offs_g, mask, other=0.0)
    res = tl.load(res_ptr + offsets, mask, other=0.0)
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, out, mask)
    x = out.to(tl.float32)
    w = tl.load(w_ptr + (offs_g if W_SHARED else offsets), mask, other=0.0)
    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    y = x * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + offsets, y, mask)


def hc_combine_then_rmsnorm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-row ``hc_combine`` followed by ``grouped_gemma_rmsnorm`` in one launch, bit-identical to the pair.

    Unlike :func:`hc_combine_norm` (vLLM's tiled reduction), the norm reduces exactly as the standalone
    kernel does. Returns ``(combined, normed)``.
    """
    N, DIM = residual.shape
    hc_dim = DIM // hc_count
    assert N == 1 and residual.is_contiguous() and block_output.is_contiguous() and norm_weight.is_contiguous()
    assert block_output.shape == (1, hc_dim) and injection_logits.shape == (1, hc_count)
    assert injection_logits.stride(1) == 1 and norm_weight.numel() in (hc_dim, DIM)
    out, y = residual.new_empty(residual.shape), residual.new_empty(residual.shape)
    _hc_combine_then_rmsnorm_kernel[(hc_count,)](
        residual, block_output, injection_logits, norm_weight, out, y,
        GROUP_DIM=hc_dim, HC=hc_count, W_SHARED=norm_weight.numel() == hc_dim, EPS=eps,
    )
    return out, y


@triton.jit
def _hc_route_combine_then_rmsnorm_kernel(res_ptr, routes_ptr, shared_ptr, gate_ptr, inj_ptr, w_ptr, out_ptr, y_ptr,
                                          stride_route, TOPK: tl.constexpr, GROUP_DIM: tl.constexpr, HC: tl.constexpr,
                                          W_SHARED: tl.constexpr, EPS: tl.constexpr):
    # _sum_gate_mul_add_kernel's per-element route sum and epilogue (rounded where it stores), then
    # _hc_combine_then_rmsnorm_kernel unchanged, so every output is bit-identical to the two launches.
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)
    stream = tl.program_id(0)
    offs_g = tl.arange(0, BLOCK_SIZE)
    mask = offs_g < GROUP_DIM
    offsets = stream * GROUP_DIM + offs_g
    inj = 2.0 * tl.sigmoid(tl.load(inj_ptr + stream).to(tl.float32) / HC)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(TOPK):
        acc += tl.load(routes_ptr + i * stride_route + offs_g, mask=mask, other=0.0)
    routed = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
    shared = tl.load(shared_ptr + offs_g, mask=mask, other=0.0).to(tl.float32)
    block = (routed + tl.load(gate_ptr) * shared).to(out_ptr.dtype.element_ty)
    res = tl.load(res_ptr + offsets, mask, other=0.0)
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, out, mask)
    x = out.to(tl.float32)
    w = tl.load(w_ptr + (offs_g if W_SHARED else offsets), mask, other=0.0)
    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    y = x * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + offsets, y, mask)


def hc_route_combine_then_rmsnorm(
    residual: torch.Tensor,
    routes: torch.Tensor,
    shared: torch.Tensor,
    gate: torch.Tensor,
    injection_logits: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``hc_combine_then_rmsnorm(residual, sum_gate_mul_add(routes, shared, gate), ...)`` in one launch, bit-identical."""
    N, DIM = residual.shape
    hc_dim = DIM // hc_count
    assert N == 1 and residual.is_contiguous() and routes.is_contiguous() and shared.is_contiguous()
    assert routes.shape[0] == 1 and routes.shape[2] == hc_dim and shared.shape == (1, hc_dim) and gate.shape == (1,)
    assert injection_logits.shape == (1, hc_count) and injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous() and norm_weight.numel() in (hc_dim, DIM) and shared.dtype == residual.dtype
    out, y = residual.new_empty(residual.shape), residual.new_empty(residual.shape)
    _hc_route_combine_then_rmsnorm_kernel[(hc_count,)](
        residual, routes, shared, gate, injection_logits, norm_weight, out, y, routes.stride(1),
        TOPK=routes.shape[1], GROUP_DIM=hc_dim, HC=hc_count, W_SHARED=norm_weight.numel() == hc_dim, EPS=eps,
    )
    return out, y


# ----- several rows (MTP verify) -------------------------------------------------------------------------------------
# Program (row, stream) runs the one-row kernel's program ``stream`` on row ``row``: same code, same launch shape,
# so each row is bit-identical to a one-row call.


@triton.jit
def _hc_combine_then_rmsnorm_rows_kernel(res_ptr, blk_ptr, inj_ptr, w_ptr, out_ptr, y_ptr, stride_res, stride_blk,
                                         stride_inj, GROUP_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr,
                                         EPS: tl.constexpr):
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)
    row = tl.program_id(0)
    stream = tl.program_id(1)
    res_ptr += row * stride_res
    out_ptr += row * stride_res
    y_ptr += row * stride_res
    blk_ptr += row * stride_blk
    inj_ptr += row * stride_inj
    offs_g = tl.arange(0, BLOCK_SIZE)
    mask = offs_g < GROUP_DIM
    offsets = stream * GROUP_DIM + offs_g
    inj = 2.0 * tl.sigmoid(tl.load(inj_ptr + stream).to(tl.float32) / HC)
    block = tl.load(blk_ptr + offs_g, mask, other=0.0)
    res = tl.load(res_ptr + offsets, mask, other=0.0)
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, out, mask)
    x = out.to(tl.float32)
    w = tl.load(w_ptr + (offs_g if W_SHARED else offsets), mask, other=0.0)
    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    y = x * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + offsets, y, mask)


def hc_combine_then_rmsnorm_rows(residual, block_output, injection_logits, norm_weight, eps: float, hc_count: int):
    """:func:`hc_combine_then_rmsnorm` for several rows, bit-identical per row."""
    N, DIM = residual.shape
    hc_dim = DIM // hc_count
    assert residual.is_contiguous() and block_output.stride(1) == 1 and norm_weight.is_contiguous()
    assert block_output.shape == (N, hc_dim) and injection_logits.shape == (N, hc_count)
    assert injection_logits.stride(1) == 1 and norm_weight.numel() in (hc_dim, DIM)
    out, y = residual.new_empty(residual.shape), residual.new_empty(residual.shape)
    _hc_combine_then_rmsnorm_rows_kernel[(N, hc_count)](
        residual, block_output, injection_logits, norm_weight, out, y, residual.stride(0), block_output.stride(0),
        injection_logits.stride(0), GROUP_DIM=hc_dim, HC=hc_count, W_SHARED=norm_weight.numel() == hc_dim, EPS=eps,
    )
    return out, y


@triton.jit
def _hc_route_combine_then_rmsnorm_rows_kernel(res_ptr, routes_ptr, shared_ptr, gate_ptr, inj_ptr, w_ptr, out_ptr,
                                               y_ptr, stride_route, stride_res, stride_routes_row, stride_shared,
                                               stride_inj, TOPK: tl.constexpr, GROUP_DIM: tl.constexpr,
                                               HC: tl.constexpr, W_SHARED: tl.constexpr, EPS: tl.constexpr):
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)
    row = tl.program_id(0)
    stream = tl.program_id(1)
    res_ptr += row * stride_res
    out_ptr += row * stride_res
    y_ptr += row * stride_res
    routes_ptr += row * stride_routes_row
    shared_ptr += row * stride_shared
    gate_ptr += row
    inj_ptr += row * stride_inj
    offs_g = tl.arange(0, BLOCK_SIZE)
    mask = offs_g < GROUP_DIM
    offsets = stream * GROUP_DIM + offs_g
    inj = 2.0 * tl.sigmoid(tl.load(inj_ptr + stream).to(tl.float32) / HC)
    acc = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
    for i in range(TOPK):
        acc += tl.load(routes_ptr + i * stride_route + offs_g, mask=mask, other=0.0)
    routed = acc.to(out_ptr.dtype.element_ty).to(tl.float32)
    shared = tl.load(shared_ptr + offs_g, mask=mask, other=0.0).to(tl.float32)
    block = (routed + tl.load(gate_ptr) * shared).to(out_ptr.dtype.element_ty)
    res = tl.load(res_ptr + offsets, mask, other=0.0)
    out = (res.to(tl.float32) + block.to(tl.float32) * inj).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + offsets, out, mask)
    x = out.to(tl.float32)
    w = tl.load(w_ptr + (offs_g if W_SHARED else offsets), mask, other=0.0)
    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    y = x * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + offsets, y, mask)


def hc_route_combine_then_rmsnorm_rows(residual, routes, shared, gate, injection_logits, norm_weight, eps: float,
                                       hc_count: int):
    """:func:`hc_route_combine_then_rmsnorm` for several rows, bit-identical per row."""
    N, DIM = residual.shape
    hc_dim = DIM // hc_count
    assert residual.is_contiguous() and routes.stride(2) == 1 and shared.stride(1) == 1 and gate.is_contiguous()
    assert routes.shape[0] == N and routes.shape[2] == hc_dim and shared.shape == (N, hc_dim) and gate.shape == (N,)
    assert injection_logits.shape == (N, hc_count) and injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous() and norm_weight.numel() in (hc_dim, DIM) and shared.dtype == residual.dtype
    out, y = residual.new_empty(residual.shape), residual.new_empty(residual.shape)
    _hc_route_combine_then_rmsnorm_rows_kernel[(N, hc_count)](
        residual, routes, shared, gate, injection_logits, norm_weight, out, y, routes.stride(1), residual.stride(0),
        routes.stride(0), shared.stride(0), injection_logits.stride(0),
        TOPK=routes.shape[1], GROUP_DIM=hc_dim, HC=hc_count, W_SHARED=norm_weight.numel() == hc_dim, EPS=eps,
    )
    return out, y


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine_then_rmsnorm",
    "hc_combine_then_rmsnorm_rows",
    "hc_route_combine_then_rmsnorm",
    "hc_route_combine_then_rmsnorm_rows",
    "hc_combine",
    "hc_combine_norm",
    "hc_gate_mix",
    "hc_silu",
]
