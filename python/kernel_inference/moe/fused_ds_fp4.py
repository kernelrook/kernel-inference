"""Routed FP4 expert compute on the offload-cache banks (DeepSeek-V4).

Composes the DeepSeek-FP4 fused-MoE kernels (``dsv4_fused_moe``) into the full
routed-expert path: ``gate_up -> swiglu(limit) -> down``, reading expert weights
directly from the resident banks (no bf16 materialization). ``slots`` maps each
(token, route) to a bank row: a cache slot for the decode GEMV path, a
streamed full-layer position (== expert id) for the grouped prefill path.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
import triton

from kernel_inference.kernel.triton.dsv4.fp8_linear import act_quant_fp8_roundtrip
from kernel_inference.kernel.triton.dsv4.fused_moe import (
    _decode_dsfp4_moe_kernel,
    _e2m1_lut,
    _prefill_dsfp4_moe_kernel,
    fused_swiglu,
)
from kernel_inference.moe.fused import moe_align_block_size

_TL_DTYPE = None


def _compute_type(dtype: torch.dtype):
    import triton.language as tl

    return {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }[dtype]


# Two pipeline stages overlap the next K tile's fp4 loads with this tile's dequant and dot on ROCm (gfx1201: 2048
# rows 63 -> 34 ms per layer). The stage count changes the schedule, not each element's K order: bits are unchanged.
_PREFILL_STAGES = 2 if torch.version.hip else 1
# research: FREETOKEN_DSFP4_PREFILL_TILE=M,N,warps for the grouped prefill GEMM (bitwise the same at any M / N;
# 128,128,16 is 8-22% faster on gfx1201 at 4096-16384 rows)
_PREFILL_TILE = (tuple(int(v) for v in os.environ["FREETOKEN_DSFP4_PREFILL_TILE"].split(","))
                 if os.environ.get("FREETOKEN_DSFP4_PREFILL_TILE") else None)

# research: rows sharing a slot dequantize its tiles once (fused_moe_dedup)
_DEDUP = os.environ.get("FREETOKEN_DSFP4_DEDUP") == "1"


def _grouped_decode(
    a: torch.Tensor,            # [A_rows, K] compute dtype
    packed_cache: torch.Tensor,  # [S, N, K//2] uint8
    scale_cache: torch.Tensor,   # [S, N, K//32] e8m0
    slots: torch.Tensor,         # [T, top_k] int32 -> cache slot
    topk_weights: torch.Tensor | None,
    *,
    a_row_is_route: bool,
    mul_routed_weight: bool,
) -> torch.Tensor:
    """Grouped per-route GEMM ``c[t,r,:] = a[row] @ dequant(W[slot])^T``.

    Returns ``[T, top_k, N]``. Used for both gate_up (a_row=token) and down
    (a_row=route). FP4 weights are dequantized inline from the slot cache. A slot
    of ``-1`` is an inactive route: its output is zero and its storage is never read.
    """
    T, top_k = slots.shape
    if _DEDUP and 1 < T <= 8:
        from kernel_inference.kernel.triton.dsv4.fused_moe_dedup import dedup_decode

        return dedup_decode(a, packed_cache, scale_cache, slots, topk_weights, a_row_is_route=a_row_is_route,
                            mul=mul_routed_weight, lut=_e2m1_lut(a.device.index))
    N = packed_cache.shape[1]
    K = packed_cache.shape[2] * 2
    total_routes = T * top_k
    dtype = a.dtype
    out = torch.empty((T, top_k, N), dtype=dtype, device=a.device)
    if topk_weights is None:
        topk_weights = out.new_empty((1, 1), dtype=torch.float32)
    scale_u8 = scale_cache.view(torch.uint8)

    # One fixed launch geometry, never tuned per machine: the row / warp split changes the per-row
    # K reduction layout (and so the output bits) on some Triton versions. 16 rows on 2 warps is at
    # or near the fastest split for the V4 and V4.1 decode shapes. Each K tile contains whole
    # packed FP4 scale groups.
    BLOCK_SIZE_N = 16
    BLOCK_SIZE_KB = 128
    _NW = 2
    assert (K // 2) % BLOCK_SIZE_KB == 0, (K, BLOCK_SIZE_KB)
    grid = (total_routes, triton.cdiv(N, BLOCK_SIZE_N))
    _decode_dsfp4_moe_kernel[grid](
        a, packed_cache, scale_u8, out, topk_weights, slots,
        _e2m1_lut(a.device.index),
        total_routes, N, K,
        a.stride(0), a.stride(1),
        packed_cache.stride(0), packed_cache.stride(1), packed_cache.stride(2),
        scale_u8.stride(0), scale_u8.stride(1), scale_u8.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        topk_weights.stride(0) if topk_weights.ndim == 2 else 0,
        topk_weights.stride(1) if topk_weights.ndim == 2 else 0,
        slots.stride(0), slots.stride(1),
        BLOCK_SIZE_N=BLOCK_SIZE_N,
        BLOCK_SIZE_KB=BLOCK_SIZE_KB,
        TOP_K=top_k,
        A_ROW_IS_ROUTE=a_row_is_route,
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        compute_type=_compute_type(dtype),
        num_warps=_NW,
    )
    return out


def routed_experts_fp4(
    x: torch.Tensor,             # [T, H] compute dtype
    slots: torch.Tensor,         # [T, top_k] int32 -> cache slot
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale + renorm)
    gate_up_packed: torch.Tensor,  # [S, 2I, H//2] uint8
    gate_up_scale: torch.Tensor,   # [S, 2I, H//32] e8m0
    down_packed: torch.Tensor,     # [S, H, I//2] uint8
    down_scale: torch.Tensor,      # [S, H, I//32] e8m0
    swiglu_limit: float,
    act_block: int = 128,
    *,
    wait_bank: Callable[[int], None] | None = None,
) -> torch.Tensor:
    """Full routed-expert output (summed over the top-k routes), excludes shared expert.

    Precision matches the reference ``fp4_gemm(act_quant(x, act_block), W_fp4)``: the gate_up
    and down activations are FP8-round-tripped (block ``act_block`` -- the checkpoint's fp8 block,
    128 on V4 and 32 on V4.1 -- ue8m0) before each GEMM. Since an fp8 value x pow2 scale is exact
    in bf16, the round-tripped activation entering the bf16 decode kernel is bit-identical to the
    reference's dequantized FP8 activation (validated max diff = 0 vs the tilelang ``fp4_gemm``
    reference). The routing weight scales each route's down output in the GEMM epilogue."""
    x = act_quant_fp8_roundtrip(x, act_block)  # gate_up activation -> FP8 round-trip (no clone)
    return _route_outputs(x, slots, topk_weights, gate_up_packed, gate_up_scale, down_packed, down_scale,
                          swiglu_limit, act_block, wait_bank=wait_bank).sum(dim=1)  # [T, H]


def routed_experts_fp4_split(x, slots, topk_weights, gate_up_packed, gate_up_scale, down_packed, down_scale,
                             swiglu_limit: float, deferred: torch.Tensor, between, act_block: int = 128) -> torch.Tensor:
    """``routed_experts_fp4`` in two passes: the routes not ``deferred`` first, then ``between()`` (which fills
    the deferred routes' slots), then the deferred ones. Every route is computed alone (an inactive -1 slot is
    zero), so the result has the one-pass bits."""
    x = act_quant_fp8_roundtrip(x, act_block)
    off = torch.full_like(slots, -1)
    w = (gate_up_packed, gate_up_scale, down_packed, down_scale, swiglu_limit, act_block)
    first = _route_outputs(x, torch.where(deferred, off, slots), topk_weights, *w)
    between()
    second = _route_outputs(x, torch.where(deferred, slots, off), topk_weights, *w)
    return torch.where(deferred.unsqueeze(-1), second, first).sum(dim=1)


def _route_outputs(x, slots, topk_weights, gate_up_packed, gate_up_scale, down_packed, down_scale,
                   swiglu_limit: float, act_block: int, *, wait_bank: Callable[[int], None] | None = None) -> torch.Tensor:
    """[T, top_k, H]: each route's weighted down output, from the FP8-round-tripped ``x``."""
    T, top_k = slots.shape
    two_I = gate_up_packed.shape[1]
    I = two_I // 2
    if wait_bank is not None:
        wait_bank(0)
    gate_up = _grouped_decode(
        x, gate_up_packed, gate_up_scale, slots, None,
        a_row_is_route=False, mul_routed_weight=False,
    )  # [T, top_k, 2I]
    # [T, top_k, I] with the down activation's FP8 round-trip in the same pass
    act = fused_swiglu(gate_up, swiglu_limit, act_block=act_block).reshape(T * top_k, I)
    if wait_bank is not None:
        wait_bank(1)
    down = _grouped_decode(
        act, down_packed, down_scale, slots, topk_weights,
        a_row_is_route=True, mul_routed_weight=True,
    )  # [T, top_k, H]
    return down


# Above this the grouped GEMM beats the per-route GEMV despite its padding;
# below, the GEMV's exact routes*N work wins (short streaming chunks). The
# grouped kernel sits on its dequant floor (~6.4-6.9ms/GEMM-pair at DSV4
# geometry) for any chunk size, so the crossover is where the GEMV's
# routes-proportional cost reaches that floor (H100 sweep).
_GROUPED_MIN_ROUTES = 768


def _grouped_prefill(
    a: torch.Tensor,             # [A_rows, K] compute dtype (FP8 round-tripped)
    packed_cache: torch.Tensor,  # [S, N, K//2] uint8
    scale_cache: torch.Tensor,   # [S, N, K//32] e8m0
    c: torch.Tensor,             # [T, top_k, N] output, flat-indexed over routes
    tw_flat: torch.Tensor,       # [T*top_k] fp32
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    num_valid: int,
    kernel_top_k: int,
    mul_routed_weight: bool,
    cfg: dict,
) -> None:
    N = packed_cache.shape[1]
    K = packed_cache.shape[2] * 2
    EM = sorted_ids.shape[0]
    scale_u8 = scale_cache.view(torch.uint8)
    grid = lambda META: (  # noqa: E731
        triton.cdiv(EM, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),
    )
    _prefill_dsfp4_moe_kernel[grid](
        a, packed_cache, scale_u8, c, tw_flat,
        sorted_ids, expert_ids, num_tokens_post_padded,
        N, K, EM, num_valid,
        a.stride(0), a.stride(1),
        packed_cache.stride(0), packed_cache.stride(1), packed_cache.stride(2),
        scale_u8.stride(0), scale_u8.stride(1), scale_u8.stride(2),
        c.stride(-2), c.stride(-1),
        BLOCK_SIZE_M=cfg["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=cfg["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=cfg["BLOCK_SIZE_K"],
        GROUP_SIZE_M=cfg["GROUP_SIZE_M"],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=kernel_top_k,
        compute_type=_compute_type(a.dtype),
        num_warps=cfg.get("num_warps", 4),
        num_stages=cfg.get("num_stages", 3),
    )


def routed_experts_fp4_prefill(
    x: torch.Tensor,             # [T, H] compute dtype
    slots: torch.Tensor,         # [T, top_k] int32 -> bank row in [0, num_rows)
    topk_weights: torch.Tensor,  # [T, top_k] fp32 (incl. route_scale + renorm)
    gate_up_packed: torch.Tensor,  # [S, 2I, H//2] uint8
    gate_up_scale: torch.Tensor,   # [S, 2I, H//32] e8m0
    down_packed: torch.Tensor,     # [S, H, I//2] uint8
    down_scale: torch.Tensor,      # [S, H, I//32] e8m0
    swiglu_limit: float,
    num_rows: int,
    act_block: int = 128,
) -> torch.Tensor:
    """Grouped-GEMM counterpart of :func:`routed_experts_fp4` for dense prefill
    chunks: one moe_align sort shared by both GEMMs, each expert's weights
    dequantized once per N-tile instead of once per route. Same FP8
    round-tripped activations; differs from the GEMV only in fp32 accumulation
    order (tl.dot tree vs sequential K-walk)."""
    T, top_k = slots.shape
    if T * top_k < _GROUPED_MIN_ROUTES:
        return routed_experts_fp4(
            x, slots, topk_weights,
            gate_up_packed, gate_up_scale, down_packed, down_scale, swiglu_limit, act_block=act_block,
        )
    H = x.shape[1]
    two_I = gate_up_packed.shape[1]
    I = two_I // 2
    routes = T * top_k
    # One static config for every density (no autotune): the kernel is
    # dequant-floor-bound, so per-expert padding at BLOCK_M=64 costs the same
    # as tighter tiles while keeping the wgmma-wide M tile on sm_90.
    cfg = dict(
        BLOCK_SIZE_M=64, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=8,
        num_warps=8, num_stages=_PREFILL_STAGES,
    )
    if _PREFILL_TILE is not None:  # M / N tiles and warps only: BLOCK_SIZE_K (the K order, so the bits) stays
        cfg.update(BLOCK_SIZE_M=_PREFILL_TILE[0], BLOCK_SIZE_N=_PREFILL_TILE[1], num_warps=_PREFILL_TILE[2])
    sorted_ids, expert_ids, ntpp = moe_align_block_size(slots, cfg["BLOCK_SIZE_M"], num_rows)
    tw = topk_weights.reshape(-1).contiguous()

    x = act_quant_fp8_roundtrip(x, act_block)  # gate_up activation -> FP8 round-trip (no clone)
    gate_up = torch.empty((T, top_k, two_I), dtype=x.dtype, device=x.device)
    _grouped_prefill(
        x, gate_up_packed, gate_up_scale, gate_up, tw,
        sorted_ids, expert_ids, ntpp, routes, top_k, False, cfg,
    )
    # [T, top_k, I] with the down activation's FP8 round-trip in the same pass
    act = fused_swiglu(gate_up, swiglu_limit, act_block=act_block).reshape(routes, I)
    down = torch.empty((T, top_k, H), dtype=x.dtype, device=x.device)
    _grouped_prefill(
        act, down_packed, down_scale, down, tw,
        sorted_ids, expert_ids, ntpp, routes, 1, True, cfg,
    )
    return down.sum(dim=1)  # [T, H]


__all__ = ["routed_experts_fp4", "routed_experts_fp4_prefill", "_grouped_decode"]
