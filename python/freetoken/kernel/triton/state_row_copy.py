"""Copy one row of per-layer state into a pool slot, both picked on the device (graph-capturable)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _copy_state_row_kernel(dst_ptr, src_ptr, slot_ptr, count_ptr, dst_stride_l, dst_stride_s, src_stride_l,
                           src_stride_r, F, BLOCK: tl.constexpr):
    layer = tl.program_id(0).to(tl.int64)
    slot = tl.load(slot_ptr).to(tl.int64)
    row = tl.load(count_ptr).to(tl.int64) - 1
    offs = tl.program_id(1).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < F
    values = tl.load(src_ptr + layer * src_stride_l + row * src_stride_r + offs, mask)
    tl.store(dst_ptr + layer * dst_stride_l + slot * dst_stride_s + offs, values, mask)


def copy_state_row(dst: torch.Tensor, slot: torch.Tensor, src: torch.Tensor, count: torch.Tensor) -> None:
    """``dst[:, slot] = src[:, count - 1]`` for every layer in one pass, where ``dst`` is ``[layers, slots, ...]``,
    ``src`` is ``[layers, rows, ...]`` and ``slot`` / ``count`` are one-element device integers.

    Same bytes as ``dst.index_copy_(1, slot, src.index_select(1, count - 1))``, without the gathered temporary."""
    assert dst.shape[0] == src.shape[0] and dst.shape[2:] == src.shape[2:] and dst.dtype == src.dtype
    assert slot.numel() == 1 and count.numel() == 1
    feature = dst[0, 0].numel()
    assert dst[0, 0].is_contiguous() and src[0, 0].is_contiguous()
    block = 2048
    _copy_state_row_kernel[(dst.shape[0], triton.cdiv(feature, block))](
        dst, src, slot, count, dst.stride(0), dst.stride(1), src.stride(0), src.stride(1), feature, BLOCK=block,
        num_warps=4)


__all__ = ["copy_state_row"]
