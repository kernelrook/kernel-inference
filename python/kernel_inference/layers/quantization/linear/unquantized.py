"""bf16 Linear: one kernel (torch), no scheme."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from kernel_inference.kernel.triton.dsv4.rows import PREFILL_PIECE_ROWS, in_row_pieces

from ..registry import LayerKind, register_method
from ..scheme import QuantKind
from .base import LinearKernel, LinearMethod


class TorchLinearKernel(LinearKernel):
    name = "torch"

    def apply(self, layer: Any, x: torch.Tensor) -> torch.Tensor:
        # an fp32 activation stream (DeepSeek-V4's compressors) upcasts the bf16 weight on the fly, as the reference does
        w, b = layer.weight, layer.bias
        if w.dtype != x.dtype:
            w = w.to(x.dtype)
            b = b.to(x.dtype) if b is not None else None
        if getattr(layer, "decode_gemv", False) and x.is_cuda and x.dim() == 2 and b is None \
                and w.dtype == torch.bfloat16 and x.is_contiguous():
            from kernel_inference.kernel.triton.decode_gemv import decode_gemv, decode_gemv_rows, rows_mode

            if x.shape[0] == 1:
                return decode_gemv(x, w)
            if rows_mode(x.shape[0]):
                return decode_gemv_rows(x, w)
        if x.dim() == 2 and x.shape[0] > PREFILL_PIECE_ROWS:
            # BLAS picks the reduction by the row count: big prefill chunks compute like PREFILL_PIECE_ROWS ones
            return in_row_pieces(lambda p: F.linear(p, w, b), x)
        return F.linear(x, w, b)


@register_method(QuantKind.NONE, LayerKind.LINEAR)
class UnquantizedLinearMethod(LinearMethod):
    candidates = (TorchLinearKernel,)

    def create_weights(self, layer: Any) -> None:
        g = self.cfg
        layer.weight = torch.empty(g.out_features, g.in_features)
