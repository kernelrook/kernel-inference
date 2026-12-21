"""DeepSeek-V4.1 MoE block: sqrtsoftplus router with a selection-only correction bias, one shared
clamped-SwiGLU expert, and the routed MXFP4 experts on the shared offload cache.

Router (reference ``Gate``): ``scores = sqrt(softplus(x @ W^T))`` in fp32; the bias picks the experts,
the unbiased scores weight them (renormalized, ``+1e-20`` as in training), times ``route_scale``.
Image-span tokens select experts using the checkpoint's separate ``bias_vl``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Tuple

import torch
from kernel_inference.core import get_global_ctx
from kernel_inference.kernel.triton.dsv4.bf16_linear import bf16_linear_fp32
from kernel_inference.kernel.triton.dsv4.rows import PREFILL_PIECE_ROWS, in_row_pieces
from kernel_inference.kernel.triton.dsv4.router import router_select
from kernel_inference.kernel.triton.dsv4.swiglu import fused_swiglu
from kernel_inference.layers import BaseOP, LinearReplicated, make_moe_layer

from .args import DeepseekV41Args

if TYPE_CHECKING:
    from kernel_inference.models.config import ModelConfig

TopK = Tuple[torch.Tensor, torch.Tensor]


# research: ring the NVMe tier before the shared expert
_EARLY_POST = os.environ.get("FREETOKEN_NVME_EARLY_POST") == "1"


class Router(BaseOP):
    def __init__(self, args: DeepseekV41Args, *, num_experts: int | None = None, topk: int | None = None):
        """``num_experts`` / ``topk`` override the backbone's (the DSpark stages route 128 experts, top-3)."""
        num_experts = num_experts or args.n_routed_experts
        self.topk = topk or args.n_activated_experts
        self.score_func = args.score_func
        self.norm_topk_prob = args.norm_topk_prob
        self.route_scale = args.route_scale
        self.weight = torch.empty(num_experts, args.dim, dtype=torch.bfloat16)
        self.bias = torch.empty(num_experts, dtype=torch.float32)
        self._bias_vl = None  # bound to the visual stack's per-layer routing bias after loading

    def forward(self, x: torch.Tensor, *, image_mask: torch.Tensor | None = None) -> TopK:
        return self.select(in_row_pieces(lambda p: bf16_linear_fp32(p, self.weight), x), image_mask=image_mask)

    def select(self, scores: torch.Tensor, *, image_mask: torch.Tensor | None = None) -> TopK:
        """Weights and ids from the logits ``x @ W^T`` (fp32)."""
        if image_mask is not None:
            assert self._bias_vl is not None, "image routing bias was not loaded"
        return router_select(
            scores.view(-1, scores.shape[-1]), self.bias, self.topk,
            score_func=self.score_func, normalize=self.norm_topk_prob, route_scale=self.route_scale,
            alternate_bias=self._bias_vl, alternate_mask=image_mask,
        )


class SharedExpert(BaseOP):
    """The dense clamped-SwiGLU expert every token passes through (fp8 block-32 linears)."""

    def __init__(self, args: DeepseekV41Args, *, quant_config=None, prefix: str = ""):
        self.w1 = LinearReplicated(args.dim, args.moe_inter_dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w1")
        self.w2 = LinearReplicated(args.moe_inter_dim, args.dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w2")
        self.w3 = LinearReplicated(args.dim, args.moe_inter_dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.w3")
        self.limit = args.swiglu_limit

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = fused_swiglu(self.w1.forward(x), self.w3.forward(x), self.limit, x.dtype)
        return self.w2.forward(h)


class MoE(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args: DeepseekV41Args = config.dsv41_args
        self.dim = args.dim
        self.gate = Router(args)
        self.shared_experts = SharedExpert(args, quant_config=config.quant, prefix=f"{prefix}.shared_experts")
        # every layer is MoE: the offload cache indexes experts by layer id directly
        self.experts = make_moe_layer(
            config,
            layer_id=layer_id,
            activation="swiglu_clamp",
            renormalize=args.norm_topk_prob,
            limit=args.swiglu_limit,
            quant_config=config.quant,
            prefix=f"{prefix}.experts",
        )
        # --moe-nvme-prefetch next-layer: the next layer's router and the NVMe tier it feeds
        self._next_gate: Router | None = None
        self._tier = None
        # --moe-nvme-ram-policy learned: the tier's eviction hints, fed this layer's router logits
        self._hints = None
        self._slot_for_id: torch.Tensor | None = None
        from kernel_inference.kernel.triton import gpu_stamps

        if gpu_stamps.ENABLED and gpu_stamps.STAMPS is None and torch.cuda.is_available():
            gpu_stamps.STAMPS = gpu_stamps.GpuStamps(args.n_layers, torch.device("cuda", torch.cuda.current_device()))

    def bind_next_router(self, gate: Router, tier) -> None:
        self._next_gate, self._tier = gate, tier

    def bind_eviction_hints(self, hints, slot_for_id: torch.Tensor) -> None:
        self._hints, self._slot_for_id = hints, slot_for_id

    def _route(self, x: torch.Tensor, image_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if self._hints is None:
            return self.gate.forward(x, image_mask=image_mask)
        logits = bf16_linear_fp32(x, self.gate.weight)
        weights, indices = self.gate.select(logits, image_mask=image_mask)
        self._hints.update(self.experts.layer_id, logits.view(-1, logits.shape[-1]), indices, self._slot_for_id,
                           prefill=get_global_ctx().batch.is_prefill)
        return weights, indices

    def forward(self, x: torch.Tensor, *, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        from .model import _prof_mark

        shape = x.shape
        x = x.view(-1, self.dim)
        T, P = x.shape[0], PREFILL_PIECE_ROWS
        if T > P:
            # a prefill group of several PREFILL_PIECE_ROWS-row pieces: the router and the shared expert run piece
            # by piece (their BLAS GEMMs' bits depend on the row count), the routed experts once over the group --
            # the grouped fp4 GEMM computes every row as a one-piece launch does and dequantizes each expert once
            routes = [self._route(x[i : i + P], None if image_mask is None else image_mask[i : i + P]) for i in range(0, T, P)]
            weights, indices = torch.cat([r[0] for r in routes]), torch.cat([r[1] for r in routes])
            _prof_mark("router")
            shared = torch.cat([self.shared_experts.forward(x[i : i + P]) for i in range(0, T, P)])
            _prof_mark("shared")
            routed = self.experts.routed_forward(x, weights, indices)
            _prof_mark("routed")
            return (routed + shared).view(shape)
        from kernel_inference.kernel.triton.gpu_stamps import stamp

        lid = self.experts.layer_id
        stamp(lid, 0)
        weights, indices = self._route(x, image_mask)
        if self._next_gate is not None and not get_global_ctx().batch.is_prefill:
            # this layer's input stands in for the next layer's: its experts are read from disk while this layer runs
            nxt = self.experts.layer_id + 1
            if self._hints is not None and self._hints.prefetch_weights is not None:
                ahead = bf16_linear_fp32(x, self._next_gate.weight)
                self._tier.post_prefetch(nxt, self._hints.select(nxt, ahead, self._next_gate.bias, self._slot_for_id))
            else:
                self._tier.post_prefetch(nxt, self._next_gate.forward(x)[1])
        # the shared expert runs before the routed experts (same stream, so it does not overlap the
        # hybrid decode's CPU work, whose submit follows it -- reordering that is follow-up work)
        early = (not get_global_ctx().batch.is_prefill
                 and getattr(self.experts, "can_begin_decode_ensure", lambda **_: False)(require_dma=not _EARLY_POST))
        if early:
            # the disk reads for this layer's misses run under the shared expert
            self.experts.begin_decode_ensure(indices)
        _prof_mark("router")
        stamp(lid, 1)
        shared = self.shared_experts.forward(x)
        _prof_mark("shared")
        stamp(lid, 2)
        routed = (self.experts.routed_forward(x, weights, indices, pre_ensured=True) if early
                  else self.experts.routed_forward(x, weights, indices))
        _prof_mark("routed")
        stamp(lid, 5)
        return (routed + shared).view(shape)


__all__ = ["MoE", "Router", "SharedExpert"]
