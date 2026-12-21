from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from kernel_inference.core import get_global_ctx
from kernel_inference.distributed import get_tp_info
from kernel_inference.kernel.triton.decode_gemv import decode_gemv, decode_gemv_pair, decode_gemv_pair_rows, decode_gemv_rows, rows_mode
from kernel_inference.moe.fused import fused_topk
from kernel_inference.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid
from kernel_inference.models.qwen3_5_moe.moe import Qwen3_5MoE

if TYPE_CHECKING:
    from kernel_inference.models.config import ModelConfig


class Qwen4ExpMoE(Qwen3_5MoE):
    """Qwen3_5MoE with the shared-expert gate on triton instead of gemv + sigmoid + mul + add.

    Same weights, same state dict. The gate reduction stays ahead of the routed experts, which may write into ``hidden_states`` in place.
    """

    _router_shared_ready = False

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        gate_up, router = self.shared_expert.gate_up_proj, self.gate
        self._router_shared_ready = (get_tp_info().size == 1 and gate_up.weight.dtype == router.weight.dtype == torch.bfloat16
                and gate_up.bias is None and router.bias is None and gate_up.weight.shape[0] % 4 == 0
                and getattr(gate_up, "decode_gemv", False) and getattr(router, "decode_gemv", False))

    supports_deferred_epilogue = True

    def forward(self, hidden_states: torch.Tensor, defer_epilogue: bool = False) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        if (self._router_shared_ready and (num_tokens == 1 or rows_mode(num_tokens)) and hidden_states.dtype == torch.bfloat16
                and hidden_states.is_contiguous() and self.shared_expert.down_proj.weight.dtype == torch.bfloat16):
            # Rows keep their 4-row tile positions (gate_up rows % 4 == 0), so each output is bit-identical.
            rows = self.shared_expert.gate_up_proj.weight.shape[0]
            pair, gemv = (decode_gemv_pair, decode_gemv) if num_tokens == 1 else (decode_gemv_pair_rows, decode_gemv_rows)
            both = pair(hidden_states, self.shared_expert.gate_up_proj.weight, self.gate.weight)
            router_logits = both[:, rows:]
            shared = gemv(both[:, :rows], self.shared_expert.down_proj.weight, silu_input=True)
        else:
            router_logits = self.gate.forward(hidden_states)
            shared = self.shared_expert.forward(hidden_states)
        gate = shared_gate_sigmoid(hidden_states, self.shared_expert_gate.weight.view(-1))
        predictor = getattr(self.experts, 'expert_predictor', None)
        if predictor is not None and not get_global_ctx().batch.is_prefill:
            weights, ids = fused_topk(hidden_states=hidden_states, gating_output=router_logits,
                                     topk=self.experts.top_k, renormalize=self.experts.renormalize)
            predictor.target(self.experts.layer_id, ids)
            routed = self.experts.routed_forward(hidden_states, weights, ids)
        elif ((num_tokens == 1 or rows_mode(num_tokens)) and not get_global_ctx().batch.is_prefill
                and getattr(self.experts, "decode_epilogue_ok", lambda: False)()):
            # The route sum and the shared-gate epilogue run as one launch, bit-identical to the pair.
            weights, ids = fused_topk(hidden_states=hidden_states, gating_output=router_logits,
                                      topk=self.experts.top_k, renormalize=self.experts.renormalize)
            if defer_epilogue:
                return self.experts.routed_forward(hidden_states, weights, ids, epilogue=(shared, gate, True))
            return self.experts.routed_forward(hidden_states, weights, ids, epilogue=(shared, gate)).view(num_tokens, hidden_dim)
        else:
            routed = self.experts.forward(hidden_states=hidden_states, router_logits=router_logits)
        return shared_gate_mul_add(routed, shared, gate).view(num_tokens, hidden_dim)


__all__ = ["Qwen4ExpMoE"]
