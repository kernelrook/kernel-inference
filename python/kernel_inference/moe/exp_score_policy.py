"""exp-score policy: slots into the MoE cache-policy registry.

Keep-score eviction: score = freq * exp(-lam * token_age); evict the lowest.
Semantics ported from the reference implementation (moe_cache_sim ExpScorePolicy):

- token clock advances on MoE layer rewind (layer_id <= last_layer)
- per-(layer, expert) integer frequency, ``freq >>= 1`` every ``freq_decay_interval``
  tokens (half-life; default 26)
- victim score ``freq * exp(-lam * token_age)``; lowest score first
- tie-break: raw frequency, then slot id
- free slots fill before occupied victims; same-step hits are not evictable

Policy-owned metadata (freq / last-touch / token clock) lives on the policy
instance, NOT on CacheState, per the cache-policy contract. The physical cache
executes whatever :meth:`choose_victims` decides.

The GPU hot path fuses observation, victim selection, and slot installation.
The host victim selector remains the reference for CPU execution and traces.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from kernel_inference.moe.cache_policy import (
    AccessObservation,
    BasePolicy,
    CacheState,
    register_policy,
)
from kernel_inference.moe.exp_score import (
    DEFAULT_EXP_SCORE_DECAY,
    DEFAULT_EXP_SCORE_LAM,
    select_exp_score_victims,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kernel_inference.moe.offload_cache import OffloadMoeCache


@register_policy("exp-score")
class ExpScorePolicy(BasePolicy):
    """Exponential-recency frequency eviction (score = freq * exp(-lam * age))."""

    name = "exp-score"

    def __init__(
        self,
        *,
        cache: "OffloadMoeCache",
        lam: float = DEFAULT_EXP_SCORE_LAM,
        freq_decay_interval: int = DEFAULT_EXP_SCORE_DECAY,
        **_unused,
    ) -> None:
        self._cache = cache
        self.lam = float(lam)
        self.freq_decay_interval = int(freq_decay_interval)
        if self.lam < 0:
            raise ValueError(f"exp-score lam must be >= 0, got {self.lam}")
        if self.freq_decay_interval < 1:
            raise ValueError(
                f"exp-score freq_decay_interval must be >= 1, got {self.freq_decay_interval}"
            )
        self.num_layers = cache.num_layers
        self.num_experts = cache.num_experts
        self.device = cache.device
        # Policy-owned metadata (CacheState carries none of this by design).
        self.freq = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int32, device=self.device
        )
        self.last = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int64, device=self.device
        )
        self._last_layer = -1  # layer-rewind clock
        self._token = 0  # host mirror (tests/traces)
        # Device-side clock/decay so observation never syncs to the host
        # (required for CUDA graph capture in the decode loop).
        self._token_t = torch.zeros((), dtype=torch.int64, device=self.device)
        self._last_layer_t = torch.full((), -1, dtype=torch.int32, device=self.device)

    # --- observation: advance the token clock + bump frequency ----------- --
    def observe_access(self, obs: AccessObservation) -> None:
        self._token = int(self._token_t.item())
        self._last_layer = int(self._last_layer_t.item())
        advance = self._last_layer >= 0 and obs.layer_id <= self._last_layer
        if advance:
            self._token += 1
        self._last_layer = obs.layer_id
        self._token_t.fill_(self._token)
        self._last_layer_t.fill_(self._last_layer)
        req = obs.required.view(-1).long()
        self.freq[obs.layer_id].index_add_(0, req, torch.ones_like(req, dtype=torch.int32))
        self.last[obs.layer_id].index_fill_(0, req, self._token)
        if advance and self._token % self.freq_decay_interval == 0:
            self.freq >>= 1

    # --- decision ----------------------------------------------------------
    def choose_victims(
        self,
        *,
        layer_id: int,
        incoming_expert_ids: torch.Tensor,
        cache_state: CacheState,
    ) -> torch.Tensor:
        n_miss = int(incoming_expert_ids.view(-1).numel())
        victims = select_exp_score_victims(
            n_miss=n_miss,
            cache_size=cache_state.cache_size,
            id_of_slot=cache_state.id_of_slot.view(-1).tolist(),
            usage=cache_state.usage.view(-1).tolist(),
            step=int(cache_state.step.item()),
            num_experts=cache_state.num_experts,
            freq=self.freq.tolist(),
            last=self.last.tolist(),
            token=int(self._token_t.item()),
            lam=self.lam,
        )
        return torch.tensor(victims, dtype=torch.int32, device=cache_state.id_of_slot.device)

    # --- fused decision+install (production hot path) ----------------------
    def ensure(self, cache: 'OffloadMoeCache', layer_id: int, expert_ids: torch.Tensor) -> None:
        """Admit every routed expert using graph-safe exp-score eviction."""
        self.ensure_hybrid(cache, layer_id, expert_ids, cache.num_experts, offload=True)

    def ensure_hybrid(
        self,
        cache: 'OffloadMoeCache',
        layer_id: int,
        expert_ids: torch.Tensor,
        max_fetch: int,
        fetch_fraction: float = 0.0,
        weights: torch.Tensor | None = None,
        clamp: bool = False,
        fetch_cap: int | None = None,
        *,
        offload: bool = False,
    ):
        """Hybrid path: admit at most max_fetch of the step misses; overflow -> -1 for
        CPU compute. CUDA-graph-safe (the hybrid ensure kernel, exp-score branch); returns
        the routes split between GPU and CPU.
        """
        from kernel_inference.moe.offload_kernels import ensure_experts_hybrid

        return ensure_experts_hybrid(
            cache, layer_id, expert_ids, weights, max_fetch, fetch_fraction, clamp, fetch_cap,
            exp_policy=self, offload=offload,
        )

    def _observe_device(self, cache: 'OffloadMoeCache', layer_id: int, expert_ids: torch.Tensor) -> None:
        """Advance the exp-score token clock + bump per-(layer, expert) frequency
        on-device only (no host sync) so it is safe during CUDA graph capture.
        """
        if not expert_ids.is_cuda:
            self.observe_access(AccessObservation(
                layer_id, expert_ids, None, None, None, None,
            ))
            return
        import triton
        from kernel_inference.moe.offload_kernels import _exp_score_observe_kernel
        _exp_score_observe_kernel[(1,)](
            expert_ids, self.freq, self.last, self._token_t, self._last_layer_t,
            layer_id, expert_ids.numel(), self.num_experts,
            self.num_layers * self.num_experts, self.freq_decay_interval,
            BLOCK_E=triton.next_power_of_2(self.num_experts),
        )

    def on_admit(self, *, layer_id: int, expert_id: int, slot: int) -> None:
        return None

    def on_evict(self, *, layer_id: int, expert_id: int, slot: int) -> None:
        return None


__all__ = ["ExpScorePolicy"]
