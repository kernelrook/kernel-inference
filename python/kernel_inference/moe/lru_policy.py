"""LRU MoE cache policy: the default, behavior-preserving implementation.

Wraps the two existing device-side LRU admission paths:

* offload: flashlib's :func:`lru_ensure` (device-side victim argmin + install).
* hybrid: ``ensure_experts_hybrid``'s capped-fetch variant (same LRU victim rule,
  but only the chosen GPU-fetch subset is admitted; overflow misses are routed
  to CPU compute).

Both compute the victim decision AND perform the slot install inside one kernel
for CUDA-graph safety (device-side, fixed shapes, no host sync). The policy
therefore exposes the *decision* through :meth:`choose_victims` for callers that
want an explicit split (tests, debug traces) while the production hot path uses
:meth:`ensure`, which fuses decision+install exactly as the pre-refactor cache
did — no extra work added to the decode loop.

Policy metadata (LRU ``last_access``) aliases the cache's existing ``usage`` /
``step`` tensors rather than maintaining a second clock, per the refactor's
"reuse existing metadata" requirement.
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

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kernel_inference.moe.offload_cache import OffloadMoeCache
    from kernel_inference.moe.offload_kernels import HybridRoutes


@register_policy("lru")
class LruPolicy(BasePolicy):
    """Least-recently-used victim selection.

    Behavior-preserving wrapper: the underlying kernels and their exact victim
    choice (argmin of ``usage``, tie-break to lowest slot) are unchanged from the
    pre-refactor cache. This class only decides *where that decision lives*.
    """

    name = "lru"

    def __init__(self, *, cache: "OffloadMoeCache", **_unused) -> None:
        self._cache = cache
        # Alias the cache's LRU clock/metadata — no duplicate state.
        self.last_access = cache.usage  # [S] int64 step of last touch
        self.clock = cache.step  # () int64 monotonic step counter

    # --- observation (cheap; no device work unless a subclass adds it) -------
    def observe_access(self, obs: AccessObservation) -> None:
        # LRU's only "observation" is the usage bump already fused into the
        # ensure kernel's hit path (Phase 1 of lru_ensure). Nothing extra to do
        # here without adding a host sync or a second kernel launch.
        return None

    # --- decision ----------------------------------------------------------
    def choose_victims(
        self,
        *,
        layer_id: int,
        incoming_expert_ids: torch.Tensor,
        cache_state: CacheState,
    ) -> torch.Tensor:
        """Explicit LRU victim slots (argmin of ``usage``), for tests/debug.

        The production hot path does NOT call this — it calls :meth:`ensure`,
        which performs the identical selection inside the admission kernel. This
        method exists so tests can assert the policy's choice matches what the
        fused path actually did, and so non-LRU policies can be compared head to
        head on the same trace.

        Host-side (``.tolist()``) by design: this is a debug/test affordance,
        not a hot-path API. Returns [num_incoming] int32 victim slots.
        """
        incoming = incoming_expert_ids.view(-1).tolist()
        usage = cache_state.usage.tolist()
        step = int(cache_state.step.item())
        taken: set[int] = set()
        victims: list[int] = []
        for _expert in incoming:
            best = -1
            best_key = None
            for slot, u in enumerate(usage):
                if slot in taken:
                    continue
                # Mirror the kernel: skip slots already bumped this step (they
                # were hits this call and are not evictable).
                if u == step:
                    continue
                key = (u, slot)
                if best_key is None or key < best_key:
                    best_key = key
                    best = slot
            if best < 0:
                raise RuntimeError(
                    "choose_victims: no evictable slot "
                    f"(cache_size={cache_state.cache_size}, incoming={len(incoming)})"
                )
            taken.add(best)
            victims.append(best)
        return torch.tensor(victims, dtype=torch.int32)

    # --- fused decision+install (production hot path) ----------------------
    def ensure(self, cache: "OffloadMoeCache", layer_id: int, expert_ids: torch.Tensor) -> None:
        """Offload path: make every routed expert resident, rewrite ``expert_ids``
        to slot ids in place. Exactly the pre-refactor ``ensure_experts`` work,
        now routed through the policy object."""
        from kernel_inference.moe.offload_kernels import ensure_experts

        ensure_experts(cache, layer_id, expert_ids)

    def ensure_hybrid(
        self,
        cache: "OffloadMoeCache",
        layer_id: int,
        expert_ids: torch.Tensor,
        max_fetch: int,
        fetch_fraction: float,
        weights: torch.Tensor | None = None,
        clamp: bool = False,
        fetch_cap: int | None = None,
    ) -> "HybridRoutes":
        """Hybrid path: admit at most ``max_fetch`` (or the bandwidth-matched
        fraction) of the step's misses; rewrite overflow misses to -1 for the
        CPU executor and return the routes split between GPU and CPU."""
        from kernel_inference.moe.offload_kernels import ensure_experts_hybrid

        return ensure_experts_hybrid(cache, layer_id, expert_ids, weights, max_fetch, fetch_fraction, clamp, fetch_cap)

    # --- admission/eviction hooks (no-ops: the kernel does this atomically) --
    def on_admit(self, *, layer_id: int, expert_id: int, slot: int) -> None:
        return None

    def on_evict(self, *, layer_id: int, expert_id: int, slot: int) -> None:
        return None


__all__ = ["LruPolicy"]
