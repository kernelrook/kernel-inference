"""Replaceable MoE cache-policy abstraction.

Separates *decision* (which experts get which slots) from *mechanism* (moving
bank bytes, slot mapping, CUDA copy plumbing). The physical cache
(:class:`kernel_inference.moe.offload_cache.OffloadMoeCache`) owns GPU memory, pinned
sources, slot maps, H2D copies, and CUDA-graph-safe execution; the policy owns
only the choice of which resident slots an incoming expert should displace.

The interface is *device-first*: a policy may keep its metadata on GPU tensors
and express its decision as a single kernel call so the hot decode loop stays
CUDA-graph capturable. No Python per-expert loops, no per-token allocation,
no host sync in the default path.

Concretely, the runtime flow becomes::

    required = router_experts                       # raw expert ids, one layer
    hits, misses = cache.lookup(required)           # ids currently resident
    policy.observe_access(required=..., hits=..., misses=...)
    gpu_loads, cpu_loads = split(misses)            # offload: all; hybrid: planner
    victims = policy.choose_victims(incoming=gpu_loads, cache_state=state)
    cache.assign_slots(gpu_loads, victims)          # slot_for_id / id_of_slot / usage
    cache.copy_missing(...)                         # H2D (pinned -> GPU slots)
    cpu_executor.run(cpu_loads)                     # hybrid only

``assign_slots`` + ``copy_missing`` are pure mechanism; every policy shares them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import torch

if TYPE_CHECKING:  # pragma: no cover - typing only
    from kernel_inference.moe.offload_cache import OffloadMoeCache


@dataclass
class CacheState:
    """Read-only snapshot of the physical cache a policy consults.

    Deliberately minimal: only what a victim-selection algorithm needs to make
    a decision. Anything policy-specific (LRU ``last_access``, TinyLFU
    frequency, SeqMoE ``predicted_next_use``) belongs on the policy instance,
    not here.
    """

    num_layers: int
    num_experts: int
    cache_size: int
    slot_for_id: torch.Tensor  # [L, E] int32, -1 when not resident
    id_of_slot: torch.Tensor  # [S] int32 flat id (layer * E + expert), -1 when free
    usage: torch.Tensor  # [S] int64 step of last touch (LRU clock; shared)
    step: torch.Tensor  # () int64 monotonic clock

    def is_resident(self, layer_id: int, expert_id: int) -> int:
        """Host-side convenience for tests/debug traces (NOT for the hot path)."""
        return int(self.slot_for_id[layer_id, expert_id].item())


@dataclass
class AccessObservation:
    """One layer-step's router demand and how the cache classified it.

    Distinct from *admission*: in hybrid mode a CPU-computed miss is still a
    router access even though it never enters the GPU cache. Policies (and the
    opt-in decision trace) see all of it, so a future predictor can learn from
    the full demand signal rather than only from what happened to be fetched.
    """

    layer_id: int
    required: torch.Tensor  # [K] raw expert ids (pre-rewrite), read-only
    hits: torch.Tensor  # [K] bool mask over ``required``
    misses: torch.Tensor  # [K] bool mask over ``required``
    gpu_misses: torch.Tensor  # [K] bool: misses routed to GPU fetch/admission
    cpu_misses: torch.Tensor  # [K] bool: misses routed to CPU compute (hybrid)


class MoeCachePolicy(Protocol):
    """Decision-making contract for the MoE expert cache.

    Implementations must be cheap to call per decode step and must not own GPU
    memory, perform CUDA copies, or schedule CPU expert execution. The cache
    invokes these hooks; the cache executes whatever they decide.
    """

    name: str

    def observe_access(self, obs: AccessObservation) -> None:
        """Record router demand + hit/miss classification. May be a no-op."""

    def choose_victims(
        self,
        *,
        layer_id: int,
        incoming_expert_ids: torch.Tensor,
        cache_state: CacheState,
    ) -> torch.Tensor:
        """Return victim slot ids for the incoming experts, same order as input.

        Device-side tensor, same dtype/shape contract as the kernel that will
        consume it. Implementations must not mutate ``cache_state``; the cache
        performs the actual admission.
        """

    def on_admit(self, *, layer_id: int, expert_id: int, slot: int) -> None:
        """Called after the cache installs ``expert_id`` into ``slot``."""

    def on_evict(self, *, layer_id: int, expert_id: int, slot: int) -> None:
        """Called after the cache evicts ``expert_id`` from ``slot``."""


class BasePolicy:
    """Convenience base: no-op hooks, name inferred from the class attribute."""

    name: str = "base"

    def observe_access(self, obs: AccessObservation) -> None:  # noqa: D102
        return None

    def on_admit(self, *, layer_id: int, expert_id: int, slot: int) -> None:  # noqa: D102
        return None

    def on_evict(self, *, layer_id: int, expert_id: int, slot: int) -> None:  # noqa: D102
        return None


# --- registry ---------------------------------------------------------------
# Selection happens once at engine init; the hot path resolves ``policy`` on
# the cache object and never re-looks-up by string.
_POLICY_REGISTRY: dict[str, type] = {}


def register_policy(name: str):
    """Class decorator: register a policy implementation under ``name``."""

    def _wrap(cls):
        cls.name = name
        _POLICY_REGISTRY[name] = cls
        return cls

    return _wrap


def available_policies() -> tuple[str, ...]:
    return tuple(sorted(_POLICY_REGISTRY))


def create_policy(name: str, *, cache: "OffloadMoeCache", **kwargs) -> MoeCachePolicy:
    """Instantiate the named policy bound to ``cache``.

    ``cache`` is passed so the policy can alias (not copy) the cache's own
    metadata tensors — e.g. LRU reuses ``usage``/``step`` directly rather than
    allocating a second clock.
    """
    try:
        cls = _POLICY_REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"unknown moe cache policy {name!r}; available: {available_policies()}"
        ) from None
    try:
        return cls(cache=cache, **kwargs)
    except TypeError:
        # Policy implementations are not required to accept a cache binding.
        return cls(**kwargs)




# Import built-in policy modules at the bottom of this file so that simply
# importing ``kernel_inference.moe.cache_policy`` registers them in the registry.
# Subclasses can still be registered independently via ``@register_policy``.
import kernel_inference.moe.lru_policy  # noqa: E402,F401  (registers "lru")
import kernel_inference.moe.exp_score_policy  # noqa: E402,F401  (registers "exp-score")
import kernel_inference.moe.predictive_policy  # noqa: E402,F401  (registers "predictive")

__all__ = [
    "AccessObservation",
    "BasePolicy",
    "CacheState",
    "MoeCachePolicy",
    "available_policies",
    "create_policy",
    "register_policy",
]
