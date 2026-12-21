"""Exponential-recency frequency score for the MoE GPU expert cache.

ONLINE / CAUSAL — deployable. No future routing information.

Ported from the reference implementation (``moe_cache_sim.policies.exp_score``):

- per-(layer, expert) integer frequency with ``freq >>= 1`` every
  ``freq_decay_interval`` tokens (half-life; default 26)
- victim score ``freq * exp(-lam * token_age)``; lowest score first
- tie-break: raw frequency, then slot id
- free slots fill before occupied victims; same-step hits are not evictable

The policy class that slots into the registry lives in
:mod:`kernel_inference.moe.exp_score_policy`; this module holds the pure scoring and
victim-selection math so it can be unit-tested and reused (e.g. by the prefetch
source) without touching the cache.
"""
from __future__ import annotations

import heapq
from collections.abc import Sequence
from math import exp

EXP_SCORE_POLICY = "exp-score"
DEFAULT_EXP_SCORE_LAM = 0.045
DEFAULT_EXP_SCORE_DECAY = 26


def is_exp_score(policy: str) -> bool:
    return policy == EXP_SCORE_POLICY


def exp_score_value(freq: int, age: int, lam: float) -> float:
    """Keep-score for a resident; callers evict the minimum."""
    if freq <= 0:
        return 0.0
    return float(freq) * exp(-float(lam) * max(0, int(age)))


def select_exp_score_victims(
    *,
    n_miss: int,
    cache_size: int,
    id_of_slot: Sequence[int],
    usage: Sequence[int],
    step: int,
    num_experts: int,
    freq: Sequence[Sequence[int]],
    last: Sequence[Sequence[int]],
    token: int,
    lam: float,
) -> list[int]:
    """Return ``n_miss`` victim slots (free first, then lowest exp-score).

    ``id_of_slot`` is the flat id (layer * num_experts + expert), -1 when free.
    ``freq``/``last`` are [num_layers, num_experts] host views of the metadata
    (``last`` is the last token-touch of each (layer, expert), -1 if never).
    ``token`` is the current exp-score token clock. ``usage[s] != step`` marks
    slots touched this step (hits) which are not evictable.
    """
    if n_miss <= 0:
        return []

    def key(slot: int) -> tuple:
        gid = int(id_of_slot[slot])
        if gid < 0:
            return (-1e18, 0, slot)  # free slots fill first
        layer = gid // num_experts
        expert = gid % num_experts
        f = int(freq[layer][expert])
        last_t = int(last[layer][expert])
        age = max(0, token - last_t) if last_t >= 0 else token + 1
        score = exp_score_value(f, age, lam)
        return (score, f, slot)

    evictable = [s for s in range(cache_size) if int(usage[s]) != step]
    if n_miss > len(evictable):
        raise RuntimeError(
            f"exp-score: {n_miss} misses but only {len(evictable)} evictable slots"
        )
    if n_miss == len(evictable):
        return sorted(evictable, key=key)
    # Only need the n_miss worst residents — avoid sorting the whole cache.
    return heapq.nsmallest(n_miss, evictable, key=key)


__all__ = [
    "DEFAULT_EXP_SCORE_DECAY",
    "DEFAULT_EXP_SCORE_LAM",
    "EXP_SCORE_POLICY",
    "exp_score_value",
    "is_exp_score",
    "select_exp_score_victims",
]
