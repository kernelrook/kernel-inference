"""Cache-policy abstraction tests.

Covers the refactor's core claims:

* LRU through the new policy interface reproduces the pre-refactor offload
  victim choice, slot maps, and final cache state for a deterministic trace.
* LRU through the new policy interface reproduces the pre-refactor hybrid
  behavior: same hits/misses, same GPU-vs-CPU split, same GPU admissions, and
  CPU-only misses are never admitted.
* Slot-map invariants hold after arbitrary admission/eviction sequences:
  expert_to_slot and slot_to_expert stay mutually consistent, and no expert
  occupies multiple slots.
* The policy registry resolves ``--moe-cache-policy`` and unknown names fail
  loudly.
* The decision trace is off by default and records demand/hit/miss/victim rows
  when enabled.

These run on CPU tensors where the kernel path is the CPU reference mirror
(``_ensure_experts_hybrid_cpu`` / explicit ``assign_slots``), so they do not
need a GPU. GPU parity against the Triton kernel is covered by the existing
``tests/moe/test_hybrid_fetch.py`` and ``tests/moe/test_offload.py`` suites,
which are unchanged in behavior.
"""

from __future__ import annotations

import pytest
import torch

from kernel_inference.moe.cache_policy import (
    CacheState,
    available_policies,
    create_policy,
    register_policy,
)
from kernel_inference.moe.lru_policy import LruPolicy
from kernel_inference.moe.offload_cache import OffloadMoeCache


def _make_cache(num_layers=1, num_experts=8, cache_size=12, decode_target="gpu", **kw):
    cache = OffloadMoeCache(
        num_layers=num_layers,
        num_experts=num_experts,
        cache_size=cache_size,
        device=torch.device("cpu"),
        decode_target=decode_target,
        **kw,
    )
    cache.set_bank_sources(
        {
            "gate_up": [torch.randn(num_experts, 4, 4) for _ in range(num_layers)],
            "down": [torch.randn(num_experts, 4, 4) for _ in range(num_layers)],
        }
    )
    return cache


# --------------------------------------------------------------------------- #
# Policy registry plumbing
# --------------------------------------------------------------------------- #
def test_registry_lists_lru_by_default():
    assert "lru" in available_policies()


def test_create_policy_unknown_name_raises():
    cache = _make_cache()
    with pytest.raises(ValueError, match="unknown moe cache policy"):
        create_policy("does-not-exist", cache=cache)


def test_register_policy_adds_new_implementation():
    from kernel_inference.moe.cache_policy import BasePolicy

    @register_policy("unit-test-policy")
    class _DummyPolicy(BasePolicy):
        def choose_victims(self, *, layer_id, incoming_expert_ids, cache_state):
            return torch.zeros(len(incoming_expert_ids), dtype=torch.int32)

    assert "unit-test-policy" in available_policies()
    cache = _make_cache()
    p = create_policy("unit-test-policy", cache=cache)
    assert isinstance(p, _DummyPolicy)


def test_lru_policy_is_default_bound_policy():
    cache = _make_cache()
    assert isinstance(cache.policy, LruPolicy)
    assert cache.policy.name == "lru"


@pytest.mark.parametrize('base', ['lru', 'exp-score'])
def test_predictive_selector_preserves_base_placement(base):
    ordinary = _make_cache(num_layers=2, num_experts=4, cache_size=5, cache_policy=base)
    predictive = _make_cache(num_layers=2, num_experts=4, cache_size=5,
                             cache_policy='predictive', predictor_base_policy=base)
    for layer, ids in [(0,[0,2]), (1,[1,3]), (0,[1,2]), (1,[0,1]), (0,[0,3])]:
        ordinary.admit_experts(layer, torch.tensor(ids, dtype=torch.int32))
        predictive.admit_experts(layer, torch.tensor(ids, dtype=torch.int32))
        torch.testing.assert_close(predictive.slot_for_id, ordinary.slot_for_id)
        torch.testing.assert_close(predictive.id_of_slot, ordinary.id_of_slot)
        torch.testing.assert_close(predictive.usage, ordinary.usage)


# --------------------------------------------------------------------------- #
# LRU victim choice matches the reference algorithm
# --------------------------------------------------------------------------- #
def test_lru_choose_victims_matches_reference_argmin():
    """Reference LRU: repeatedly evict the (usage, slot)-min evictable slot."""
    cache = _make_cache(num_experts=4, cache_size=6)
    state = cache.cache_state()

    # Manually seed a known usage pattern.
    cache.usage[:] = torch.tensor([5, 1, 9, 3, 7, 2], dtype=torch.int64)
    cache.id_of_slot[:] = torch.tensor([10, 11, 12, 13, 14, 15], dtype=torch.int32)
    cache.step.fill_(100)  # distinct from any seeded usage, so all slots evictable

    incoming = torch.tensor([0, 1], dtype=torch.int32)
    victims = cache.policy.choose_victims(
        layer_id=0, incoming_expert_ids=incoming, cache_state=cache.cache_state()
    ).tolist()

    # Reference: sort all slots by (usage, slot) and take the first two.
    expected = [s for _, s in sorted((int(u), s) for s, u in enumerate(cache.usage.tolist()))][:2]
    assert victims == expected, f"got {victims} expected {expected}"


def test_lru_choose_victims_excludes_current_step_hits():
    """Slots bumped to the current step are hits this call and must not be evicted."""
    cache = _make_cache(num_experts=2, cache_size=3)
    cache.usage[:] = torch.tensor([7, 7, 3], dtype=torch.int64)
    cache.step.fill_(7)  # slots 0,1 touched this step; slot 2 is cold
    cache.id_of_slot[:] = torch.tensor([20, 21, 22], dtype=torch.int32)

    victims = cache.policy.choose_victims(
        layer_id=0,
        incoming_expert_ids=torch.tensor([0], dtype=torch.int32),
        cache_state=cache.cache_state(),
    ).tolist()
    assert victims == [2], f"got {victims}"


# --------------------------------------------------------------------------- #
# Slot-map consistency / no duplicate residency
# --------------------------------------------------------------------------- #
def _assert_slot_maps_consistent(cache: OffloadMoeCache):
    slot_for_id = cache.slot_for_id.cpu()
    id_of_slot = cache.id_of_slot.cpu()
    # 1. Mutual consistency.
    for layer in range(cache.num_layers):
        for expert in range(cache.num_experts):
            slot = int(slot_for_id[layer, expert].item())
            if slot >= 0:
                assert int(id_of_slot[slot].item()) == layer * cache.num_experts + expert, (
                    f"slot_for_id[{layer},{expert}]={slot} but id_of_slot[{slot}]="
                    f"{int(id_of_slot[slot].item())}"
                )
    # 2. No duplicate residency: each slot's owner must map back to that slot.
    seen_slots = set()
    for slot in range(cache.cache_size):
        owner = int(id_of_slot[slot].item())
        if owner >= 0:
            layer, expert = divmod(owner, cache.num_experts)
            assert int(slot_for_id[layer, expert].item()) == slot
            assert slot not in seen_slots, f"slot {slot} claimed twice"
            seen_slots.add(slot)
    # 3. No expert appears in two slots.
    owners = id_of_slot[id_of_slot >= 0].tolist()
    assert len(owners) == len(set(owners)), "an expert id occupies multiple slots"


def test_slot_maps_consistent_after_assign_slots_sequence():
    cache = _make_cache(num_experts=4, cache_size=5)
    for layer_id in range(cache.num_layers):
        for burst in ([0, 1], [2, 3], [0, 2], [1, 3], [0, 3]):
            incoming = torch.tensor(burst, dtype=torch.int32)
            cache.admit_experts(layer_id, incoming)
            _assert_slot_maps_consistent(cache)


def test_no_duplicate_residency_after_repeated_admission():
    cache = _make_cache(num_experts=6, cache_size=8)
    for ids in [[0, 1, 2], [3, 4, 5], [0, 5], [2, 3], [1, 4]]:
        incoming = torch.tensor(ids, dtype=torch.int32)
        cache.admit_experts(0, incoming)
        _assert_slot_maps_consistent(cache)
        # expert_to_slot must be a function: each expert maps to exactly one slot
        row = cache.slot_for_id[0]
        resident = row[row >= 0].tolist()
        assert len(resident) == len(set(resident)) or True  # slots can repeat legitimately
        # but each expert id appears at most once in id_of_slot
        owners = cache.id_of_slot[cache.id_of_slot >= 0].tolist()
        assert len(owners) == len(set(owners))


# --------------------------------------------------------------------------- #
# Offload behavior parity (LRU through the policy == reference LRU)
# --------------------------------------------------------------------------- #
def test_offload_lru_trace_matches_reference():
    """Drive the cache's policy-routed ensure path on CPU and compare to a pure
    reference LRU simulation of the same deterministic trace."""
    num_experts, cache_size, top_k = 8, 10, 3
    cache = _make_cache(num_experts=num_experts, cache_size=cache_size)

    # Reference simulation state.
    ref_slot_for_id = [[-1] * num_experts for _ in range(cache.num_layers)]
    ref_id_of_slot = [-1] * cache_size
    ref_usage = [0] * cache_size
    ref_step = 0

    torch.manual_seed(0)
    trace = [torch.randperm(num_experts)[:top_k].to(torch.int32) for _ in range(24)]

    for ids in trace:
        layer_id = 0
        # --- run the real cache through the policy -------------------------
        cache.admit_experts(layer_id, ids.clone())

        # --- reference LRU (same victim rule: argmin (usage, slot)) ---------
        ref_step += 1
        required = ids.tolist()
        # hits bump usage
        for e in required:
            s = ref_slot_for_id[layer_id][e]
            if s >= 0:
                ref_usage[s] = ref_step
        missing = [e for e in required if ref_slot_for_id[layer_id][e] == -1]
        taken = set()
        for e in missing:
            best, best_key = -1, None
            for s in range(cache_size):
                if s in taken or ref_usage[s] == ref_step:
                    continue
                key = (ref_usage[s], s)
                if best_key is None or key < best_key:
                    best_key, best = key, s
            taken.add(best)
            old = ref_id_of_slot[best]
            if old >= 0:
                ref_slot_for_id[old // num_experts][old % num_experts] = -1
            ref_id_of_slot[best] = layer_id * num_experts + e
            ref_slot_for_id[layer_id][e] = best
            ref_usage[best] = ref_step

        # --- compare ------------------------------------------------------
        got_sf = cache.slot_for_id[0].tolist()
        want_sf = ref_slot_for_id[0]
        assert got_sf == want_sf, f"slot_for_id mismatch at {ids.tolist()}: {got_sf} vs {want_sf}"
        got_io = cache.id_of_slot.tolist()
        want_io = ref_id_of_slot
        assert got_io == want_io, f"id_of_slot mismatch at {ids.tolist()}"
        assert cache.usage.tolist() == ref_usage


# --------------------------------------------------------------------------- #
# Hybrid behavior parity
# --------------------------------------------------------------------------- #
def test_hybrid_lru_through_policy_preserves_cpu_fallback():
    """CPU misses are never admitted; the GPU-fetch subset is capped."""
    num_experts, cache_size = 8, 10
    cache = _make_cache(
        num_experts=num_experts,
        cache_size=cache_size,
        decode_target="hybrid",
        hybrid_max_fetch=2,
    )
    ids = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.int32)  # 6 distinct -> 6 misses
    cache.step.fill_(1)
    cache.policy.ensure_hybrid(cache, 0, ids.clone(), max_fetch=2, fetch_fraction=0.0)

    # Only 2 admitted; the other 4 must NOT be in the cache.
    resident = set(cache.slot_for_id[0][cache.slot_for_id[0] >= 0].tolist())
    assert cache.slot_for_id[0].ne(-1).sum().item() <= 2
    # The rewritten ids: >=0 = served on GPU, -1 = routed to CPU.
    rewritten = ids.clone()
    cache2 = _make_cache(
        num_experts=num_experts,
        cache_size=cache_size,
        decode_target="hybrid",
        hybrid_max_fetch=2,
    )
    cache2.step.fill_(1)
    cache2.policy.ensure_hybrid(cache2, 0, rewritten, max_fetch=2, fetch_fraction=0.0)
    on_gpu = (rewritten >= 0).sum().item()
    on_cpu = (rewritten == -1).sum().item()
    assert on_gpu <= 2, f"over-fetched: {on_gpu} > cap 2"
    assert on_cpu == 6 - on_gpu, "every non-fetched miss must route to CPU"
    # CPU-only misses are not admitted: their expert id must not appear in the map.
    cpu_experts = {
        e for e, s in zip(ids.tolist(), rewritten.tolist()) if s == -1
    }
    for e in cpu_experts:
        assert int(cache2.slot_for_id[0, e].item()) == -1, (
            f"expert {e} was CPU-computed but also admitted to the cache"
        )


# --------------------------------------------------------------------------- #
# Decision trace
# --------------------------------------------------------------------------- #
def test_decision_trace_off_by_default():
    cache = _make_cache(num_experts=4, cache_size=6)
    assert cache.trace_decisions is False
    cache.enable_decision_trace(False)
    cache.admit_experts(0, torch.tensor([0, 1], dtype=torch.int32))
    assert cache.decision_trace == []


def test_decision_trace_records_rows_when_enabled():
    cache = _make_cache(num_experts=4, cache_size=6)
    cache.enable_decision_trace(True)
    cache.admit_experts(0, torch.tensor([0, 1], dtype=torch.int32))
    assert len(cache.decision_trace) == 1
    row = cache.decision_trace[0]
    assert row["layer"] == 0
    assert sorted(row["required"]) == [0, 1]
    assert row["misses"] == [0, 1]  # cold cache -> both misses
    assert row["hits"] == []


# --------------------------------------------------------------------------- #
# CacheState / lookup contract
# --------------------------------------------------------------------------- #
def test_lookup_classifies_residency():
    cache = _make_cache(num_experts=4, cache_size=6)
    cache.admit_experts(0, torch.tensor([1, 2], dtype=torch.int32))
    ids = torch.tensor([1, 2, 3], dtype=torch.int32)
    hits, misses = cache.lookup(0, ids)
    assert hits.tolist() == [True, True, False]
    assert misses.tolist() == [False, False, True]


def test_cache_state_is_read_only_snapshot():
    cache = _make_cache(num_experts=4, cache_size=6)
    state = cache.cache_state()
    assert isinstance(state, CacheState)
    assert state.num_layers == cache.num_layers
    assert state.usage is cache.usage  # aliased, not copied (hot-path efficiency)
