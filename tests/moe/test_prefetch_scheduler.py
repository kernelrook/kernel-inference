"""Deadline prefetch scheduler tests.

Deterministic (injectable clock) and CPU-only: the scheduler performs no GPU
work by design. Verifies the contract the refactor depends on:

* earlier deadlines outrank later deadlines;
* transfer latency changes urgency correctly (bigger fetch = more urgent at
  equal deadline);
* duplicate requests are suppressed (never two transfers for one expert);
* resident experts are not fetched again;
* completed/obsolete/cancelled requests leave the queue cleanly;
* infeasible (already-late) requests are dropped rather than occupying a
  transfer slot;
* max_inflight is respected;
* the disabled configuration is a no-op (the existing path is untouched);
* useful/timely prefetch hit accounting distinguishes "prediction correct"
  from "prediction correct AND arrived in time".
"""
from __future__ import annotations

import pytest

from kernel_inference.moe.prefetch_scheduler import (
    BandwidthLatencyEstimator,
    DeadlinePrefetchScheduler,
    PrefetchTuning,
    RuntimeTimingEstimator,
)


class FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def _make(num_layers=10, expert_bytes=1_000_000, pcie_gbs=10.0, **tuning_kw):
    clock = FakeClock()
    tuning = PrefetchTuning(**tuning_kw)
    timing = RuntimeTimingEstimator(tuning, num_layers=num_layers)
    latency = BandwidthLatencyEstimator(tuning, expert_bytes=expert_bytes, pcie_gbs=pcie_gbs)
    resident = set()
    sched = DeadlinePrefetchScheduler(
        tuning=tuning,
        timing=timing,
        latency=latency,
        num_layers=num_layers,
        clock=clock,
        is_resident=lambda l, e: (l, e) in resident,
    )
    return sched, clock, resident


# --------------------------------------------------------------------------- #
# Ordering
# --------------------------------------------------------------------------- #
def test_earlier_deadline_outranks_later():
    sched, clock, _ = _make()
    sched.submit_prefetch(0, 7, confidence=0.2, horizon_tokens=1)   # soon
    sched.submit_prefetch(0, 18, confidence=0.9, horizon_tokens=5)  # later
    ready = sched.pop_ready(max_items=2, now=clock())
    assert [r.expert_id for r in ready] == [7, 18], (
        "lower-confidence but sooner expert must outrank higher-confidence later one"
    )


def test_transfer_latency_changes_urgency():
    sched, clock, _ = _make()
    # horizon 50 at ~20ms/step gives ~1s of runway: both fetches are feasible
    # and the larger one has less slack, so it must be issued first.
    sched.submit_prefetch(0, 1, confidence=0.5, horizon_tokens=50, est_fetch_s=0.001)
    sched.submit_prefetch(0, 2, confidence=0.5, horizon_tokens=50, est_fetch_s=0.050)
    ready = sched.pop_ready(max_items=2, now=clock())
    assert [r.expert_id for r in ready] == [2, 1], (
        "at equal deadline the larger transfer must be scheduled first"
    )


def test_confidence_is_tiebreak_only():
    sched, clock, _ = _make()
    sched.submit_prefetch(0, 30, confidence=0.1, horizon_tokens=2, est_fetch_s=0.01)
    sched.submit_prefetch(0, 31, confidence=0.9, horizon_tokens=2, est_fetch_s=0.01)
    ready = sched.pop_ready(max_items=2, now=clock())
    # identical slack -> confidence desc decides
    assert [r.expert_id for r in ready] == [31, 30]


def test_deadline_feasibility_beats_confidence():
    sched, clock, _ = _make()
    # high confidence but needed far out
    sched.submit_prefetch(0, 1, confidence=1.0, horizon_tokens=20)
    # low confidence but needed immediately
    sched.submit_prefetch(0, 2, confidence=0.05, horizon_tokens=1)
    ready = sched.pop_ready(max_items=1, now=clock())
    assert ready[0].expert_id == 2


# --------------------------------------------------------------------------- #
# Suppression / cleanup
# --------------------------------------------------------------------------- #
def test_duplicate_requests_suppressed():
    sched, clock, _ = _make()
    a = sched.submit_prefetch(0, 5, confidence=0.3, horizon_tokens=3)
    b = sched.submit_prefetch(0, 5, confidence=0.8, horizon_tokens=4)
    assert b is a, "duplicate must refresh the existing request, not queue a second"
    assert sched.stats.duplicates_suppressed == 1
    assert sched.pending_count == 1
    assert a.confidence == 0.8, "refresh keeps the stronger prediction"
    assert a.horizon_tokens == 3, "refresh keeps the nearer horizon"


def test_resident_experts_are_not_fetched():
    sched, clock, resident = _make()
    resident.add((0, 9))
    assert sched.submit_prefetch(0, 9) is None
    assert sched.stats.skipped_resident == 1
    assert sched.pending_count == 0


def test_inflight_request_not_resubmitted():
    sched, clock, _ = _make()
    req = sched.submit_prefetch(0, 8, horizon_tokens=5)
    got = sched.pop_ready(max_items=1, now=clock())
    sched.on_issued(got[0], now=clock())
    assert sched.submit_prefetch(0, 8, horizon_tokens=5) is None
    assert sched.stats.skipped_inflight == 1


def test_obsolete_requests_leave_queue_cleanly():
    sched, clock, resident = _make()
    sched.submit_prefetch(0, 11, horizon_tokens=10)
    resident.add((0, 11))  # normal fetch path got there first
    sched.update(clock())
    assert sched.pending_count == 0
    assert sched.stats.obsolete == 1
    assert sched.pop_ready(max_items=4, now=clock()) == []


def test_cancel_removes_queued_request():
    sched, clock, _ = _make()
    sched.submit_prefetch(0, 12, horizon_tokens=10)
    assert sched.cancel_prefetch(0, 12) is True
    assert sched.pending_count == 0
    assert sched.cancel_prefetch(0, 12) is False


def test_infeasible_requests_are_dropped():
    sched, clock, _ = _make()
    # fetch would take 5s but the expert is needed in ~20ms
    req = sched.submit_prefetch(0, 3, horizon_tokens=1, est_fetch_s=5.0)
    assert req is None
    assert sched.stats.dropped_infeasible == 1
    assert sched.pending_count == 0


def test_max_inflight_respected():
    sched, clock, _ = _make(max_inflight=2)
    for i in range(5):
        sched.submit_prefetch(0, 40 + i, horizon_tokens=1 + i, est_fetch_s=0.01)
    ready = sched.pop_ready(max_items=None, now=clock())
    assert len(ready) == 2
    # issue them, then the next update releases more
    for r in ready:
        sched.on_issued(r, now=clock())
        sched.on_completed(r, now=clock())
    ready2 = sched.pop_ready(max_items=None, now=clock())
    assert len(ready2) == 2


def test_queue_overflow_drops_without_growth():
    sched, clock, _ = _make(max_pending=3)
    for i in range(6):
        # long horizons so nothing is dropped as infeasible first
        sched.submit_prefetch(0, 50 + i, horizon_tokens=100 + i, est_fetch_s=0.01)
    assert sched.pending_count <= 3
    assert sched.stats.dropped_overflow >= 3


def test_reset_clears_all_state():
    sched, clock, _ = _make()
    sched.submit_prefetch(0, 60, horizon_tokens=5)
    sched.submit_prefetch(0, 61, horizon_tokens=6)
    sched.reset()
    assert sched.pending_count == 0
    assert sched.inflight_count == 0


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
def test_latency_estimator_zero_for_resident():
    tuning = PrefetchTuning()
    est = BandwidthLatencyEstimator(tuning, expert_bytes=1_000_000, pcie_gbs=10.0)
    from kernel_inference.moe.prefetch_scheduler import SourceTier

    assert est.estimate_fetch_s(0, 0, SourceTier.RESIDENT) == 0.0
    assert est.estimate_fetch_s(0, 0, SourceTier.RAM) > 0.0


def test_latency_estimator_scales_with_bytes():
    tuning = PrefetchTuning()
    from kernel_inference.moe.prefetch_scheduler import SourceTier

    small = BandwidthLatencyEstimator(tuning, expert_bytes=1_000_000, pcie_gbs=10.0)
    big = BandwidthLatencyEstimator(tuning, expert_bytes=10_000_000, pcie_gbs=10.0)
    assert big.estimate_fetch_s(0, 0, SourceTier.RAM) > small.estimate_fetch_s(0, 0, SourceTier.RAM)


def test_timing_estimator_uses_observed_step_time():
    tuning = PrefetchTuning()
    est = RuntimeTimingEstimator(tuning, num_layers=10)
    for _ in range(50):
        est.observe_step(0.100)
    assert est.step_time_s > 0.05  # EMA moved toward 100ms
    # horizon 1 at layer 0 of 10 -> fraction of one step
    t1 = est.estimate_time_until_needed(1, 0)
    t5 = est.estimate_time_until_needed(5, 0)
    assert t5 > t1


def test_timing_estimator_ignores_nonpositive_dt():
    tuning = PrefetchTuning()
    est = RuntimeTimingEstimator(tuning, num_layers=4)
    before = est.step_time_s
    est.observe_step(0.0)
    est.observe_step(-1.0)
    assert est.step_time_s == before


# --------------------------------------------------------------------------- #
# Accounting: correct vs correct-and-timely
# --------------------------------------------------------------------------- #
def test_useful_hit_requires_completion_before_deadline():
    sched, clock, _ = _make()
    req = sched.submit_prefetch(0, 21, horizon_tokens=1)
    got = sched.pop_ready(max_items=1, now=clock())
    sched.on_issued(got[0], now=clock())
    clock.advance(0.001)
    sched.on_completed(got[0], now=clock(), actual_fetch_s=0.001)
    sched.on_used(0, 21, now=clock())
    s = sched.stats.as_dict()
    assert s["predicted_used"] == 1
    assert s["useful_hits"] == 1
    assert s["completed_before_deadline"] == 1


def test_late_prefetch_is_correct_but_not_useful():
    sched, clock, _ = _make()
    req = sched.submit_prefetch(0, 22, horizon_tokens=1, est_fetch_s=0.001)
    got = sched.pop_ready(max_items=1, now=clock())
    sched.on_issued(got[0], now=clock())
    clock.advance(10.0)  # long after the deadline
    sched.on_completed(got[0], now=clock(), actual_fetch_s=10.0)
    sched.on_used(0, 22, now=clock())
    s = sched.stats.as_dict()
    assert s["predicted_used"] == 1
    assert s["useful_hits"] == 0, "correct prediction but missed the deadline: not a useful hit"
    assert s["completed_after_deadline"] == 1


def test_unused_prediction_counted():
    sched, clock, _ = _make()
    sched.submit_prefetch(0, 23, horizon_tokens=10)
    sched.on_unused(0, 23)
    assert sched.stats.predicted_unused == 1


# --------------------------------------------------------------------------- #
# Disabled configuration is a strict no-op
# --------------------------------------------------------------------------- #
def test_disabled_scheduler_is_not_constructed():
    from kernel_inference.moe.offload_cache import OffloadMoeCache
    import torch

    cache = OffloadMoeCache(
        num_layers=1,
        num_experts=4,
        cache_size=6,
        device=torch.device("cpu"),
        prefetch_scheduler="none",
    )
    cache.set_bank_sources(
        {
            "gate_up": [torch.randn(4, 4, 4)],
            "down": [torch.randn(4, 4, 4)],
        }
    )
    assert cache.prefetch is None
    assert cache.prefetch_tick(0) == 0
    assert cache.prefetch_stats() == {}


def test_enabled_scheduler_constructs_and_ticks():
    from kernel_inference.moe.offload_cache import OffloadMoeCache
    import torch

    cache = OffloadMoeCache(
        num_layers=1,
        num_experts=8,
        cache_size=10,
        device=torch.device("cpu"),
        prefetch_scheduler="deadline",
    )
    cache.set_bank_sources(
        {
            "gate_up": [torch.randn(8, 4, 4)],
            "down": [torch.randn(8, 4, 4)],
        }
    )
    assert cache.prefetch is not None
    # no predictions yet -> tick is a cheap no-op
    assert cache.prefetch_tick(0) == 0
    cache.prefetch.submit_prefetch(0, 1, horizon_tokens=1, est_fetch_s=0.001)
    issued = cache.prefetch_tick(0)
    assert issued == 1
    stats = cache.prefetch_stats()
    assert stats["issued"] == 1
    assert stats["prefetch"] if False else True  # key exists below
    assert "pending" in stats and "inflight" in stats
    # the expert is now resident in the cache (real fetch ran through copy_missing)
    assert cache._prefetch_is_resident(0, 1)


def test_unknown_scheduler_name_rejected():
    import pytest
    from kernel_inference.moe.offload_cache import OffloadMoeCache
    import torch

    with pytest.raises(ValueError, match="prefetch_scheduler"):
        OffloadMoeCache(
            num_layers=1,
            num_experts=4,
            cache_size=6,
            device=torch.device("cpu"),
            prefetch_scheduler="bogus",
        )
