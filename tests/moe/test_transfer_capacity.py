"""Adaptive transfer-capacity model tests (joint scheduler).

Covers:
* capacity EMA tracks measured effective bytes/ms (not the theoretical prior);
* experts/ms derived from expert bytes;
* queue-depth contention pricing (shared transfer capacity before each deadline);
* feasibility decision uses the contention-aware estimate (a fetch that cannot
  complete before use is dropped, not issued);
* re-pricing at issue time when the transfer queue gets busy;
* deferred real-transfer measurement wiring through OffloadMoeCache.
"""
from __future__ import annotations

import pytest

from kernel_inference.moe.prefetch_scheduler import (
    BandwidthLatencyEstimator,
    DeadlinePrefetchScheduler,
    PrefetchTuning,
    SourceTier,
    TransferCapacityModel,
)


class FakeClock:
    def __init__(self, t: float = 100.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


# --------------------------------------------------------------------------- #
# TransferCapacityModel: measurement + EMA
# --------------------------------------------------------------------------- #
def test_capacity_ema_tracks_measured_rate():
    cap = TransferCapacityModel(PrefetchTuning(), expert_bytes=1000, seed_gbs=1.0)
    assert cap.bytes_per_s == pytest.approx(1e9)  # seeded prior
    # measure 2 GB in 1 s -> effective 2 GB/s
    cap.record_transfer(2_000_000_000, 1.0)
    assert cap._samples == 1
    # EMA moved from 1e9 toward 2e9 with alpha=0.2
    assert 1e9 < cap.bytes_per_s < 2e9
    assert cap.bytes_per_ms == pytest.approx(cap.bytes_per_s / 1e3)


def test_capacity_ema_converges_to_measured_rate():
    tuning = PrefetchTuning(capacity_ema_alpha=0.5)
    cap = TransferCapacityModel(tuning, expert_bytes=1000, seed_gbs=1.0)
    for _ in range(40):
        cap.record_transfer(3_000_000_000, 1.0)  # 3 GB/s measured
    assert cap.bytes_per_s == pytest.approx(3e9, rel=0.01)


def test_capacity_experts_per_ms():
    cap = TransferCapacityModel(PrefetchTuning(), expert_bytes=2_000_000, seed_gbs=2.0)
    # 2 GB/s = 2e9 B/s / 2e6 B = 1000 experts/s = 1 expert/ms
    assert cap.experts_per_s == pytest.approx(1000.0)
    assert cap.experts_per_ms == pytest.approx(1.0)


def test_capacity_ignores_degenerate_observations():
    cap = TransferCapacityModel(PrefetchTuning(), expert_bytes=1000, seed_gbs=1.0)
    cap.record_transfer(0, 1.0)
    cap.record_transfer(100, 0.0)
    cap.record_transfer(-5, 1.0)
    assert cap._samples == 0
    assert cap.bytes_per_s == pytest.approx(1e9)


def test_capacity_snapshot_reports_measurement_state():
    cap = TransferCapacityModel(PrefetchTuning(), expert_bytes=1000, seed_gbs=1.0)
    assert cap.snapshot()["measured"] is False
    cap.record_transfer(2_000_000_000, 1.0)
    snap = cap.snapshot()
    assert snap["measured"] is True
    assert snap["samples"] == 1
    assert "bytes_per_ms" in snap and "experts_per_ms" in snap


# --------------------------------------------------------------------------- #
# Contention: shared transfer capacity
# --------------------------------------------------------------------------- #
def test_queue_depth_increases_estimate():
    cap = TransferCapacityModel(PrefetchTuning(), expert_bytes=1_000_000, seed_gbs=1.0)
    idle = cap.estimate_fetch_s(1_000_000, queue_depth=0)
    busy = cap.estimate_fetch_s(1_000_000, queue_depth=2)
    assert busy > idle
    mult = 1.0 + PrefetchTuning().contention_alpha * 2
    assert busy == pytest.approx(idle * mult)


def test_contention_multiplier_is_clamped():
    cap = TransferCapacityModel(PrefetchTuning(), expert_bytes=1000, seed_gbs=1.0)
    assert cap.contention_multiplier(0) == pytest.approx(1.0)
    huge = cap.contention_multiplier(10_000)
    assert huge == pytest.approx(PrefetchTuning().contention_max_mult)


def test_observed_contention_tracked_from_measurements():
    cap = TransferCapacityModel(PrefetchTuning(capacity_ema_alpha=0.5), expert_bytes=1000, seed_gbs=1.0)
    cap.record_transfer(2_000_000_000, 1.0, queued_inflight=0)  # 2 GB/s, solo
    cap.record_transfer(1_000_000_000, 1.0, queued_inflight=3)  # 1 GB/s, contended
    snap = cap.snapshot()
    assert snap["observed_contention_mult"] is not None
    assert snap["observed_contention_mult"] > 1.0


def test_bandwidth_estimator_prices_contention():
    tuning = PrefetchTuning()
    est = BandwidthLatencyEstimator(tuning, expert_bytes=1_000_000, pcie_gbs=1.0)
    idle = est.estimate_fetch_s(0, 0, SourceTier.RAM, queue_depth=0)
    busy = est.estimate_fetch_s(0, 0, SourceTier.RAM, queue_depth=4)
    assert busy > idle
    assert est.estimate_fetch_s(0, 0, SourceTier.RESIDENT, queue_depth=4) == 0.0


# --------------------------------------------------------------------------- #
# Joint scheduler: capacity priced into the deadline decision
# --------------------------------------------------------------------------- #
def _make(capacity_alpha: float = 0.2, contention_alpha: float = 0.35, **tuning_kw):
    clock = FakeClock()
    tuning = PrefetchTuning(
        capacity_ema_alpha=capacity_alpha,
        contention_alpha=contention_alpha,
        **tuning_kw,
    )
    latency = BandwidthLatencyEstimator(tuning, expert_bytes=1_000_000, pcie_gbs=1.0)
    resident = set()
    sched = DeadlinePrefetchScheduler(
        tuning=tuning,
        latency=latency,
        num_layers=10,
        clock=clock,
        is_resident=lambda l, e: (l, e) in resident,
    )
    return sched, clock, resident


def test_feasible_uses_contention_aware_estimate():
    sched, clock, _ = _make()
    # 1 MB @ 1 GB/s = 1 ms link time; horizon 1 (~20 ms) is comfortably feasible
    req = sched.submit_prefetch(0, 1, horizon_tokens=1)
    assert req is not None
    assert sched.feasible(req, clock()) is True
    # make the estimate huge -> infeasible
    req.est_fetch_s = 10.0
    assert sched.feasible(req, clock()) is False


def test_measured_rate_replaces_theoretical_prior():
    sched, clock, _ = _make(capacity_alpha=0.5)
    # seed 1 GB/s; measure 10 GB/s
    sched.record_transfer(10_000_000_000, 1.0)
    cap = sched.capacity
    assert cap.bytes_per_s > 1e9  # moved off the theoretical prior
    req = sched.submit_prefetch(0, 2, horizon_tokens=1)
    # faster link -> smaller estimate than the seed would have priced
    assert req.est_fetch_s < 1_000_000 / 1e9


def test_issue_time_recheck_drops_when_queue_ate_slack():
    sched, clock, _ = _make(max_inflight=8)
    # Narrow runway: replace the deadline estimator with a fixed short horizon
    # so a contended queue can push the fetch past its deadline.
    class _FixedHorizon:
        def observe_step(self, dt_s):
            pass
        def estimate_time_until_needed(self, horizon_tokens, layer_id):
            return 0.0006  # 0.6 ms runway, always
    sched.timing = _FixedHorizon()
    # simulate a contended queue: several transfers in flight
    for i in range(4):
        r = sched.submit_prefetch(0, 100 + i, horizon_tokens=1, est_fetch_s=0.0001)
        assert r is not None
        sched.on_issued(r, now=clock())
    assert sched.inflight_count == 4
    # modelled estimate at depth 4 (contention-inflated) vs the 0.6 ms runway
    est = sched.latency.estimate_fetch_s(0, 3, SourceTier.RAM, queue_depth=4)
    assert est > 0.0006, f"contention should push {est} past the 0.6 ms runway"
    # submit WITHOUT a locked estimate -> scheduler prices it at current depth
    # and must DROP it as infeasible rather than queue a guaranteed-useless fetch
    req = sched.submit_prefetch(0, 3, horizon_tokens=1)
    assert req is None
    assert sched.stats.dropped_infeasible >= 1


def test_pop_ready_respects_capacity_model_in_ordering():
    sched, clock, _ = _make()
    # equal deadline, different bytes -> the bigger fetch (less slack) first
    sched.submit_prefetch(0, 10, horizon_tokens=5, est_fetch_s=0.001)
    sched.submit_prefetch(0, 11, horizon_tokens=5, est_fetch_s=0.010)
    ready = sched.pop_ready(max_items=2, now=clock())
    assert [r.expert_id for r in ready] == [11, 10]


def test_record_transfer_feeds_scheduler_capacity():
    sched, clock, _ = _make(capacity_alpha=0.5)
    assert sched.capacity._samples == 0
    sched.record_transfer(5_000_000_000, 1.0, queued_inflight=2)
    assert sched.capacity._samples == 1
    snap = sched.capacity.snapshot()
    assert snap["measured"] is True
    assert snap["observed_contention_mult"] is None  # only one class observed


def test_locked_estimates_never_overwritten_by_capacity():
    sched, clock, _ = _make(capacity_alpha=1.0)
    req = sched.submit_prefetch(0, 4, horizon_tokens=50, est_fetch_s=0.05)
    assert req is not None
    assert req.est_fetch_locked is True
    sched.record_transfer(1e12, 1.0)  # wildly different rate
    sched.pop_ready(max_items=1, now=clock())
    assert req.est_fetch_s == pytest.approx(0.05)


# --------------------------------------------------------------------------- #
# OffloadMoeCache wiring
# --------------------------------------------------------------------------- #
def test_cache_disabled_never_builds_capacity():
    import torch
    from kernel_inference.moe.offload_cache import OffloadMoeCache

    cache = OffloadMoeCache(
        num_layers=1, num_experts=4, cache_size=6,
        device=torch.device("cpu"), prefetch_scheduler="none",
    )
    cache.set_bank_sources({"gate_up": [torch.randn(4, 4, 4)], "down": [torch.randn(4, 4, 4)]})
    assert cache.prefetch is None
    assert cache.prefetch_stats() == {}


def test_cache_enabled_wires_capacity_and_expert_bytes():
    import torch
    from kernel_inference.moe.offload_cache import OffloadMoeCache

    cache = OffloadMoeCache(
        num_layers=1, num_experts=8, cache_size=10,
        device=torch.device("cpu"), prefetch_scheduler="deadline",
    )
    cache.set_bank_sources({"gate_up": [torch.randn(8, 4, 4)], "down": [torch.randn(8, 4, 4)]})
    assert cache.prefetch is not None
    cap = cache.prefetch.capacity
    assert cap is not None
    # real per-expert bytes from the bank geometry (4x4 floats per bank x2)
    assert cache.prefetch_expert_bytes == (4 * 4 * 4) * 2
    assert cap.expert_bytes == cache.prefetch_expert_bytes
    stats = cache.prefetch_stats()
    assert "capacity" in stats
    assert "bytes_per_ms" in stats["capacity"]


def test_cache_tick_folds_measurements_into_capacity():
    import torch
    from kernel_inference.moe.offload_cache import OffloadMoeCache

    cache = OffloadMoeCache(
        num_layers=1, num_experts=8, cache_size=10,
        device=torch.device("cpu"), prefetch_scheduler="deadline",
    )
    cache.set_bank_sources({"gate_up": [torch.randn(8, 4, 4)], "down": [torch.randn(8, 4, 4)]})
    cap = cache.prefetch.capacity
    before = cap.bytes_per_s
    cache._prefetch_measure(2, 0.0, 1.0)  # 2 experts in 1 s
    cache.prefetch_tick(0)
    assert cap._samples == 1
    assert cap.bytes_per_s != before


@pytest.mark.parametrize("hip", [None, "7.14.60850"])
@pytest.mark.parametrize("capturing,rows", [(False, 2), (False, 0), (True, 2)])
def test_copy_measurement_uses_supported_events(monkeypatch, hip, capturing, rows):
    import torch
    from kernel_inference.moe.offload_cache import OffloadMoeCache

    events = []
    stream = object()

    class Event:
        def __init__(self, enable_timing=False, external=False):
            assert enable_timing
            self.external = external
            self.recorded = False
            events.append(self)

        def record(self, actual_stream):
            if hip and self.external:
                raise RuntimeError("External events are disallowed in rocm")
            assert actual_stream is stream
            self.recorded = True

    monkeypatch.setattr(torch.version, "hip", hip)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: stream)
    cache = OffloadMoeCache.__new__(OffloadMoeCache)
    cache.prefetch = object()
    cache.device = torch.device("cuda")
    cache.num_indices = torch.tensor(rows)
    cache._copy_measurements = []
    measurement = cache._copy_measurement_begin()
    cache._copy_measurement_end(measurement)
    if capturing or not rows:
        assert measurement is None
        assert events == []
        assert cache._copy_measurements == []
    else:
        assert len(events) == 2
        assert all(event.recorded for event in events)
        assert cache._copy_measurements == [(*events, rows)]
