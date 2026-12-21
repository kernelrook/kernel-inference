"""Deadline-aware MoE expert prefetch scheduling.

Sits ABOVE the existing expert-fetch mechanism and BELOW any predictor::

    future predictor / oracle / replay / heuristic
                    |
           DeadlinePrefetchScheduler      <- this module
                    |
        OffloadMoeCache.prefetch_tick()   <- issues real fetches
                    |
      existing fast_index_copy / copy_missing (async H2D)
                    |
        existing hybrid / offload runtime

Responsibility split (deliberate):
* the cache POLICY answers "what should stay resident / who gets evicted";
* the transfer PATH answers "how do bytes reach a GPU slot";
* this SCHEDULER answers "which already-supported fetch should start next,
  and when".

It never owns GPU memory, never performs CUDA copies itself, never decides
eviction, and never contains predictor-specific logic. A SeqMoE predictor, an
oracle, a replayed trace, or a plain heuristic all submit the same
:class:`PrefetchRequest` records.

Units
-----
Time is **seconds** as a float on ``time.monotonic()``, matching
``kernel_inference.server.stats`` (which rates decode throughput over monotonic
seconds) and ``kernel_inference.moe.benchbw`` (which measures transfer bandwidth in
GB/s over wall seconds). No new time representation is introduced.

Priority
--------
Primary signal is deadline slack::

    slack = time_until_needed - estimated_fetch_time

Lower slack = more urgent. Order is:
  1. slack ascending  (feasibility / urgency; already-late sorts first)
  2. confidence descending (expected usefulness, never overrides urgency)
  3. insertion sequence ascending (deterministic tie-break)

All tunable constants live in :class:`PrefetchTuning`, one place.

Adaptive transfer capacity (joint scheduling)
---------------------------------------------
Slack alone ranks requests; it does not say whether a fetch can *actually*
complete before use. For that the scheduler consults
:class:`TransferCapacityModel`, an adaptive model of the SHARED RAM->GPU
transfer capacity:

* real transfer wall time is measured (bytes moved vs observed seconds) on
  every completed fetch and folded into an EMA -- no theoretical PCIe-bandwidth
  assumption; a ``ki bench bw`` profile value is only the seed prior;
* the model reports effective bytes/ms (and experts/ms once expert bytes are
  known), continuously updated;
* fetch estimates carry a queue-depth term: a request competing with
  ``queue_depth`` other transfers is priced ``1 + contention_alpha * queue_depth``
  (clamped) above the link-time estimate, so shared capacity is modelled
  explicitly before each deadline;
* :meth:`DeadlinePrefetchScheduler.feasible` is evaluated with that
  contention-aware estimate at submit time AND again at issue time, so a
  predicted fetch that can no longer complete before use is dropped
  (``dropped_infeasible``) instead of burning a transfer slot.

This is what turns "smallest slack -> highest priority" into a joint
capacity-aware scheduler (SeqMoE-style: shared transfer capacity is priced
into every deadline decision).
"""
from __future__ import annotations

import enum
import heapq
import itertools
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

__all__ = [
    "PrefetchState",
    "SourceTier",
    "PrefetchRequest",
    "PrefetchTuning",
    "TimingEstimator",
    "LatencyEstimator",
    "RuntimeTimingEstimator",
    "TransferCapacityModel",
    "BandwidthLatencyEstimator",
    "DeadlinePrefetchScheduler",
    "PrefetchStats",
]


# --------------------------------------------------------------------------- #
# Tiers and state
# --------------------------------------------------------------------------- #
class SourceTier(str, enum.Enum):
    """Where an expert's bytes currently live (mirrors the host-bank residency
    vocabulary already used by ``host_banks.HostResidency``)."""

    RAM = "ram"  # pinned/locked host bank -> PCIe H2D (the reliable path)
    NVME = "nvme"  # out of scope for scheduling in this task
    RESIDENT = "resident"  # already in the GPU slot cache
    UNKNOWN = "unknown"


class PrefetchState(str, enum.Enum):
    QUEUED = "queued"  # accepted, waiting for the scheduler to pick it
    ISSUED = "issued"  # handed to the transfer path (in flight)
    DONE = "done"  # transfer finished (resident)
    CANCELLED = "cancelled"  # withdrawn before issue
    SKIPPED = "skipped"  # rejected up front (resident / duplicate / impossible)


# --------------------------------------------------------------------------- #
# Request record
# --------------------------------------------------------------------------- #
@dataclass
class PrefetchRequest:
    """One predicted expert need, decoupled from any predictor implementation.

    ``horizon_tokens`` is how many decode tokens from now the expert is expected
    to be routed; ``deadline`` is the absolute monotonic second by which the
    bytes should be resident. The scheduler fills ``est_fetch_s`` / ``deadline``
    from its estimators when the submitter does not supply them, so a predictor
    only needs to express *what* it expects and *how far out*.
    """

    layer_id: int
    expert_id: int
    confidence: float = 1.0
    horizon_tokens: int = 1
    created_at: float = field(default_factory=time.monotonic)
    deadline: float | None = None  # absolute monotonic seconds
    est_fetch_s: float | None = None
    # True when the submitter supplied est_fetch_s explicitly: the capacity
    # model must not overwrite a caller-asserted estimate (it may still be used
    # for scheduling order and feasibility as given).
    est_fetch_locked: bool = False
    source_tier: SourceTier = SourceTier.RAM
    state: PrefetchState = PrefetchState.QUEUED
    # lifecycle bookkeeping (filled by the scheduler / transfer path)
    issued_at: float | None = None
    done_at: float | None = None
    seq: int = 0  # insertion order, deterministic tie-break

    @property
    def key(self) -> tuple[int, int]:
        return (self.layer_id, self.expert_id)

    def slack_at(self, now: float) -> float:
        """Remaining slack in seconds at ``now``:
        (deadline - now) - est_fetch_s.  Negative => already late.
        """
        if self.deadline is None or self.est_fetch_s is None:
            return float("inf")
        return (self.deadline - now) - self.est_fetch_s

    @property
    def slack(self) -> float:
        """Ordering key variant: deadline minus fetch time (a common time
        offset across all requests, so relative ordering is unchanged).
        """
        if self.deadline is None or self.est_fetch_s is None:
            return float("inf")
        return self.deadline - self.est_fetch_s


# --------------------------------------------------------------------------- #
# Tunables -- ONE place, no scattered magic numbers
# --------------------------------------------------------------------------- #
@dataclass
class PrefetchTuning:
    """Centralized knobs for the deadline scheduler.

    Everything that behaves like a threshold lives here so it can be tuned (or
    later surfaced as config) without hunting through the runtime.
    """

    # Reject a prefetch whose deadline cannot be met even with zero queueing:
    # issuing it would occupy a transfer slot for a guaranteed-useless fetch.
    drop_infeasible: bool = True
    # When slack is negative but the bytes could still land before use at some
    # benefit, keep it; only drop when slack < -infeasible_grace_s.
    infeasible_grace_s: float = 0.0
    # Max concurrent prefetch transfers the scheduler will hand to the transfer
    # path. Bounds buffer/stream pressure; 0 disables issuing entirely.
    max_inflight: int = 2
    # Max distinct outstanding requests kept in the queue (guards unbounded
    # predictor spam). Oldest-lowest-priority entries are dropped on overflow.
    max_pending: int = 4096
    # Assumed H2D bandwidth (GB/s) when no benchbw profile is available.
    # SEED PRIOR ONLY: real measurements replace it via the capacity EMA.
    default_pcie_gbs: float = 12.0
    # Fallback per-decode-step wall time (s) before any step has been observed.
    default_step_time_s: float = 0.020
    # EMA smoothing for observed decode step time.
    step_time_ema_alpha: float = 0.2
    # Hard floor on estimated fetch time so slack math stays sane.
    min_fetch_s: float = 1e-5
    # --- adaptive transfer-capacity model -----------------------------
    # EMA smoothing for measured effective transfer rate (bytes/s).
    capacity_ema_alpha: float = 0.2
    # Per-transfer price increase per competing transfer in the queue:
    # est = link_time * (1 + contention_alpha * queue_depth).
    contention_alpha: float = 0.35
    # Ceiling on the queue-depth multiplier (a deep queue cannot make a fetch
    # arbitrarily slow in the estimate; the queue bound max_inflight is the
    # hard limit on real concurrency).
    contention_max_mult: float = 4.0


# --------------------------------------------------------------------------- #
# Estimators (modular; replaceable later)
# --------------------------------------------------------------------------- #
class TimingEstimator(Protocol):
    """Estimated wall time until a predicted expert is actually consumed."""

    def estimate_time_until_needed(self, horizon_tokens: int, layer_id: int) -> float: ...

    def observe_step(self, dt_s: float) -> None: ...


class LatencyEstimator(Protocol):
    """Estimated wall time to move one expert's bytes into a GPU slot."""

    def estimate_fetch_s(
        self, layer_id: int, expert_id: int, tier: SourceTier, queue_depth: int = 0
    ) -> float: ...


class RuntimeTimingEstimator:
    """Deadline estimator driven by observed decode-step wall time.

    A predicted expert with ``horizon_tokens=H`` at layer ``layer_id`` is needed
    after roughly ``H`` decode steps plus that step's share of the layers before
    the MoE layer fires. This is explicitly a *runtime estimate*, not a known
    wall-clock deadline; the class is small so a better model can replace it.
    """

    def __init__(self, tuning: PrefetchTuning, num_layers: int = 1) -> None:
        self.tuning = tuning
        self.num_layers = max(1, num_layers)
        self._step_time_s = tuning.default_step_time_s

    def observe_step(self, dt_s: float) -> None:
        if dt_s <= 0:
            return
        a = self.tuning.step_time_ema_alpha
        self._step_time_s = (1 - a) * self._step_time_s + a * dt_s

    @property
    def step_time_s(self) -> float:
        return self._step_time_s

    def estimate_time_until_needed(self, horizon_tokens: int, layer_id: int) -> float:
        # Whole steps before the one that needs it, plus the fraction of the
        # needing step that elapses before this MoE layer runs.
        whole = max(0, int(horizon_tokens) - 1)
        frac = (int(layer_id) + 1) / self.num_layers
        return (whole + frac) * self._step_time_s


class TransferCapacityModel:
    """Adaptive model of the shared RAM->GPU transfer capacity.

    Measures REAL transfer time instead of assuming theoretical PCIe
    bandwidth: every completed fetch reports ``(bytes_moved, wall_s,
    queued_inflight)`` and the model keeps an EMA of the effective rate. The
    seed prior (``ki bench bw`` profile value or ``default_pcie_gbs``) only
    prices estimates until real observations arrive.

    Exposes effective bytes/ms and experts/ms (once expert bytes are known),
    and prices queue contention explicitly: a fetch competing with
    ``queue_depth`` other transfers costs
    ``link_time * (1 + contention_alpha * queue_depth)`` (clamped to
    ``contention_max_mult``), so "can this fetch complete before use?" is
    answered against SHARED capacity, not an idle link.
    """

    def __init__(
        self,
        tuning: PrefetchTuning,
        expert_bytes: int = 0,
        seed_gbs: float | None = None,
    ) -> None:
        self.tuning = tuning
        self.expert_bytes = int(expert_bytes or 0)
        gbs = seed_gbs if (seed_gbs is not None and seed_gbs > 0) else tuning.default_pcie_gbs
        self.seed_bytes_per_s = float(gbs) * 1e9
        self._ema_bytes_per_s = self.seed_bytes_per_s
        self._samples = 0
        # Split EMAs (single-transfer vs contended observations) to expose the
        # observed contention multiplier; reporting only, never scheduling input.
        self._ema_single_bytes_per_s: float | None = None
        self._ema_busy_bytes_per_s: float | None = None

    def set_expert_bytes(self, expert_bytes: int) -> None:
        self.expert_bytes = int(expert_bytes)

    # -- measurement ---------------------------------------------------
    def record_transfer(
        self, bytes_moved: int, wall_s: float, queued_inflight: int = 0
    ) -> None:
        """Fold one real transfer observation into the EMA.

        ``wall_s`` is the measured wall time of a transfer moving
        ``bytes_moved`` bytes; ``queued_inflight`` is how many other transfers
        were queued/in flight alongside it (contention evidence). Degenerate
        observations (non-positive bytes or time) are ignored.
        """
        if bytes_moved <= 0 or wall_s <= 0:
            return
        rate = float(bytes_moved) / float(wall_s)
        a = self.tuning.capacity_ema_alpha
        self._ema_bytes_per_s = (1.0 - a) * self._ema_bytes_per_s + a * rate
        self._samples += 1
        if queued_inflight > 0:
            if self._ema_busy_bytes_per_s is None:
                self._ema_busy_bytes_per_s = rate
            else:
                self._ema_busy_bytes_per_s = (
                    (1.0 - a) * self._ema_busy_bytes_per_s + a * rate
                )
        else:
            if self._ema_single_bytes_per_s is None:
                self._ema_single_bytes_per_s = rate
            else:
                self._ema_single_bytes_per_s = (
                    (1.0 - a) * self._ema_single_bytes_per_s + a * rate
                )

    # -- estimation ----------------------------------------------------
    @property
    def bytes_per_s(self) -> float:
        """Effective transfer rate (EMA), bytes per second."""
        return self._ema_bytes_per_s

    @property
    def bytes_per_ms(self) -> float:
        return self._ema_bytes_per_s / 1e3

    @property
    def experts_per_s(self) -> float:
        if self.expert_bytes <= 0:
            return 0.0
        return self._ema_bytes_per_s / self.expert_bytes

    @property
    def experts_per_ms(self) -> float:
        return self.experts_per_s / 1e3

    def contention_multiplier(self, queue_depth: int) -> float:
        """Price multiplier for a fetch competing with ``queue_depth`` others."""
        depth = max(0, int(queue_depth))
        mult = 1.0 + self.tuning.contention_alpha * depth
        return min(mult, self.tuning.contention_max_mult)

    def estimate_fetch_s(self, bytes_moved: int, queue_depth: int = 0) -> float:
        """Seconds to move ``bytes_moved`` bytes over the shared link.

        Link time from the measured effective rate, inflated by the transfer
        queue depth (contention). Zero/unknown bytes price at the floor.
        """
        if bytes_moved <= 0:
            return self.tuning.min_fetch_s
        link_s = float(bytes_moved) / self._ema_bytes_per_s
        return max(self.tuning.min_fetch_s, link_s * self.contention_multiplier(queue_depth))

    def snapshot(self) -> dict:
        """Telemetry: effective bytes/ms, experts/ms, EMA state, contention."""
        snap = {
            "seed_gbs": self.seed_bytes_per_s / 1e9,
            "eff_gbs": self._ema_bytes_per_s / 1e9,
            "bytes_per_ms": self.bytes_per_ms,
            "experts_per_s": self.experts_per_s,
            "experts_per_ms": self.experts_per_ms,
            "expert_bytes": self.expert_bytes,
            "samples": self._samples,
            "measured": self._samples > 0,
        }
        if self._ema_single_bytes_per_s and self._ema_busy_bytes_per_s:
            snap["observed_contention_mult"] = (
                self._ema_single_bytes_per_s / self._ema_busy_bytes_per_s
            )
        else:
            snap["observed_contention_mult"] = None
        return snap


class BandwidthLatencyEstimator:
    """Transfer-latency estimator over :class:`TransferCapacityModel`.

    Focuses on the reliable RAM -> GPU path. The capacity model is seeded from
    the benched PCIe gather bandwidth (``ki bench bw`` profile) when available,
    else ``PrefetchTuning.default_pcie_gbs``; real transfer measurements then
    replace the seed continuously (EMA). NVMe is deliberately not modelled (out
    of scope); those requests are reported as unknown-tier and use the same RAM
    estimate so nothing silently pretends to be accurate.

    ``est_fetch_s`` prices the request against the SHARED capacity: pass the
    number of competing transfers as ``queue_depth``.
    """

    def __init__(
        self,
        tuning: PrefetchTuning,
        expert_bytes: int | None = None,
        pcie_gbs: float | None = None,
    ) -> None:
        self.tuning = tuning
        self.capacity = TransferCapacityModel(
            tuning, expert_bytes=int(expert_bytes or 0), seed_gbs=pcie_gbs
        )

    @property
    def expert_bytes(self) -> int:
        return self.capacity.expert_bytes

    def set_expert_bytes(self, expert_bytes: int) -> None:
        self.capacity.set_expert_bytes(expert_bytes)

    def estimate_fetch_s(
        self, layer_id: int, expert_id: int, tier: SourceTier, queue_depth: int = 0
    ) -> float:
        if tier is SourceTier.RESIDENT:
            return 0.0
        if self.capacity.expert_bytes <= 0:
            return self.tuning.min_fetch_s
        return self.capacity.estimate_fetch_s(self.capacity.expert_bytes, queue_depth)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
@dataclass
class PrefetchStats:
    """Counters that answer 'was deadline prefetching actually useful?'.

    The key distinction the report cares about:
      * ``predicted_used``  -- the prediction was correct;
      * ``useful_hits``     -- correct AND arrived in time to avoid a stall.
    """

    submitted: int = 0
    issued: int = 0
    skipped_resident: int = 0
    skipped_inflight: int = 0
    duplicates_suppressed: int = 0
    cancelled: int = 0
    dropped_overflow: int = 0
    dropped_infeasible: int = 0
    obsolete: int = 0
    completed_before_deadline: int = 0
    completed_after_deadline: int = 0
    predicted_used: int = 0
    predicted_unused: int = 0
    useful_hits: int = 0  # used AND arrived before its deadline
    est_fetch_s_total: float = 0.0
    actual_fetch_s_total: float = 0.0
    actual_fetch_samples: int = 0
    slack_at_issue_total: float = 0.0

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["est_fetch_s_mean"] = self.est_fetch_s_total / self.issued if self.issued else 0.0
        d["actual_fetch_s_mean"] = (
            self.actual_fetch_s_total / self.actual_fetch_samples
            if self.actual_fetch_samples
            else 0.0
        )
        d["slack_at_issue_mean"] = self.slack_at_issue_total / self.issued if self.issued else 0.0
        d["timely_rate"] = (
            self.useful_hits / self.predicted_used if self.predicted_used else 0.0
        )
        return d


# --------------------------------------------------------------------------- #
# Scheduler
# --------------------------------------------------------------------------- #
class DeadlinePrefetchScheduler:
    """Slack-ordered, capacity-aware prefetch scheduler over the fetch path.

    Narrow interface::

        submit_prefetch(...) -> PrefetchRequest | None
        cancel_prefetch(layer, expert) -> bool
        update(now=None) -> None
        pop_ready(...) -> list[PrefetchRequest]     # called by the transfer path
        on_issued(...) / on_completed(...) / on_used(...)
        record_transfer(bytes, wall_s, queued_inflight)  -> capacity EMA update
        feasible(req, now) -> bool                  # can it complete before use?

    Callers never touch the heap or the key map. The scheduler performs no I/O,
    no CUDA work, and no cache mutation: it only ranks requests and reports
    which are ready to issue. The transfer path decides how bytes move.
    """

    def __init__(
        self,
        *,
        tuning: PrefetchTuning | None = None,
        timing: TimingEstimator | None = None,
        latency: LatencyEstimator | None = None,
        num_layers: int = 1,
        clock: Callable[[], float] = time.monotonic,
        is_resident: Callable[[int, int], bool] | None = None,
    ) -> None:
        self.tuning = tuning or PrefetchTuning()
        self.timing = timing or RuntimeTimingEstimator(self.tuning, num_layers=num_layers)
        self.latency = latency or BandwidthLatencyEstimator(self.tuning)
        self.clock = clock
        self.is_resident = is_resident or (lambda layer, expert: False)
        self.stats = PrefetchStats()
        self._heap: list[tuple[float, float, int, tuple[int, int]]] = []
        self._pending: dict[tuple[int, int], PrefetchRequest] = {}
        self._inflight: dict[tuple[int, int], PrefetchRequest] = {}
        # Completed-but-not-yet-consumed requests, so on_used/on_unused can
        # still attribute them after the transfer path reports completion.
        self._done: dict[tuple[int, int], PrefetchRequest] = {}
        self._seq = itertools.count()
        self.num_layers = num_layers
        # Set whenever the transfer queue changed (issue/completion/measurement):
        # modelled estimates must be re-priced against the new contention before
        # the next ordering/feasibility decision.
        self._contention_dirty = False

    # -- introspection (for tests / debug; not a scheduling API) ------------
    @property
    def pending_count(self) -> int:
        return len(self._pending)

    @property
    def inflight_count(self) -> int:
        return len(self._inflight)

    @property
    def capacity(self) -> TransferCapacityModel | None:
        """The adaptive transfer-capacity model behind the latency estimator,
        when the bound estimator exposes one (``None`` for foreign estimators)."""
        return getattr(self.latency, "capacity", None)

    # -- capacity ----------------------------------------------------------
    def record_transfer(
        self, bytes_moved: int, wall_s: float, queued_inflight: int = 0
    ) -> None:
        """Report one REAL transfer measurement (from the transfer path).

        Feeds the capacity EMA (effective bytes/ms) and marks modelled
        estimates as needing re-pricing against the new shared capacity.
        """
        cap = self.capacity
        if cap is not None:
            cap.record_transfer(bytes_moved, wall_s, queued_inflight=queued_inflight)
            self._contention_dirty = True

    def feasible(self, req: PrefetchRequest, now: float) -> bool:
        """Can this fetch still complete before the expert is needed?

        Uses the contention-aware estimate (shared transfer capacity), i.e.
        ``deadline - now - est_fetch_s >= -infeasible_grace_s``. This is the
        joint-scheduler decision: capacity is priced into the deadline, not
        assumed to be an idle link.
        """
        if req.deadline is None or req.est_fetch_s is None:
            return True
        return req.slack_at(now) >= -self.tuning.infeasible_grace_s

    # -- submit ------------------------------------------------------------
    def submit_prefetch(
        self,
        layer_id: int,
        expert_id: int,
        *,
        confidence: float = 1.0,
        horizon_tokens: int = 1,
        source_tier: SourceTier = SourceTier.RAM,
        deadline: float | None = None,
        est_fetch_s: float | None = None,
    ) -> PrefetchRequest | None:
        """Register a predicted expert need.

        Returns the accepted request, or ``None`` when it was suppressed
        (resident, duplicate, in flight, infeasible, or queue overflow). Suppression
        is counted in :attr:`stats`, never silent.
        """
        now = self.clock()
        self.stats.submitted += 1
        key = (int(layer_id), int(expert_id))

        if self.is_resident(key[0], key[1]):
            self.stats.skipped_resident += 1
            return None
        if key in self._inflight:
            self.stats.skipped_inflight += 1
            return None
        if key in self._pending:
            self.stats.duplicates_suppressed += 1
            # Refresh the stronger of the two predictions rather than queueing
            # a second transfer for the same expert (never duplicate bytes).
            existing = self._pending[key]
            existing.confidence = max(existing.confidence, float(confidence))
            existing.horizon_tokens = min(existing.horizon_tokens, int(horizon_tokens))
            self._recompute(existing, now)
            self._reheap()
            return existing

        if len(self._pending) >= self.tuning.max_pending:
            self.stats.dropped_overflow += 1
            return None

        req = PrefetchRequest(
            layer_id=key[0],
            expert_id=key[1],
            confidence=float(confidence),
            horizon_tokens=max(1, int(horizon_tokens)),
            created_at=now,
            source_tier=source_tier,
            seq=next(self._seq),
        )
        self._recompute(req, now, deadline=deadline, est_fetch_s=est_fetch_s)

        if self.tuning.drop_infeasible and not self.feasible(req, now):
            self.stats.dropped_infeasible += 1
            req.state = PrefetchState.SKIPPED
            return None

        self._pending[key] = req
        heapq.heappush(self._heap, self._heap_key(req))
        return req

    def cancel_prefetch(self, layer_id: int, expert_id: int) -> bool:
        """Withdraw a queued request. In-flight transfers cannot be recalled
        (the transfer path owns them); those are marked for post-hoc accounting."""
        key = (int(layer_id), int(expert_id))
        req = self._pending.pop(key, None)
        if req is not None:
            req.state = PrefetchState.CANCELLED
            self.stats.cancelled += 1
            self._reheap()
            return True
        if key in self._inflight:
            self._inflight[key].state = PrefetchState.CANCELLED
            self.stats.cancelled += 1
            return True
        return False

    # -- maintenance -------------------------------------------------------
    def update(self, now: float | None = None) -> None:
        """Housekeeping: expire obsolete entries and refresh the heap.

        An entry is obsolete when the expert became resident on its own (the
        normal fetch path beat us to it) -- no bytes should move for it.
        """
        t = self.clock() if now is None else now
        stale = [
            key
            for key, req in self._pending.items()
            if self.is_resident(key[0], key[1])
        ]
        for key in stale:
            req = self._pending.pop(key)
            req.state = PrefetchState.SKIPPED
            self.stats.obsolete += 1
        if stale:
            self._reheap()
        # keep the clock referenced so tests can inject one deterministically
        _ = t

    def pop_ready(self, *, max_items: int | None = None, now: float | None = None) -> list[PrefetchRequest]:
        """Hand the most urgent feasible requests to the transfer path.

        Ordered by (slack asc, confidence desc, seq asc). Never exceeds
        ``max_inflight`` concurrently with transfers already in flight, and
        never returns a resident or already-in-flight expert. Before issuing,
        modelled estimates are re-priced against the CURRENT shared transfer
        capacity (queue depth), and a request that can no longer complete
        before use is dropped (``dropped_infeasible``). The transfer path calls
        :meth:`on_issued` for each request it actually starts.
        """
        self.update(now)
        t = self.clock() if now is None else now
        self._refresh_estimates()
        limit = self.tuning.max_inflight if max_items is None else max_items
        room = max(0, limit - len(self._inflight))
        out: list[PrefetchRequest] = []
        while room > 0 and self._heap:
            slack, neg_conf, seq, key = self._heap[0]
            req = self._pending.get(key)
            if req is None or req.seq != seq or req.state is not PrefetchState.QUEUED:
                heapq.heappop(self._heap)  # stale heap entry
                continue
            if self.is_resident(key[0], key[1]):
                heapq.heappop(self._heap)
                self._pending.pop(key, None)
                req.state = PrefetchState.SKIPPED
                self.stats.obsolete += 1
                continue
            if self.tuning.drop_infeasible and not self.feasible(req, t):
                # Capacity-aware re-check at issue time: the fetch can no
                # longer land before use (contended queue ate the slack).
                heapq.heappop(self._heap)
                self._pending.pop(key, None)
                req.state = PrefetchState.SKIPPED
                self.stats.dropped_infeasible += 1
                continue
            heapq.heappop(self._heap)
            self._pending.pop(key, None)
            out.append(req)
            room -= 1
        return out

    def on_issued(self, req: PrefetchRequest, *, now: float | None = None) -> None:
        t = self.clock() if now is None else now
        req.state = PrefetchState.ISSUED
        req.issued_at = t
        self._inflight[req.key] = req
        self._contention_dirty = True
        self.stats.issued += 1
        self.stats.est_fetch_s_total += req.est_fetch_s or 0.0
        self.stats.slack_at_issue_total += req.slack

    def on_completed(
        self,
        req: PrefetchRequest,
        *,
        now: float | None = None,
        actual_fetch_s: float | None = None,
        bytes_moved: int | None = None,
    ) -> None:
        t = self.clock() if now is None else now
        self._inflight.pop(req.key, None)
        self._contention_dirty = True
        if req.state is PrefetchState.CANCELLED:
            return
        req.state = PrefetchState.DONE
        req.done_at = t
        self._done[req.key] = req
        if len(self._done) > self.tuning.max_pending:
            self._done.pop(next(iter(self._done)), None)
        if req.deadline is not None and t <= req.deadline:
            self.stats.completed_before_deadline += 1
        else:
            self.stats.completed_after_deadline += 1
        if actual_fetch_s is not None:
            self.stats.actual_fetch_s_total += actual_fetch_s
            self.stats.actual_fetch_samples += 1
            if bytes_moved:
                self.record_transfer(bytes_moved, actual_fetch_s)

    def on_used(self, layer_id: int, expert_id: int, *, now: float | None = None) -> None:
        """Mark a prefetched expert as actually consumed by the model.

        Distinguishes 'prediction correct' (this call) from 'prediction correct
        AND timely' (this call with completion before the deadline) -- the
        ``useful_hits`` metric.
        """
        key = (int(layer_id), int(expert_id))
        req = (
            self._inflight.pop(key, None)
            or self._done.pop(key, None)
            or self._pending.pop(key, None)
        )
        if req is None:
            return
        self.stats.predicted_used += 1
        if req.state in (PrefetchState.DONE, PrefetchState.ISSUED) and req.deadline is not None:
            done = req.done_at if req.done_at is not None else self.clock()
            if done <= req.deadline:
                self.stats.useful_hits += 1
        if req.state is PrefetchState.QUEUED:
            self._reheap()

    def on_unused(self, layer_id: int, expert_id: int) -> None:
        """The window passed without the expert being consumed."""
        key = (int(layer_id), int(expert_id))
        req = (
            self._inflight.pop(key, None)
            or self._done.pop(key, None)
            or self._pending.pop(key, None)
        )
        if req is not None:
            self.stats.predicted_unused += 1

    def reset(self) -> None:
        """Clear all speculative state (new request / request boundary).

        Guarantees no stale scheduler state leaks between independent requests.
        """
        for req in self._pending.values():
            req.state = PrefetchState.CANCELLED
        for req in self._inflight.values():
            req.state = PrefetchState.CANCELLED
        self._pending.clear()
        self._inflight.clear()
        self._done.clear()
        self._heap.clear()
        self._contention_dirty = False

    # -- internals ---------------------------------------------------------
    def _recompute(
        self,
        req: PrefetchRequest,
        now: float,
        *,
        deadline: float | None = None,
        est_fetch_s: float | None = None,
    ) -> None:
        if est_fetch_s is not None:
            req.est_fetch_s = float(est_fetch_s)
            req.est_fetch_locked = True
        elif not req.est_fetch_locked:
            req.est_fetch_s = self.latency.estimate_fetch_s(
                req.layer_id, req.expert_id, req.source_tier,
                queue_depth=len(self._inflight),
            )
        if deadline is not None:
            req.deadline = float(deadline)
        else:
            need_in = self.timing.estimate_time_until_needed(
                req.horizon_tokens, req.layer_id
            )
            req.deadline = now + need_in

    def _refresh_estimates(self) -> None:
        """Re-price modelled requests against the CURRENT shared transfer
        capacity (queue depth), then re-key the heap. Caller-locked estimates
        (submitter-supplied ``est_fetch_s``) are never overwritten."""
        if not self._contention_dirty:
            return
        depth = len(self._inflight)
        for req in self._pending.values():
            if req.est_fetch_locked:
                continue
            req.est_fetch_s = self.latency.estimate_fetch_s(
                req.layer_id, req.expert_id, req.source_tier, queue_depth=depth
            )
        self._reheap()
        self._contention_dirty = False

    def _heap_key(self, req: PrefetchRequest):
        # slack ascending, confidence DESCENDING, seq ascending (deterministic)
        return (req.slack, -req.confidence, req.seq, req.key)

    def _reheap(self) -> None:
        self._heap = [
            self._heap_key(r) for r in self._pending.values() if r.state is PrefetchState.QUEUED
        ]
        heapq.heapify(self._heap)
