"""Eviction hints for the NVMe tier's "learned" RAM policy (``ExpertTier.set_hints``).

After a layer's router, one program per call folds the T rows' scores ``sqrt(softplus(logits))`` and picks into
per-expert running averages (EMA weights 0.5 / 0.1 / 0.02 / 0.005 per token, T rows advance them as one block of T
tokens) and writes ``hint[layer, e]`` -- a linear model over these features, fitted offline to "this expert is a
GPU-cache miss within the next 200 tokens" -- to pinned host memory. The host adds the RAM pool's own decayed
demand count and evicts the lowest. Hints only steer eviction, never what is computed.

Features per expert, in weight order: for each rate the score average, log pick average, log top-24 average;
log(1 + tokens since last pick), (log demand count: host side), on the GPU cache after this layer,
log(2 + tokens since last pick), pos = log(1 + tokens since the last prefill), (pos * log demand count: host side,
from the per-layer pos this kernel publishes), then pos times each GPU-side feature above: the weights shift from
the routers' trends early in a reply towards the demand count later.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

RATES = (0.5, 0.1, 0.02, 0.005)
TOP_N = 24
NUM_WEIGHTS = 2 * (3 * len(RATES) + 4) + 1  # plus the bias
# calls longer than this (prefill pieces; never a captured decode step) sum the rows in _PART_ROWS-row blocks in
# parallel, then merge them in block order: the counts are exact either way, the score sums round differently
_PARALLEL_MIN_ROWS = 256
_PART_ROWS = 32
_ARGS = ["logits_ptr", "ids_ptr", "slot_ptr", "state_ptr", "clock_ptr", "hint_addr", "pos_addr", "fence_ptr", "T",
         "prefill"]


@triton.jit
def _term(w_ptr, j: tl.constexpr, pos, f):
    # weight j, plus pos times its interaction weight (log demand count, j 13, has none on the GPU)
    return (tl.load(w_ptr + j) + pos * tl.load(w_ptr + (18 + j if j < 13 else 17 + j))) * f


@triton.jit(do_not_specialize=_ARGS, do_not_specialize_on_alignment=_ARGS)
def _hint_kernel(logits_ptr, ids_ptr, slot_ptr, state_ptr, clock_ptr, w_ptr, hint_addr, pos_addr, fence_ptr, T, prefill, E,
                 stride_logits, stride_ids, K: tl.constexpr, TOP: tl.constexpr, BLOCK_E: tl.constexpr):
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    acc_s = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc_p = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc_top = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for t in range(T):
        x = tl.load(logits_ptr + t * stride_logits + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.sqrt(tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x))))
        s = tl.where(mask, s, float("-inf"))
        work = s
        thr = tl.max(work)
        for _ in tl.static_range(TOP):
            thr = tl.max(work)
            work = tl.where(work == thr, float("-inf"), work)
        acc_s += tl.where(mask, s, 0.0)
        acc_top += tl.where(mask & (s >= thr), 1.0, 0.0)
        for k in tl.static_range(K):
            acc_p += tl.where(offs == tl.load(ids_ptr + t * stride_ids + k), 1.0, 0.0)
    _hint_finish(acc_s, acc_p, acc_top, offs, mask, slot_ptr, state_ptr, clock_ptr, w_ptr, hint_addr, pos_addr,
                 fence_ptr, T, prefill, E, BLOCK_E)


@triton.jit
def _hint_rows(logits_ptr, ids_ptr, t0, t1, offs, mask, stride_logits, stride_ids, acc_s, acc_p, acc_top,
               K: tl.constexpr, TOP: tl.constexpr):
    for t in range(t0, t1):
        x = tl.load(logits_ptr + t * stride_logits + offs, mask=mask, other=0.0).to(tl.float32)
        s = tl.sqrt(tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x))))
        s = tl.where(mask, s, float("-inf"))
        work = s
        thr = tl.max(work)
        for _ in tl.static_range(TOP):
            thr = tl.max(work)
            work = tl.where(work == thr, float("-inf"), work)
        acc_s += tl.where(mask, s, 0.0)
        acc_top += tl.where(mask & (s >= thr), 1.0, 0.0)
        for k in tl.static_range(K):
            acc_p += tl.where(offs == tl.load(ids_ptr + t * stride_ids + k), 1.0, 0.0)
    return acc_s, acc_p, acc_top


@triton.jit(do_not_specialize=["T"])
def _hint_partial_kernel(logits_ptr, ids_ptr, part_ptr, T, E, stride_logits, stride_ids, ROWS: tl.constexpr,
                         K: tl.constexpr, TOP: tl.constexpr, BLOCK_E: tl.constexpr):
    # a long call's rows in ROWS-row blocks, one program each: the block's sums go to part [block, 3, E]
    b = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    z = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc_s, acc_p, acc_top = _hint_rows(logits_ptr, ids_ptr, b * ROWS, tl.minimum(b * ROWS + ROWS, T), offs, mask,
                                       stride_logits, stride_ids, z, z, z, K, TOP)
    base = part_ptr + b * 3 * E + offs
    tl.store(base, acc_s, mask=mask)
    tl.store(base + E, acc_p, mask=mask)
    tl.store(base + 2 * E, acc_top, mask=mask)


@triton.jit(do_not_specialize=_ARGS + ["n_parts"], do_not_specialize_on_alignment=_ARGS)
def _hint_merge_kernel(part_ptr, n_parts, slot_ptr, state_ptr, clock_ptr, w_ptr, hint_addr, pos_addr, fence_ptr, T,
                       prefill, E, BLOCK_E: tl.constexpr):
    # the blocks' sums in block order (the same each run), then the features and hints as _hint_kernel writes them
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    acc_s = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc_p = tl.zeros((BLOCK_E,), dtype=tl.float32)
    acc_top = tl.zeros((BLOCK_E,), dtype=tl.float32)
    for b in range(n_parts):
        base = part_ptr + b * 3 * E + offs
        acc_s += tl.load(base, mask=mask, other=0.0)
        acc_p += tl.load(base + E, mask=mask, other=0.0)
        acc_top += tl.load(base + 2 * E, mask=mask, other=0.0)
    _hint_finish(acc_s, acc_p, acc_top, offs, mask, slot_ptr, state_ptr, clock_ptr, w_ptr, hint_addr, pos_addr,
                 fence_ptr, T, prefill, E, BLOCK_E)


@triton.jit
def _hint_finish(acc_s, acc_p, acc_top, offs, mask, slot_ptr, state_ptr, clock_ptr, w_ptr, hint_addr, pos_addr,
                 fence_ptr, T, prefill, E, BLOCK_E: tl.constexpr):
    tf = T.to(tl.float32)
    clock = tl.load(clock_ptr) + tf
    tl.store(clock_ptr, clock)
    # clock_ptr[1]: the clock after this layer's last prefill
    start = tl.where(prefill != 0, clock, tl.load(clock_ptr + 1))
    tl.store(clock_ptr + 1, start)
    pos = tl.log(1.0 + clock - start)
    picked = acc_p > 0
    last = tl.load(state_ptr + 12 * E + offs, mask=mask, other=-1e4)
    last = tl.where(picked, clock, last)
    tl.store(state_ptr + 12 * E + offs, last, mask=mask)
    hint = tl.zeros((BLOCK_E,), dtype=tl.float32) + tl.load(w_ptr + 33) + tl.load(w_ptr + 16) * pos
    for i in tl.static_range(4):
        rate = 0.5 if i == 0 else (0.1 if i == 1 else (0.02 if i == 2 else 0.005))
        keep = tl.exp(tf * tl.log(1.0 - rate))
        base = state_ptr + 3 * i * E + offs
        sc = tl.load(base, mask=mask, other=0.0) * keep + (1.0 - keep) * (acc_s / tf)
        pk = tl.load(base + E, mask=mask, other=0.0) * keep + (1.0 - keep) * (acc_p / tf)
        tp = tl.load(base + 2 * E, mask=mask, other=0.0) * keep + (1.0 - keep) * (acc_top / tf)
        tl.store(base, sc, mask=mask)
        tl.store(base + E, pk, mask=mask)
        tl.store(base + 2 * E, tp, mask=mask)
        hint += _term(w_ptr, 3 * i, pos, sc)
        hint += _term(w_ptr, 3 * i + 1, pos, tl.log(tl.maximum(pk, 1e-4)))
        hint += _term(w_ptr, 3 * i + 2, pos, tl.log(tl.maximum(tp, 1e-4)))
    since = clock - last
    on_gpu = (tl.load(slot_ptr + offs, mask=mask, other=-1) >= 0) | picked
    hint += _term(w_ptr, 12, pos, tl.minimum(tl.log(1.0 + since), 10.0))
    hint += _term(w_ptr, 14, pos, tl.where(on_gpu, 1.0, 0.0))
    hint += _term(w_ptr, 15, pos, tl.minimum(tl.log(2.0 + since), 10.0))
    tl.store(hint_addr.to(tl.pointer_type(tl.float32)) + offs, hint, mask=mask)
    tl.store(pos_addr.to(tl.pointer_type(tl.float32)), pos)
    tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")


# prefetch selection: features of a router-ahead guess, in weight order (``PREFETCH_FEATURES``)
PREFETCH_FEATURES = ("rank", "margin", "score_ema0.5", "score_ema0.02", "score_ema0.005", "log_pick_ema0.02",
                     "log_pick_ema0.005", "log_since_pick", "log_rank")
PREFETCH_TOP = 24
PREFETCH_PER_ROW = 8
_SELECT_ARGS = ["ahead_ptr", "bias_ptr", "slot_ptr", "state_ptr", "clock_ptr", "out_ptr", "T"]


@triton.jit(do_not_specialize=_SELECT_ARGS, do_not_specialize_on_alignment=_SELECT_ARGS)
def _select_kernel(ahead_ptr, bias_ptr, slot_ptr, state_ptr, clock_ptr, w_ptr, out_ptr, T, E, stride_ahead,
                   TOP: tl.constexpr, PER_ROW: tl.constexpr, BLOCK_E: tl.constexpr):
    # per row: the next router's selection keys on this layer's input, its top-TOP guesses not on the GPU, scored by a
    # logistic model folded into w (9 weights, bias, logit threshold); the chosen ids, -1 padded, PER_ROW per row
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    bias = tl.load(bias_ptr + offs, mask=mask, other=0.0)
    off_gpu = tl.load(slot_ptr + offs, mask=mask, other=0) < 0
    clock = tl.load(clock_ptr)
    sc05 = tl.load(state_ptr + offs, mask=mask, other=0.0)
    sc002 = tl.load(state_ptr + 6 * E + offs, mask=mask, other=0.0)
    sc0005 = tl.load(state_ptr + 9 * E + offs, mask=mask, other=0.0)
    pk002 = tl.log(tl.maximum(tl.load(state_ptr + 7 * E + offs, mask=mask, other=0.0), 1e-4))
    pk0005 = tl.log(tl.maximum(tl.load(state_ptr + 10 * E + offs, mask=mask, other=0.0), 1e-4))
    since = tl.log(1.0 + clock - tl.load(state_ptr + 12 * E + offs, mask=mask, other=-1e4))
    base = (tl.load(w_ptr + 9) + tl.load(w_ptr + 2) * sc05 + tl.load(w_ptr + 3) * sc002 + tl.load(w_ptr + 4) * sc0005
            + tl.load(w_ptr + 5) * pk002 + tl.load(w_ptr + 6) * pk0005 + tl.load(w_ptr + 7) * since)
    thr = tl.load(w_ptr + 10)
    slots = tl.arange(0, PER_ROW)
    for t in range(T):
        z = tl.load(ahead_ptr + t * stride_ahead + offs, mask=mask, other=0.0)
        key = tl.sqrt(tl.where(z > 20.0, z, tl.log(1.0 + tl.exp(z)))) + bias
        work = tl.where(mask, key, float("-inf"))
        rank = tl.full((BLOCK_E,), TOP, dtype=tl.int32)
        sixth = tl.max(work)
        for k in tl.static_range(TOP):
            best = tl.max(work)
            idx = tl.min(tl.where(work == best, offs, BLOCK_E))
            rank = tl.where(offs == idx, k, rank)
            if k == 5:
                sixth = best
            work = tl.where(offs == idx, float("-inf"), work)
        rf = rank.to(tl.float32)
        score = (base + tl.load(w_ptr) * rf + tl.load(w_ptr + 1) * (key - sixth)
                 + tl.load(w_ptr + 8) * tl.log(1.0 + rf))
        pick = mask & (rank < TOP) & off_gpu & (score >= thr)
        at = tl.cumsum(pick.to(tl.int32), 0) - 1
        tl.store(out_ptr + t * PER_ROW + slots, tl.full((PER_ROW,), -1, dtype=tl.int32))
        tl.debug_barrier()
        tl.store(out_ptr + t * PER_ROW + at, offs.to(tl.int32), mask=pick & (at < PER_ROW))


class ExpertHints:
    """Device feature state for ``num_layers`` x ``num_experts`` and the pinned hint table the tier reads."""

    def __init__(self, num_layers: int, num_experts: int, weights: list[float], device: torch.device) -> None:
        from kernel_inference.kernel.pinned import alloc_pinned_tensor

        if len(weights) != NUM_WEIGHTS + 1:
            raise ValueError(f"want {NUM_WEIGHTS} weights and a bias, got {len(weights)}")
        self.num_experts = num_experts
        self.state = torch.zeros(num_layers, 13, num_experts, dtype=torch.float32, device=device)
        self.state[:, 12] = -1e4
        self.clock = torch.zeros(num_layers, 2, dtype=torch.float32, device=device)
        self.weights = torch.tensor(weights, dtype=torch.float32, device=device)
        self.fence = torch.zeros(1, dtype=torch.int32, device=device)
        # the tier reads hints before any layer ran: start them all equal (plain decayed LFU)
        self.hint = alloc_pinned_tensor(num_layers * num_experts, dtype=torch.float32)
        self.hint.zero_()
        self.pos = alloc_pinned_tensor(num_layers, dtype=torch.float32)
        self.pos.zero_()
        self.w_lfu, self.w_pos_lfu = float(weights[13]), float(weights[17])
        self.prefetch_weights = None
        self._parts: torch.Tensor | None = None
        self._ids = torch.full((64 * PREFETCH_PER_ROW,), -1, dtype=torch.int32, device=device)
        # load the kernel now: loading it inside a graph capture can invalidate it
        self.update(0, torch.zeros(1, num_experts, device=device), torch.zeros(1, 6, dtype=torch.int32, device=device),
                    torch.full((num_layers, num_experts), -1, dtype=torch.int32, device=device), prefill=False)
        torch.cuda.synchronize(device)
        self.state[:, :12].zero_()
        self.state[:, 12] = -1e4
        self.clock.zero_()
        self.hint.zero_()
        self.pos.zero_()

    def set_prefetch_model(self, weights: list[float], mu: list[float], sd: list[float], bias: float, threshold: float):
        """A logistic model over ``PREFETCH_FEATURES`` (standardized by mu / sd) and the probability a guess must reach."""
        w = torch.tensor(weights, dtype=torch.float64) / torch.tensor(sd, dtype=torch.float64)
        b = bias - float((w * torch.tensor(mu, dtype=torch.float64)).sum())
        logit = math.log(threshold / (1 - threshold))
        self.prefetch_weights = torch.tensor(w.tolist() + [b, logit], dtype=torch.float32, device=self.weights.device)
        ahead = torch.zeros(1, self.num_experts, device=self.weights.device)
        self.select(1, ahead, torch.zeros(self.num_experts, device=self.weights.device),
                    torch.zeros(2, self.num_experts, dtype=torch.int32, device=self.weights.device))
        torch.cuda.synchronize(self.weights.device)

    def select(self, layer: int, ahead: torch.Tensor, bias: torch.Tensor, slot_for_id: torch.Tensor) -> torch.Tensor:
        """Router-ahead guesses for ``layer`` worth a disk read: ``ahead`` [T, E] are its router's logits on the layer
        before's input. Returns T * PREFETCH_PER_ROW ids, -1 padded, for ``NvmeExpertTier.post_prefetch``."""
        T, E = ahead.shape[0], self.num_experts
        out = self._ids[: T * PREFETCH_PER_ROW]
        _select_kernel[(1,)](
            ahead, bias, slot_for_id[layer], self.state[layer], self.clock[layer], self.prefetch_weights, out, T, E,
            ahead.stride(0), TOP=PREFETCH_TOP, PER_ROW=PREFETCH_PER_ROW, BLOCK_E=triton.next_power_of_2(E), num_warps=4,
        )
        return out

    def update(self, layer: int, logits: torch.Tensor, ids: torch.Tensor, slot_for_id: torch.Tensor, *,
               prefill: bool) -> None:
        """Fold ``logits`` [T, E] (fp32, before the score function) and ``ids`` [T, K] into layer's features, then
        write its hints. ``slot_for_id`` is the GPU cache's [layers, E] map; a prefill restarts the position."""
        E = self.num_experts
        T = logits.shape[0]
        if T > _PARALLEL_MIN_ROWS:
            # a prefill piece: one program over 2048 rows took ~8.5 ms, a quarter of the router step; split the rows
            n_parts = triton.cdiv(T, _PART_ROWS)
            if self._parts is None or self._parts.shape[0] < n_parts:
                self._parts = torch.empty(n_parts, 3, E, dtype=torch.float32, device=logits.device)
            block_e = triton.next_power_of_2(E)
            _hint_partial_kernel[(n_parts,)](
                logits, ids, self._parts, T, E, logits.stride(0), ids.stride(0),
                ROWS=_PART_ROWS, K=ids.shape[1], TOP=TOP_N, BLOCK_E=block_e, num_warps=4,
            )
            _hint_merge_kernel[(1,)](
                self._parts, n_parts, slot_for_id[layer], self.state[layer], self.clock[layer], self.weights,
                self.hint.data_ptr() + layer * E * 4, self.pos.data_ptr() + layer * 4, self.fence, T, int(prefill), E,
                BLOCK_E=block_e, num_warps=4,
            )
            return
        _hint_kernel[(1,)](
            logits, ids, slot_for_id[layer], self.state[layer], self.clock[layer], self.weights,
            self.hint.data_ptr() + layer * E * 4, self.pos.data_ptr() + layer * 4, self.fence, logits.shape[0],
            int(prefill), E, logits.stride(0), ids.stride(0),
            K=ids.shape[1], TOP=TOP_N, BLOCK_E=triton.next_power_of_2(E), num_warps=4,
        )


__all__ = ["ExpertHints", "NUM_WEIGHTS", "PREFETCH_FEATURES", "RATES"]
