"""GPU prediction, coverage and speculative-copy plans with no host round trips."""
import torch
import triton
import triton.language as tl


@triton.jit
def linear_scores(X, W, Bias, Scores, H: tl.constexpr, E: tl.constexpr, BLOCK_E: tl.constexpr,
                  BLOCK_H: tl.constexpr):
    row, block = tl.program_id(0), tl.program_id(1)
    e = block * BLOCK_E + tl.arange(0, BLOCK_E)
    acc = tl.zeros((BLOCK_E,), tl.float32)
    for start in range(0, H, BLOCK_H):
        h = start + tl.arange(0, BLOCK_H)
        x = tl.load(X + row * H + h, h < H, 0).to(tl.float32)
        weight = tl.load(W + e[:, None] * H + h[None, :], (e[:, None] < E) & (h[None, :] < H), 0)
        acc += tl.sum(weight.to(tl.float32) * x[None, :], 1)
    tl.store(Scores + row * E + e, acc + tl.load(Bias + e, e < E, 0), e < E)


def launch_linear_scores(x, weight, bias, scores, tiles=None):
    # Tiles from an R9700 sweep at 512x2560: 17 -> 12 us (fp32) and 16 -> 8 us (bf16) per layer.
    rows, hidden = x.shape
    experts = weight.shape[0]
    block_e, block_h, warps = tiles or ((2, 1024, 4) if weight.dtype == torch.bfloat16 else (4, 512, 4))
    linear_scores[(rows, triton.cdiv(experts, block_e))](x, weight, bias, scores, H=hidden, E=experts,
        BLOCK_E=block_e, BLOCK_H=min(block_h, triton.next_power_of_2(hidden)), num_warps=warps)


@triton.jit
def rank_and_stage(Scores, Predicted, Slots, StageMap, StageSrc, StageDst, StageCount,
                   LAYER: tl.constexpr, E: tl.constexpr, K: tl.constexpr, PERSISTENT: tl.constexpr,
                   BUDGET: tl.constexpr, STAGING: tl.constexpr, BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    e = tl.arange(0, BLOCK_E)
    scores = tl.load(Scores + row * E + e, e < E, -float('inf'))
    rank = tl.sum(((scores[None, :] > scores[:, None]) |
                   ((scores[None, :] == scores[:, None]) & (e[None, :] < e[:, None]))).to(tl.int32), 1)
    tl.store(Predicted + row * E + rank, e, e < E)
    if STAGING:
        resident = tl.load(Slots + LAYER * E + e, e < E, -1) >= 0
        missing = (e < E) & (rank < K) & ~resident
        position = tl.sum((missing[None, :] & (rank[None, :] < rank[:, None])).to(tl.int32), 1)
        selected = missing & (position < BUDGET)
        tl.store(StageMap + e, tl.where(selected, PERSISTENT + position, -1), e < E)
        tl.store(StageSrc + position, e, selected)
        tl.store(StageDst + position, PERSISTENT + position, selected)
        tl.store(StageCount, tl.sum(selected.to(tl.int32), 0))


@triton.jit
def coverage(Predicted, Actual, Counts, Runtime, Ks, ActiveRows, Slots, StageMap, StageCount,
             LAYER: tl.constexpr, E: tl.constexpr, TOP_K: tl.constexpr, N_KS: tl.constexpr,
             K: tl.constexpr, CACHE: tl.constexpr, STAGING: tl.constexpr,
             BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_KS: tl.constexpr):
    row = tl.program_id(0)
    e, t, ki = tl.arange(0, BLOCK_E), tl.arange(0, BLOCK_T), tl.arange(0, BLOCK_KS)
    predicted = tl.load(Predicted + row * E + e, e < E, -1)
    actual = tl.load(Actual + row * TOP_K + t, t < TOP_K, -2)
    ranks = tl.min(tl.where(predicted[:, None] == actual[None, :], e[:, None], E), 0)
    ks = tl.load(Ks + ki, ki < N_KS, 0)
    hits = tl.sum(((ranks[None, :] < ks[:, None]) & (t[None, :] < TOP_K)).to(tl.int64), 1)
    valid = row < tl.load(ActiveRows)
    base = Counts + (LAYER * N_KS + ki) * 3
    tl.atomic_add(base, valid.to(tl.int64), ki < N_KS, sem='relaxed')
    tl.atomic_add(base + 1, tl.where(valid, hits, 0), ki < N_KS, sem='relaxed')
    tl.atomic_add(base + 2, (valid & (hits == TOP_K)).to(tl.int64), ki < N_KS, sem='relaxed')
    tl.atomic_add(Runtime + LAYER * 6, tl.where(valid, TOP_K, 0), sem='relaxed')
    predicted_hits = tl.sum(((ranks < K) & (t < TOP_K)).to(tl.int64), 0)
    tl.atomic_add(Runtime + LAYER * 6 + 3, tl.where(valid, predicted_hits, 0), sem='relaxed')
    if CACHE:
        resident = tl.load(Slots + LAYER * E + actual, t < TOP_K, -1) >= 0
        tl.atomic_add(Runtime + LAYER * 6 + 1,
                      tl.where(valid, tl.sum(resident.to(tl.int64), 0), 0), sem='relaxed')
    if STAGING:
        staged = tl.load(StageMap + actual, t < TOP_K, -1) >= 0
        tl.atomic_add(Runtime + LAYER * 6 + 2,
                      tl.where(valid, tl.sum(staged.to(tl.int64), 0), 0), sem='relaxed')
        tl.atomic_add(Runtime + LAYER * 6 + 4, tl.load(StageCount), sem='relaxed')
        # GPU offload admits every real miss; staged misses are consumed by the
        # shared mixed-source demand copy after the base policy chooses victims.
        tl.atomic_add(Runtime + LAYER * 6 + 5,
                      tl.where(valid, tl.sum(staged.to(tl.int64), 0), 0), sem='relaxed')


@triton.jit
def mark_admitted(Src, Dst, Count, StageMap, E: tl.constexpr, BLOCK_E: tl.constexpr, BLOCK_B: tl.constexpr):
    e = tl.arange(0, BLOCK_E)
    tl.store(StageMap + e, -1, e < E)
    tl.debug_barrier()
    b = tl.arange(0, BLOCK_B)
    valid = b < tl.load(Count)
    tl.store(StageMap + tl.load(Src + b, valid, 0), tl.load(Dst + b, valid, 0), valid)
