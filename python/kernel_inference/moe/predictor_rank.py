"""Deterministic predictor ranking and staging with a sorting network."""

import triton
import triton.language as tl


@triton.jit
def rank_and_stage_sorted(Scores, Predicted, Slots, StageMap, StageSrc, StageDst, StageCount,
                          LAYER: tl.constexpr, E: tl.constexpr, K: tl.constexpr,
                          PERSISTENT: tl.constexpr, BUDGET: tl.constexpr,
                          STAGING: tl.constexpr, BLOCK_E: tl.constexpr):
    row = tl.program_id(0)
    rank = tl.arange(0, BLOCK_E)
    scores = tl.load(Scores + row * E + rank, rank < E, -float('inf'))
    # Ordered float bits plus reverse expert ID preserve the original tie break.
    bits = tl.where(scores == 0, 0., scores).to(tl.uint32, bitcast=True)
    ordered = tl.where((bits & 0x80000000) != 0, ~bits, bits ^ 0x80000000)
    tie = 0xffffffff - rank.to(tl.uint32)
    key = (ordered.to(tl.uint64) << 32) | tie.to(tl.uint64)
    sorted_key = tl.sort(key, descending=True)
    expert = (0xffffffff - (sorted_key & 0xffffffff)).to(tl.int32)
    tl.store(Predicted + row * E + rank, expert, rank < E)
    if STAGING:
        resident = tl.load(Slots + LAYER * E + expert, expert < E, -1) >= 0
        missing = (expert < E) & (rank < K) & ~resident
        position = tl.cumsum(missing.to(tl.int32)) - 1
        selected = missing & (position < BUDGET)
        tl.store(StageMap + expert, tl.where(selected, PERSISTENT + position, -1), expert < E)
        tl.store(StageSrc + position, expert, selected)
        tl.store(StageDst + position, PERSISTENT + position, selected)
        tl.store(StageCount, tl.sum(selected.to(tl.int32), 0))
