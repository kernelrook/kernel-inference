"""Cost model + per-tier sizing for the DSV41 paged KV pool (DeepSeek-V4.1).

Same shape as ``v4_cost_model``: one bytes-per-P-token number for the budget division, and
independent per-tier sizing from the anchor ``full_token = num_pages * P``. The tiers:

* window pool, every layer          -- ``swa_ratio`` of the full history, packed fp8 rows
* main KV pool, per kv source       -- ``full_token // ratio`` packed fp4 rows
* index-key pool, per kv source     -- ``full_token // ratio`` packed fp4 rows
* compress-state ring, ratio>1 sources -- ``ring_size`` fp32 ``kv|score`` slots per WINDOW page

Sizing reads ``ModelConfig.dsv41_args`` by attribute, like ``v4_cost_model`` reads ``dsv4_args``:
the kvcache package never imports the model package. All byte widths come from the tier row formats
below, so there is exactly one place that knows what a row costs.
"""

from __future__ import annotations

import os

from dataclasses import dataclass, field

from .v41_row_format import FP4_E4M3_B16, FP4_E8M0_B32, FP8_E8M0_B32
from .window_tier import reserved_window_pages

_INT64_BYTES = 8
_FP32_BYTES = 4

WIN_FMT = FP8_E8M0_B32
MAIN_FMT = FP4_E4M3_B16
IDX_FMT = FP4_E8M0_B32


def _win_row_bytes(args) -> int:
    return WIN_FMT.row_bytes(args.head_dim)


def _main_row_bytes(args) -> int:
    return MAIN_FMT.row_bytes(args.head_dim)


def _idx_row_bytes(args) -> int:
    return IDX_FMT.row_bytes(args.index_head_dim)


def _state_bytes(args) -> int:
    """One compress-state ring slot: fp32 ``kv | score`` of the latent width."""
    return 2 * args.head_dim * _FP32_BYTES


def private_window_layer_ids(args) -> tuple[int, ...]:
    """Layers whose window KV is REQUEST-PRIVATE: kept in a per-page-table-row ring of ``window``
    slots (slot = row * window + pos % window) instead of the shared, page-bound window pool, so
    it never lands in radix-shared pages. The decoder layers under Decoder SWA Bounded Replay:
    their KV is recomputed per request over the prompt's last window (positions before it are
    never computed), so a shared page could hold rows another request never wrote. Exact mode
    computes every position and keeps the decoder on the shared pool."""
    if args.swa_decoder_replay == "exact":
        return ()
    return tuple(range(args.decoder_start_layer, args.n_layers))


@dataclass
class DSV41PoolSizes:
    """Per-tier row counts derived from the budget anchor ``full_token``; the global tiers are
    keyed by kv-source layer id."""

    P: int
    swa_ratio: float
    full_token: int
    n_win_slots: int
    n_win_pages: int
    main_rows: dict[int, int] = field(default_factory=dict)
    idx_rows: dict[int, int] = field(default_factory=dict)
    state_slots: dict[int, int] = field(default_factory=dict)  # ratio>1 sources only


def dsv41_pool_sizes(
    num_pages: int, args, swa_ratio: float, P: int, n_win_pages: int | None = None
) -> DSV41PoolSizes:
    full_token = num_pages * P
    if n_win_pages is None:
        n_win_pages = (round(swa_ratio * full_token) + P - 1) // P
    n_win_pages = min(n_win_pages, num_pages)
    sizes = DSV41PoolSizes(P=P, swa_ratio=swa_ratio, full_token=full_token, n_win_slots=n_win_pages * P, n_win_pages=n_win_pages)
    for src in args.backbone_kv_sources:
        ratio = args.compress_ratios[src]
        sizes.main_rows[src] = full_token // ratio
        sizes.idx_rows[src] = full_token // ratio
        if ratio > 1:
            sizes.state_slots[src] = n_win_pages * ratio  # ring size == ratio
    return sizes


def dsv41_pool_bytes(sizes: DSV41PoolSizes, args, n_scratch: int = 1) -> int:
    """Exact bytes a ``DSV41PagedKVCache`` built from ``sizes`` allocates (mirror of ``total_bytes``)."""
    n_private = len(private_window_layer_ids(args))
    total = (args.n_layers - n_private) * sizes.n_win_slots * _win_row_bytes(args)
    total += n_private * n_scratch * sizes.P * _win_row_bytes(args)  # per-request rings
    total += (sizes.full_token + 1) * _INT64_BYTES  # full_to_window (+ sentinel row)
    for src in args.backbone_kv_sources:
        total += (sizes.main_rows[src] + n_scratch) * _main_row_bytes(args)
        total += (sizes.idx_rows[src] + n_scratch) * _idx_row_bytes(args)
        if src in sizes.state_slots:
            total += (sizes.state_slots[src] + 1) * _state_bytes(args)
    return int(total)


def dsv41_cache_per_page(args, swa_ratio: float, P: int) -> int:
    """Marginal bytes per P-token page across all tiers (window scaled by ``swa_ratio``)."""
    n_shared = args.n_layers - len(private_window_layer_ids(args))
    total = n_shared * round(swa_ratio * P) * _win_row_bytes(args)
    for src in args.backbone_kv_sources:
        ratio = args.compress_ratios[src]
        total += (P // ratio) * (_main_row_bytes(args) + _idx_row_bytes(args))
        if ratio > 1:
            total += round(swa_ratio * ratio) * _state_bytes(args)
    return int(total)


def dsv41_kv_unit_bytes(args, P: int) -> int:
    """FULL-tier bytes per full-history token (main + index pools + the mapping); the slider's
    ``kv_bytes_per_token``. 890 B/token for DeepSeek-V4.1-Flash before the mapping."""
    per_page = P * _INT64_BYTES
    for src in args.backbone_kv_sources:
        per_page += (P // args.compress_ratios[src]) * (_main_row_bytes(args) + _idx_row_bytes(args))
    return -(-per_page // P)


def dsv41_window_unit_bytes(args, P: int) -> int:
    """WINDOW-tier bytes per window token (sliding KV on every shared-window layer + the state rings)."""
    per_page = (args.n_layers - len(private_window_layer_ids(args))) * P * _win_row_bytes(args)
    for src in args.backbone_kv_sources:
        ratio = args.compress_ratios[src]
        if ratio > 1:
            per_page += ratio * _state_bytes(args)
    return -(-per_page // P)


def dsv41_solve_num_pages(
    available_bytes: int, args, swa_ratio: float, floor_win_pages: int, P: int, n_scratch: int = 1
) -> DSV41PoolSizes:
    """Largest budget-respecting pool; the window floor is honored in pages and the total is
    byte-checked. Raises ``ValueError`` when even the minimal pool does not fit."""

    def _sizes(num: int) -> DSV41PoolSizes:
        win = max(floor_win_pages, (round(swa_ratio * num * P) + P - 1) // P)
        return dsv41_pool_sizes(num, args, swa_ratio, P, n_win_pages=win)

    lo = max(floor_win_pages, 2)
    if dsv41_pool_bytes(_sizes(lo), args, n_scratch) > available_bytes:
        raise ValueError(
            f"DSV41 KV budget {available_bytes} bytes cannot fit the minimal pool ({lo} pages incl. the "
            f"window working-set floor {floor_win_pages}); raise memory_ratio or lower max_running_req/max_seq_len"
        )
    hi = max(lo, available_bytes // max(1, dsv41_cache_per_page(args, 0.0, P)))
    while dsv41_pool_bytes(_sizes(hi), args, n_scratch) <= available_bytes:
        hi *= 2
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if dsv41_pool_bytes(_sizes(mid), args, n_scratch) <= available_bytes:
            lo = mid
        else:
            hi = mid
    return _sizes(lo)


def dsv41_auto_cost_model(args, swa_ratio: float, floor_win_pages: int, P: int, n_scratch: int = 1):
    """Affine ``(cache_per_page, fixed_cache_size, min_reserve_tokens)`` for the MoE-first auto planner."""
    per_page = dsv41_cache_per_page(args, swa_ratio, P) + P * _INT64_BYTES
    n0 = max(floor_win_pages, 2)
    win0 = max(floor_win_pages, (round(swa_ratio * n0 * P) + P - 1) // P)
    base = dsv41_pool_bytes(dsv41_pool_sizes(n0, args, swa_ratio, P, n_win_pages=win0), args, n_scratch)
    # The engine combines this structural floor with the configured KV reserve.
    return per_page, max(0, base - n0 * per_page), n0 * P


# ---- config-facing sizing (EngineConfig in, sizes out) ----


def dsv41_scratch_rows(config) -> int:
    """Scratch rows per pool (and private rings per window layer): one per page-table row, the dummy included, and
    at least one per row of a DSpark verify step (each decode row stores a group it did not complete there)."""
    args = config.model_config.dsv41_args
    rows = config.max_running_req + 1
    if getattr(args, "dspark", False):
        rows = max(rows, args.dspark_block_size + 1)
    return rows


# Peak prefill VRAM past a PREFILL_PIECE_ROWS-row chunk. A bigger chunk runs layer-major in pieces
# (Transformer._prefill_layer_major) with the streams between layers in pinned host memory and the embeddings and
# Engram rows taken per piece, so little grows with it: measured (FREETOKEN_PREFILL_PROFILE=1, allocator peak above
# the live tensors) 948 MiB at 2048 rows, 1113 MiB at 4019, 1204 MiB at 32008 -- ~3.4 kB per row past one group and
# ~88 kB per group row past one piece. --moe-cache-auto keeps ~3x / ~1.4x that back from the caches. (Before
# per-piece embeddings and Engram rows: 60 kB/row; before layer-major: ~400 kB/row at 8192.)
DSV41_PREFILL_BYTES_PER_EXTRA_ROW = 10_000
# A layer-major group's rows past one piece also hold the routed experts' activations (fp8 round-trip, gate_up,
# act, per-route output) and the attention outputs waiting for the group's MoE.
DSV41_MOE_GROUP_BYTES_PER_EXTRA_ROW = 120_000
# What the allocated peak above does not show: a layer-major chunk's allocator segments and kernel workspaces. At
# --memory-ratio 0.9 the first long chunk raises the device's used VRAM by ~1.35 GB over idle (29.86 -> 31.2 GB with
# 700 MiB here; 30.57 -> 31.46 without), while the 2048-row launcher runs at ~31.1 GB: this keeps the profile's peak
# at or below that.
DSV41_LAYER_MAJOR_FIXED_BYTES = 950 * 2**20
# Group rows past 4096 (FREETOKEN_PREFILL_MOE_GROUP_ROWS) cost more than the term above shows: an 8192-row group
# peaked 0.56 GB above a 4096 one with only that term (31.06 vs 30.50 GB at ratio 0.88; ~250 kB per such row in all
# -- the expert activations and the attention outputs waiting for the group). The 4096 default is unchanged.
DSV41_MOE_GROUP_BYTES_PAST_4096 = 140_000


def dsv41_prefill_reserve_bytes(config) -> int:
    """VRAM the caches leave free for prefill chunks above ``PREFILL_PIECE_ROWS`` rows (``--max-prefill-length``):
    without it a bigger chunk squeezes the allocator, and on ROCm that has overwritten live tensors."""
    from kernel_inference.kernel.triton.dsv4.rows import PREFILL_MOE_GROUP_ROWS, PREFILL_PIECE_ROWS

    rows = getattr(config, "max_extend_tokens", None) or 0
    group = min(rows, PREFILL_MOE_GROUP_ROWS)
    if rows <= PREFILL_PIECE_ROWS:
        return 0
    return (DSV41_LAYER_MAJOR_FIXED_BYTES + (rows - PREFILL_PIECE_ROWS) * DSV41_PREFILL_BYTES_PER_EXTRA_ROW
            + max(0, group - PREFILL_PIECE_ROWS) * DSV41_MOE_GROUP_BYTES_PER_EXTRA_ROW
            + max(0, group - 4096) * DSV41_MOE_GROUP_BYTES_PAST_4096)


def _dsv41_swa_ratio(config) -> float:
    return float(config.swa_full_tokens_ratio)


def _dsv41_window_floor_pages(config, args) -> int:
    """Minimum window pages: one prefill chunk's reach (capped at 8 pages) + the running requests'
    working set (see ``reserved_window_pages``)."""
    P = args.window_size
    prefill_reach_pages = (config.max_seq_len + P - 1) // P
    radix = config.cache_type != "naive"
    return min(prefill_reach_pages, 8) + reserved_window_pages(config.max_running_req, radix)


def _dsv41_window_target_pages(config, args) -> int:
    """Window pages the planner gives the pool: the floor, raised so the pool's chunk cap (half the
    unreserved pages, ``WindowTierPagedPool``) admits a whole ``--max-prefill-length`` chunk. A 65K-token
    pool's 103 window pages capped 8192 chunks at 6016, which the piece alignment then cut to 4096; the
    extra pages cost ~2 MB each and come out of the expert cache, not on top of it."""
    P = args.window_size
    chunk = min(getattr(config, "max_extend_tokens", None) or 0, config.max_seq_len)
    whole_chunk = 2 * ((chunk + P - 1) // P) + reserved_window_pages(config.max_running_req, config.cache_type != "naive") + 1
    # research: FREETOKEN_DSV41_MIN_WINDOW_PAGES raises the target (to test what a bigger window pool costs decode)
    return max(_dsv41_window_floor_pages(config, args), whole_chunk, int(os.environ.get("FREETOKEN_DSV41_MIN_WINDOW_PAGES", "0")))


def _dsv41_pool_sizes(config, num_pages: int, num_swa_pages: int | None = None) -> DSV41PoolSizes:
    """Sizes for ``num_pages`` PHYSICAL pages (dummy included). Window precedence: an explicit
    ``num_swa_pages`` > ``config.swa_num_pages_override`` > ``swa_ratio`` x full, floored ONCE in pages."""
    args = config.model_config.dsv41_args
    P = args.window_size
    swa_ratio = _dsv41_swa_ratio(config)
    floor_pages = _dsv41_window_target_pages(config, args)
    target = num_swa_pages if num_swa_pages is not None else config.swa_num_pages_override
    if target is not None:
        win = min(num_pages, max(floor_pages, int(target) + 1))
    else:
        win = max(floor_pages, (round(swa_ratio * num_pages * P) + P - 1) // P)
    return dsv41_pool_sizes(num_pages, args, swa_ratio, P, n_win_pages=win)


__all__ = [
    "DSV41PoolSizes",
    "dsv41_auto_cost_model",
    "dsv41_cache_per_page",
    "dsv41_kv_unit_bytes",
    "dsv41_pool_bytes",
    "dsv41_pool_sizes",
    "dsv41_prefill_reserve_bytes",
    "dsv41_scratch_rows",
    "dsv41_solve_num_pages",
    "dsv41_window_unit_bytes",
    "private_window_layer_ids",
]
