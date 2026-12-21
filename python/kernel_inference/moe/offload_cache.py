from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import torch
from flashlib.kernels.slot_cache import N_STATS, Stat

# Fuse the per-bank expert copies into a single multi-bank launch (one per copy_missing
# instead of one per bank). Set FREETOKEN_FUSED_COPY=0 to force the legacy per-bank path
# (kept for A/B profiling). Falls back to per-bank automatically if a bank's row bytes or
# base address are not 16-byte aligned.
_FUSED_COPY = os.getenv("FREETOKEN_FUSED_COPY", "1").strip().lower() not in {"0", "false", "no", "off"}
# FREETOKEN_FUSED_MISS_FETCH=0 keeps the separate copy_missing kernel even when the expert GEMM can fill slots itself.
# research: the routed GEMM of the experts already in RAM runs before the disk rows' copy (copy_missing_split)
_SPLIT_GEMM = os.environ.get("FREETOKEN_DSV41_SPLIT_GEMM") == "1"
_FUSED_MISS_FETCH = os.getenv("FREETOKEN_FUSED_MISS_FETCH", "1").strip().lower() not in {"0", "false", "no", "off"}

# cudaMemcpyBatchAsync silently degrades to a SYNCHRONOUS copy when a batch mixes
# large entries with sub-~256KB entries on registered host memory (H100 + CUDA 13.0,
# empirically bisected: a single 5-22KB entry beside one large entry blocks the
# calling thread for the full transfer; >=253KB entries never do). A synchronous
# call still moves bytes at full PCIe rate but stalls the host, which un-hides the
# GEMM under the copy in transition-zone workloads (gpt-oss 2048tok: -22% e2e).
# Banks whose rows are smaller than this ship as ONE whole-layer entry (their
# whole layer is tiny) and are excluded from the hit gather, so every per-run
# entry the batch sees is >= this size.
_SMALL_BANK_FEAT_BYTES = 256 * 1024

from kernel_inference.kernel.fast_index_copy import default_blocks_per_bank
from kernel_inference.utils import init_logger

if TYPE_CHECKING:
    from kernel_inference.moe.offload_kernels import HybridRoutes

logger = init_logger(__name__)

# quant_format -> bank names, in registration order: the single place a format's bank
# layout is declared. The cache machinery (copy_missing, the prefill double buffers,
# bank_views) iterates banks in this order, the layers' kernel dispatch unpacks views
# in this order, and set_bank_sources validates against it.
_BANK_SCHEMAS: dict[str, tuple[str, ...]] = {
    # dense bf16 expert weights
    "bf16": ("gate_up", "down"),
    # DeepSeek-V3-style 128x128 block-fp8 experts (Qwen3.5-FP8): fp8-e4m3 weights +
    # bf16 per-block weight_scale_inv. gate_up [L*E, 2I, H] fp8 + gate_up_scale
    # [L*E, 2I//128, H//128] bf16; down [L*E, H, I] fp8 + down_scale [L*E, H//128, I//128].
    # Half the host/cache footprint of bf16; the grouped GEMM (kernel/triton/fp8_blockscale_moe)
    # reads the routed fp8 rows directly and dequantizes in the K-loop (no bf16 materialization).
    "fp8_block": ("gate_up", "gate_up_scale", "down", "down_scale"),
    # GGUF experts in their own ggml type per layer: gate_up [L*E, 2I, row_bytes] (gate rows, then up rows), down [L*E, H, row_bytes]; a whole-layer float layer loads and runs bf16
    "gguf": ("gate_up", "down"),
    # GGUF experts whose NVFP4 tensors carry per-expert scales: global [L*E, 4] fp32 (gate, up, down, 1) weight_scale_2
    "gguf_scaled": ("gate_up", "down", "global"),
    # gpt-oss GGUF files: the same layouts plus the per-expert bias rows gate_up_bias [L*E, 2I]
    # and down_bias [L*E, H] bf16, which follow each expert through the slot cache like its weights
    "gguf_bias": ("gate_up", "down", "gate_up_bias", "down_bias"),
    "gguf_scaled_bias": ("gate_up", "down", "global", "gate_up_bias", "down_bias"),
    # native ModelOpt rows for the Triton inline-dequant kernels: packed e2m1 codes +
    # fp8-e4m3 per-16 block scales + per-output-row fp32 globals (w1/w3 carry distinct
    # globals, and folding them into the e4m3 block scales would underflow)
    "nvfp4": (
        "gate_up_packed",
        "gate_up_scale",
        "gate_up_global",
        "down_packed",
        "down_scale",
        "down_global",
    ),
    # pre-tiled layouts for the borrowed kernels; the globals are folded into the
    # block scales at repack time and collapse to [L*E] GPU-resident alpha vectors
    # (set_alphas), so they are not banks
    "nvfp4_marlin": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    "nvfp4_b12x": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # gpt-oss mxfp4, transposed split-K layout (N innermost): per-expert blocks_t
    # [K//2, N] (uint8), scales_t [K//32, N] (uint8 e8m0), bias [N]. No folded alphas
    # (scales are a bank); split-K GEMV decode + transposed _t grouped prefill.
    "mxfp4_triton": (
        "gate_up_blocks",
        "gate_up_scales",
        "gate_up_bias",
        "down_blocks",
        "down_scales",
        "down_bias",
    ),
    # DeepSeek-V4 FP4: packed e2m1 codes + e8m0 per-32 block scales, no global scale
    # (4 banks). Read by DeepSeek-V4's own DS-FP4 grouped GEMV kernels via pool_bank_views().
    "ds_fp4": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
    # clamped-relu-squared latent experts (mistral_large5): the ds_fp4 banks, its own activation kernel
    "mxfp4_crelu2": ("gate_up_packed", "gate_up_scale", "down_packed", "down_scale"),
}

# lives in kernel/aot_models.py: the AOT row table shares it and must stay importable in the torch-only kernel-cache build env, which cannot import kernel_inference.moe
from kernel_inference.kernel.aot_models import fp8_block_scale_pad


# bytes per (expert, layer) as f(hidden, moe_intermediate), from the bank shapes above; keep in sync with _BANK_SCHEMAS
# keyed by the config-time format tag (expert_quant / moe_weight_format), not quant_format: "mxfp4" sizes the mxfp4_triton banks, "nvfp4" also covers its repacked variants
_BANK_BYTES_PER_EXPERT = {
    "bf16": lambda H, I: 3 * I * H * 2,
    "fp8_block": lambda H, I: 3 * I * H + (
        (2 * I // 128) * fp8_block_scale_pad(2 * I // 128, H // 128)
        + (H // 128) * fp8_block_scale_pad(H // 128, I // 128)
    ) * 2,
    "nvfp4": lambda H, I: 2 * I * (H // 2 + H // 16 + 4) + H * (I // 2 + I // 16 + 4),
    "mxfp4": lambda H, I: 2 * I * (H // 2 + H // 32 + 2) + H * (I // 2 + I // 32 + 2),
    "ds_fp4": lambda H, I: 2 * I * (H // 2 + H // 32) + H * (I // 2 + I // 32),
    "mxfp4_crelu2": lambda H, I: 2 * I * (H // 2 + H // 32) + H * (I // 2 + I // 32),
}

# vLLM's marlin grouped-GEMM hands the full [cache_size] slot cache as its expert
# dimension; moe_align_block_size requires round_up(experts, 32) < 1024, i.e. <= 992.
MARLIN_MAX_CACHE_SIZE = 992


def placeholder_bank(num_experts: int) -> torch.Tensor:
    """The source of a bank whose role a layer's expert kernel does not read (experts of several formats): zero bytes per row."""
    return torch.empty((num_experts, 0), dtype=torch.uint8)


def bank_layouts(sources: dict[str, list[torch.Tensor]], layer_tags: list | None = None) -> list[tuple]:
    """Each layer's layout key: its quant tag and every bank's (dtype, row shape). A slot pool holds layers of one key."""
    num_layers = len(next(iter(sources.values())))
    tags = layer_tags if layer_tags is not None else [None] * num_layers
    assert len(tags) == num_layers, (len(tags), num_layers)
    return [(tags[l], tuple((t[l].dtype, tuple(t[l].shape[1:])) for t in sources.values())) for l in range(num_layers)]


@dataclass
class OffloadMoeCache:
    num_layers: int
    num_experts: int
    cache_size: int
    device: torch.device
    cache_policy: str = "lru"
    predictor_base_policy: str = "lru"
    # exp-score tuning also applies when predictive delegates placement to exp-score.
    # Age penalty lam in score = freq * exp(-lam * token_age). Search default 0.045.
    exp_score_lam: float = 0.045
    # Tokens between integer freq >>= 1 (half-life). Search default 26.
    exp_score_decay_interval: int = 26
    prefill_overlap: bool = False
    # Prefill hit/miss split: experts already resident in the slot cache (slots
    # >= 2 * num_experts) are gathered device-side into the double buffer instead
    # of re-crossing PCIe; only the misses are H2D'd (one CUDA/HIP batch memcpy of
    # coalesced runs). Requires prefill_overlap, cache_size > 2 * num_experts and
    # the fused copy plan; silently falls back to the full-layer copy otherwise.
    prefill_hit_d2d: bool = False
    # "bf16" (default, dense expert weights) or one of the NVFP4 bank layouts:
    # "nvfp4" (native ModelOpt rows, Kernel-inference Triton kernels), "nvfp4_marlin"
    # (Marlin-tiled, vLLM W4A16 GEMM, sm_80-99) or "nvfp4_b12x" (flashinfer SM12x
    # W4A16); or "mxfp4_triton" (gpt-oss transposed split-K GEMV decode + _t grouped
    # prefill). The format names its bank layout (_BANK_SCHEMAS) and which kernels
    # may read the banks; the cache machinery itself is layout-agnostic.
    quant_format: str = "bf16"
    # Decode mode + bank layout; per-layer CPU routing is cpu_layer_ids. "gpu":
    # GPU-tiled banks, all decode on GPU (stream misses over PCIe into the slot
    # cache, GEMM on GPU). "cpu": native (CPU-readable) banks + a CPU executor;
    # decode computes experts on the CPU (the slot cache only backs the prefill
    # double buffer). "hybrid": native banks + a CPU executor + a full slot cache;
    # each layer fetches a capped subset of its misses over PCIe (``hybrid_max_fetch``
    # / ``hybrid_fetch_fraction`` below; the GPU computes those plus the hits) and the
    # CPU absorbs the overflow misses, then the partials merge. The CPU executor is
    # attached (set_cpu_executor) for cpu/hybrid, set whenever >=1 layer decodes on the CPU.
    decode_target: str = "gpu"
    # hybrid only: max experts fetched over PCIe per (layer, decode step); the rest
    # of that step's misses are computed on the CPU. 0 -> never fetch (CPU does every
    # miss, the GPU cache stays cold); large -> behaves like pure offload.
    hybrid_max_fetch: int = 1
    # hybrid only, one per MoE layer: when > 0, replaces the fixed cap with a per-step fraction -- fetch
    # ~fraction * misses experts over PCIe (rounded to whichever integer balances the
    # overlap best), the CPU computes the rest. The engine sets it to the benched
    # pcie_bw / cpu_bw ratio so the PCIe fetch and the CPU overflow GEMV take equal
    # time (perfect overlap): fetched : cpu = pcie : cpu - pcie.
    hybrid_fetch_fraction: list[float] | None = None
    # bank layout from the expert kernel (a BankSpec per role); when given it replaces the _BANK_SCHEMAS lookup and the slot cap comes from max_slots
    layout: dict | None = None
    max_slots: int | None = None
    # Deadline-aware speculative prefetch scheduler (opt-in). "none" (default)
    # preserves the existing hybrid/offload path exactly; "deadline" enables
    # slack-ordered prefetch of predicted experts on the decode boundary.
    prefetch_scheduler: str = "none"
    # Per-layer kernel layouts for experts of several formats (replaces ``layout``). The banks are the union of their roles;
    # a layer whose kernel reads no such role carries a zero-byte [num_experts, 0] uint8 placeholder (see placeholder_bank).
    layer_layouts: list[dict] | None = None
    # Each layer belongs to one pool: a contiguous slot range with its own LRU scope; pool p owns slots [sum(pool_sizes[:p]), +pool_sizes[p]). Slot ids in slot_for_id are local to the pool. None = one pool for all layers.
    pool_of_layer: list[int] | None = None
    pool_sizes: list[int] | None = None

    def __post_init__(self) -> None:
        from kernel_inference.moe.cache_policy import available_policies, create_policy

        # Stable integer id per policy (kernel/reporting code may key on it).
        # "lru" keeps 0 for backward compat; every registered policy gets an id.
        policy_ids = {"lru": 0}
        for _i, _name in enumerate(available_policies()):
            if _name not in policy_ids:
                policy_ids[_name] = len(policy_ids)
        assert (
            self.cache_policy in policy_ids
        ), f"unknown cache_policy {self.cache_policy!r}; available: {available_policies()}"
        assert self.decode_target in ("gpu", "cpu", "hybrid"), self.decode_target
        if self.layer_layouts is not None:
            assert self.layout is None, "pass layout or layer_layouts, not both"
            assert len(self.layer_layouts) == self.num_layers, (len(self.layer_layouts), self.num_layers)
            if any(spec.resident for layout in self.layer_layouts for spec in layout.values()):
                raise ValueError("experts of several formats cannot use a kernel with GPU-resident alphas (marlin, b12x)")
        elif self.layout is None:
            assert self.quant_format in _BANK_SCHEMAS, f"unknown quant_format {self.quant_format!r}"
        if self.pool_sizes is None:
            self.pool_of_layer = [0] * self.num_layers
            self.pool_sizes = [self.cache_size]
        self.pool_of_layer = list(self.pool_of_layer)
        self.pool_sizes = list(self.pool_sizes)
        assert len(self.pool_of_layer) == self.num_layers, (len(self.pool_of_layer), self.num_layers)
        assert sorted(set(self.pool_of_layer)) == list(range(len(self.pool_sizes))), self.pool_of_layer
        assert sum(self.pool_sizes) == self.cache_size and min(self.pool_sizes) > 0, (self.pool_sizes, self.cache_size)
        # Attached by the engine for decode_target == "cpu" (CpuMoeExecutor); None
        # for the GPU decode path.
        self.cpu_executor = None
        self.prediction_stager = None
        # --moe-expert-source nvme: the host banks are a RAM pool of expert slots, filled from disk on
        # demand, and every ensure maps the staged misses' src_indices to pool rows (moe/nvme_tier.py)
        self.tier = None
        # MoE layer ids whose decode runs on the CPU executor; the rest use the GPU
        # offload/PCIe path. Set by the engine after construction (empty = all-GPU,
        # all layers = the plain --moe-strategy cpu case).
        self.cpu_layer_ids: frozenset = frozenset()
        # hybrid: locked (unpinned) layers that keep slots of their own pools and fetch part of their misses through locked_fetch's pinned staging
        self.locked_hybrid: frozenset = frozenset()
        self.locked_fetch = None  # moe.locked_fetch.LockedLayerFetch, set by the engine with locked_hybrid
        # Bank row layouts, set by set_bank_sources: layouts[g][k] is (dtype, row shape) of bank k (layouts of two quant tags may be equal), layer_layout[l] is layer l's g.
        # With one (dtype, row shape) per bank a bank cache is typed [cache_size, *row]; with several, or with pads, it is a byte segment each pool views with its own layout.
        self.layouts: list[tuple[tuple[torch.dtype, tuple[int, ...]], ...]] = []
        self.layer_layout: list[int] = [0] * self.num_layers
        # _pad_bytes[g][k]: zeroed bytes after the last row of every pool and staging buffer of layout g in bank k, for kernels that read past it (16-aligned)
        self._pad_bytes: list[list[int]] = []
        self._raw_banks = False
        # num_experts floor + nvfp4_marlin slot cap, shared with the runtime-rebuild path.
        self.validate_rebuild(self.cache_size, self.pool_sizes)
        assert not self.prefill_overlap or self.cache_size >= 2 * self.num_experts, (
            "Prefill overlap borrows two full expert-layer buffers from the unified MoE "
            "cache, so cache_size must be at least 2 * num_experts "
            "(raise moe_cache_size or disable moe_prefill_overlap)"
        )
        self.cache_policy_id = policy_ids[self.cache_policy]
        self.slot_for_id = torch.full(
            (self.num_layers, self.num_experts),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        # Reverse map, in the flat id space flashlib's slot_cache works in:
        # id == layer_id * num_experts + expert, so one array replaces the (layer,
        # expert) pair and evicting a slot needs no decode.
        self.id_of_slot = torch.full(
            (self.cache_size,),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        self.usage = torch.zeros((self.cache_size,), dtype=torch.int64, device=self.device)
        self.step = torch.zeros((), dtype=torch.int64, device=self.device)
        from kernel_inference.moe.offload_kernels import _CYCLE_LFU_HALF_LIFE, cycle_lfu_state
        if _CYCLE_LFU_HALF_LIFE > 0:  # allocated here, never inside a graph capture
            self._cycle_lfu_state = cycle_lfu_state(self)
        self.active_mask = torch.zeros((self.num_experts,), dtype=torch.int32, device=self.device)
        # lru_ensure validates these against plan = min(batch * top_k, cache_size), so num_experts elements would under-size them
        plan_slots = max(self.num_experts, self.cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self._split_deferred = torch.zeros((plan_slots,), dtype=torch.int32, device=self.device)
        self._split_rows = torch.arange(plan_slots, dtype=torch.int64, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.num_indices = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # hybrid only: full missing count BEFORE the per-step fetch cap (num_indices holds
        # the capped count that copy_missing actually fetches). The difference is what the
        # CPU computes this step. Written by the hybrid ensure kernel.
        self.num_missing_full = torch.zeros((1,), dtype=torch.int64, device=self.device)
        # hybrid only: per-(layer, expert) last-active decode step (LRU on the expert), -1
        # if never active. The hybrid ensure kernel reads it to pick which capped misses to
        # fetch (most-recently active first) and bumps it for every active expert.
        self.expert_recency = torch.full(
            (self.num_layers, self.num_experts), -1, dtype=torch.int64, device=self.device
        )
        # Host source banks (one [num_experts, ...] tensor per layer, so layers can
        # carry independent host attributes -- see layer_residency) and their GPU
        # slot caches, keyed by the format's bank schema (attached by
        # set_bank_sources). The GPU slot cache stays one unified pool per bank.
        if self.layer_layouts is not None:
            self.bank_schema = tuple(dict.fromkeys(
                role for layout in self.layer_layouts for role, spec in layout.items() if not spec.resident
            ))
        elif self.layout is not None:
            self.bank_schema = tuple(role for role, spec in self.layout.items() if not spec.resident)
        else:
            self.bank_schema = _BANK_SCHEMAS[self.quant_format]
        self.bank_sources: dict[str, list[torch.Tensor]] = {}
        self.bank_caches: dict[str, torch.Tensor] = {}
        # per-layer host residency: the GPU movement paths require "pinned"; LOCKED/PAGEABLE layers decode on the CPU executor (locked_hybrid ones also from their slots) and prefill via copy_missing's pageable branch
        # _unpinned_layers is the derived id set the hot paths test against
        self.layer_residency: list[str] = []
        self._unpinned_layers: frozenset = frozenset()
        # marlin/b12x per-expert global scales ([L*E], GPU resident, see set_alphas).
        self.gate_up_alpha: torch.Tensor | None = None
        self.down_alpha: torch.Tensor | None = None
        # Opt-in decode miss-rate instrumentation. Accumulated on-device (no per-step host
        # sync); read via ``decode_miss_stats``. Graph-safe: the ``+=`` is captured into the
        # decode graph and re-executes with each replay's REAL routing (record_decode_stats
        # must be enabled before capture — see engine graph setup). The only graph artifact
        # is a one-off warm-up increment at capture time (<0.1% over a session).
        self.collect_stats = False
        # [num_layers, N_STATS] -- ensure_experts passes lru_stats[layer_id] straight to
        # the kernel, which accumulates in the same launch. The stat_* tensors below are
        # the hybrid path's: views of one buffer its kernel accumulates into the same way.
        self.lru_stats = torch.zeros(
            (self.num_layers, N_STATS), dtype=torch.int64, device=self.device
        )
        # (missing, fetched, active, calls), then the same per layer
        stat_buf = torch.zeros(4 * (self.num_layers + 1), dtype=torch.int64, device=self.device)
        self.hybrid_stats = (stat_buf[:4], stat_buf[4:])
        # hybrid only: stat_fetched counts the experts actually fetched over PCIe (<= stat_missing).
        # The CPU computes stat_missing - stat_fetched of them.
        self.stat_missing, self.stat_fetched, self.stat_active, self.stat_calls = stat_buf[:4].unbind()
        # Per-layer counterparts of the scalars above (indexed by MoE-layer id). Same
        # device-side accumulation (graph-safe: layer_id is a static index per graph node),
        # so one req's per-layer miss rate is readable via decode_miss_stats_per_layer().
        per_layer = stat_buf[4:].view(self.num_layers, 4)
        self.stat_missing_layer, self.stat_fetched_layer = per_layer[:, 0], per_layer[:, 1]
        self.stat_active_layer, self.stat_steps_layer = per_layer[:, 2], per_layer[:, 3]
        # Opt-in decode routing histogram (per layer, per expert) for cache-skew
        # analysis. Accumulated in ``ensure_experts`` from the raw expert ids before the
        # kernel rewrites them to slots. Only accurate with CUDA graphs disabled (the
        # captured graph would not re-run this host-side scatter on replay).
        self.collect_decode_freq = False
        self.decode_freq = torch.zeros(
            (self.num_layers, self.num_experts), dtype=torch.int64, device=self.device
        )
        # (per-layer sources, cache) per bank, in schema order. Every piece of cache
        # machinery that moves bank bytes (copy_missing, the prefill double buffers,
        # bank_views) iterates this list, so the slot cache is bank-count agnostic.
        # Cache-policy abstraction: bind the selected policy ONCE at construction.
        # The policy DECIDES victims; this cache EXECUTES the copy. For \"lru\" the
        # policy wraps flashlib's lru_ensure (the pre-refactor behavior, bit-identical).
        self.policy = create_policy(
            self.cache_policy,
            cache=self,
            base_policy=self.predictor_base_policy,
            lam=self.exp_score_lam,
            freq_decay_interval=self.exp_score_decay_interval,
        )
        # Opt-in decision trace (off by default): records per-step router demand,
        # hit/miss classification, hybrid GPU-vs-CPU split, victims, admits, evicts.
        self.trace_decisions = False
        self.decision_trace: list[dict] = []
        self._trace_token = 0
        # --- deadline prefetch scheduler (opt-in) ---------------------
        # Bound ONCE at construction. Disabled by default: with prefetch_scheduler
        # == "none" none of the speculative machinery runs and the hybrid/offload
        # path is byte-for-byte the pre-existing one.
        self.prefetch = None
        self.prefetch_expert_bytes = 0
        self._step_start: float | None = None
        self._decode_step_count = 0
        # Real transfer measurements queued for the adaptive capacity model;
        # always present so the measurement hooks are a strict no-op when the
        # scheduler is disabled.
        self._prefetch_measurements: list[tuple[int, float]] = []
        self._copy_measurements: list = []
        if self.prefetch_scheduler not in ("none", "", "deadline"):
            raise ValueError(
                f"unknown prefetch_scheduler {self.prefetch_scheduler!r}; "
                "expected 'none' or 'deadline'"
            )
        if self.prefetch_scheduler == "deadline":
            from kernel_inference.moe.prefetch_scheduler import (
                BandwidthLatencyEstimator,
                DeadlinePrefetchScheduler,
                PrefetchTuning,
                RuntimeTimingEstimator,
            )
            tuning = PrefetchTuning()
            self.prefetch = DeadlinePrefetchScheduler(
                tuning=tuning,
                timing=RuntimeTimingEstimator(tuning, num_layers=self.num_layers),
                latency=BandwidthLatencyEstimator(tuning),
                num_layers=self.num_layers,
                is_resident=self._prefetch_is_resident,
            )
            self._init_prefetch_capacity()
        # the pool and staging views) iterates this list, so the slot cache is bank-count agnostic.
        self.banks: list[tuple[list[torch.Tensor], torch.Tensor]] = []
        # Fused multi-bank copy descriptor (built by set_bank_sources/_build_copy_plan).
        # Source pointers are per layer (_copy_src_ptrs[layer_id] -> [num_banks] device
        # tensor); dst pointers are per pool and row bytes per layout.
        self._copy_fused_ok = False
        self._copy_blocks_per_bank = 8
        self._copy_dst_ptrs: torch.Tensor | None = None
        self._copy_dst_ptrs_pool: list[torch.Tensor] | None = None
        self._copy_src_ptrs: list[torch.Tensor] | None = None
        self._copy_feat_bytes: list[torch.Tensor] | None = None
        # The layer whose misses ensure_experts/materialize_layer staged last; consumed
        # by copy_missing to pick the per-layer source (part of the same pending-copy
        # state as evict_slots/src_indices/num_indices).
        # _pending_whole_layer records WHICH staged it: the pageable branch is only sound after materialize_layer
        self._pending_src_layer: int | None = None
        self._pending_whole_layer = False
        self._pending_fetch_cap: int | None = None  # the last hybrid ensure's cap on its fetch count
        # The two prefill staging buffers are the first 2 * _stage_bytes[k] bytes of every bank, on top of the first pools.
        # _stage_views[g][b] are buffer b's per-bank [num_experts, ...] views for layout g; _inval[b] are the global slots it overwrites.
        self._stage_bytes: list[int] = []
        self._stage_views: list[list[tuple[torch.Tensor, ...] | None]] = []
        # _stage_tails[g][b]: the pad after buffer b's rows in layout g
        self._stage_tails: list[list[list[torch.Tensor]]] = []
        self._inval: list[slice | torch.Tensor] = []
        self.prefill_copy_stream: torch.cuda.Stream | None = None
        self.prefill_begin_event: torch.cuda.Event | None = None
        self.prefill_ready_events: list[torch.cuda.Event] = []
        self.prefill_release_events: list[torch.cuda.Event] = []
        self._prefill_buffer_layer: list[int | None] = [None, None]
        self._prefill_buffer_released: list[bool] = [True, True]
        self._prefill_buffer_has_release_event: list[bool] = [False, False]
        # hit-D2D split state: pinned begin-of-chunk snapshot of slot_for_id (the
        # classification input; frozen for the chunk -- no decode runs inside one,
        # and buffer invalidation only clears slots under the staging buffers, which classify as
        # miss regardless), the lazily resolved batch-memcpy entry point (False =
        # unavailable), and row counters for cache reports.
        self._prefill_slot_snapshot: torch.Tensor | None = None
        self._prefill_snapshot_np = None
        self._prefill_hit_d2d_active = False
        self._hit_d2d_fallback_logged = False
        self._batch_memcpy = None
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self._slice_pools()

    def _pool_layout(self, pool: int) -> int:
        return self.layer_layout[self.pool_of_layer.index(pool)]

    def _bank_rows(self, k: int, layout: int, offset: int, nrows: int) -> torch.Tensor:
        """``nrows`` rows of bank ``k`` in ``layout``, starting ``offset`` bytes into the bank cache."""
        cache = self.banks[k][1]
        row = self._row_bytes[layout][k]
        if not self._raw_banks:
            first = offset // row
            return cache if first == 0 and nrows == cache.shape[0] else cache[first : first + nrows]
        dtype, shape = self.layouts[layout][k]
        return cache[offset : offset + nrows * row].view(dtype).view(nrows, *shape)

    def _bank_bytes(self, k: int, pool_sizes: list[int]) -> int:
        """Bytes of raw bank ``k``: each pool's slots and pad, plus the largest pad, so two staging buffers fit wherever two layers of slots do."""
        layouts = [self._pool_layout(p) for p in range(len(pool_sizes))]
        slots = sum(s * self._row_bytes[g][k] + self._pad_bytes[g][k] for g, s in zip(layouts, pool_sizes))
        return slots + max(pads[k] for pads in self._pad_bytes)

    def _stage_fits(self, buffers: int) -> bool:
        return all(c.numel() * c.element_size() >= buffers * s for (_, c), s in zip(self.banks, self._stage_bytes))

    def _slice_pools(self) -> None:
        E = self.num_experts
        bases = [0]
        for size in self.pool_sizes[:-1]:
            bases.append(bases[-1] + size)
        self.pool_bases = bases
        spans = list(zip(bases, self.pool_sizes))

        def cut(t: torch.Tensor, b: int, s: int) -> torch.Tensor:
            return t if s == t.shape[0] else t[b : b + s]

        self._pool_id_of_slot = [cut(self.id_of_slot, b, s) for b, s in spans]
        self._pool_usage = [cut(self.usage, b, s) for b, s in spans]
        # rows[k][p]: bytes of one slot of pool p in bank k; before the banks exist, one unit per slot with a stage of E
        if self.banks:
            rows = [[self._row_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            pads = [[self._pad_bytes[self._pool_layout(p)][k] for p in range(len(spans))] for k in range(len(self.banks))]
            stage = self._stage_bytes
        else:
            rows, pads, stage = [[1] * len(spans)], [[0] * len(spans)], [E]
        offsets = []
        for row, pad in zip(rows, pads):
            offsets.append([0])
            for s, r, d in zip(self.pool_sizes[:-1], row, pad):
                offsets[-1].append(offsets[-1][-1] + s * r + d)
        self._pool_offsets = offsets
        # local slots below this index overlap the prefill staging area in some bank; a pool's zero-byte rows (a role its kernel does not read) overlap nothing
        self._pool_stable_from = [
            max((min(max(-(-(2 * stage[k] - offsets[k][p]) // rows[k][p]), 0), s) for k in range(len(rows)) if rows[k][p]), default=0)
            for p, s in enumerate(self.pool_sizes)
        ]
        self._inval = []
        for b in range(2):
            mask = torch.zeros(self.cache_size, dtype=torch.bool)
            for k in range(len(rows)):
                lo, hi = b * stage[k], (b + 1) * stage[k]
                for p, (base, s) in enumerate(spans):
                    if not rows[k][p]:
                        continue
                    first = max((lo - offsets[k][p]) // rows[k][p], 0)
                    end = min(-(-(hi - offsets[k][p]) // rows[k][p]), s)
                    mask[base + first : base + max(first, end)] = True
            idx = mask.nonzero().flatten()
            if idx.numel() == 0 or int(idx[-1] - idx[0]) + 1 == idx.numel():
                self._inval.append(slice(int(idx[0]), int(idx[-1]) + 1) if idx.numel() else slice(0, 0))
            else:
                self._inval.append(idx.to(self.device))
        self._stage_dirty = [False, False]
        if not self.banks:
            self._pool_bank_views, self._stage_views, self._stage_tails = [], [], []
            return
        self._pool_bank_views = [
            tuple(self._bank_rows(k, self._pool_layout(p), offsets[k][p], s) for k in range(len(self.banks)))
            for p, s in enumerate(self.pool_sizes)
        ]
        self._stage_views = [
            [
                tuple(self._bank_rows(k, g, b * stage[k], E) for k in range(len(self.banks))) if self._stage_fits(b + 1) else None
                for b in range(2)
            ]
            for g in range(len(self.layouts))
        ]
        self._stage_tails = [
            [[self.banks[k][1][b * stage[k] + E * row[k] :][: pad[k]] for k in range(len(self.banks)) if pad[k] and self._stage_fits(b + 1)] for b in range(2)]
            for row, pad in zip(self._row_bytes, self._pad_bytes)
        ]

    def stage_views(self, layer_id: int, buffer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank ``[num_experts, ...]`` views of prefill staging buffer ``buffer_id`` in ``layer_id``'s layout; row == expert id."""
        views = self._stage_views[self.layer_layout[layer_id]][buffer_id]
        assert views is not None, f"the slot cache is too small for staging buffer {buffer_id}"
        return views

    def pool_state(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """``(id_of_slot, usage)`` views of the pool that serves ``layer_id``."""
        p = self.pool_of_layer[layer_id]
        return self._pool_id_of_slot[p], self._pool_usage[p]

    def pool_slots(self, layer_id: int) -> int:
        return self.pool_sizes[self.pool_of_layer[layer_id]]

    def pool_bank_views(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Per-bank slot views of the pool that serves ``layer_id``, indexed by its local slot ids."""
        assert self.banks, "set_bank_sources must register the banks first"
        return self._pool_bank_views[self.pool_of_layer[layer_id]]

    # ------------------------------------------------------------------
    # Cache-policy interface: mechanism, not decision.
    #
    # lookup()      -- classify router demand as hit/miss (pure read).
    # cache_state() -- hand the policy a read-only view of the physical cache.
    # assign_slots()-- execute the policy's victim choice (slot map install).
    # copy_missing()-- execute the H2D copies (unchanged, further below).
    #
    # The policy never touches GPU buffers, pinned memory, or CUDA streams.
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Deadline prefetch (opt-in, prefetch_scheduler == "deadline").
    #
    # Sits ABOVE the transfer path and BELOW the predictor. This class only
    # provides the two things the scheduler cannot know by itself:
    #   * residency (is (layer, expert) already on the GPU?),
    #   * the actual single-expert fetch, through the EXISTING copy plan.
    # Scheduling, deadline math, dedup and ordering live in
    # kernel_inference.moe.prefetch_scheduler and never touch GPU memory.
    # ------------------------------------------------------------------

    def _prefetch_is_resident(self, layer_id: int, expert_id: int) -> bool:
        """Host-side residency probe for the scheduler (NOT the decode hot path)."""
        return int(self.slot_for_id[layer_id, expert_id].item()) >= 0

    def _prefetch_stage(self, layer_id: int, expert_ids: list[int]) -> None:
        """Stage one deterministic fetch plan for ``expert_ids`` (layer-local).

        Reuses the cache's existing plan buffers and :meth:`copy_missing`, so
        prefetch bytes move over the same fused multi-bank H2D path as a normal
        miss -- no second transfer system. Only safe OUTSIDE CUDA-graph capture
        (prefetch_tick is called from the decode boundary, never captured).
        """
        step = int(self.step.item()) + 1
        self.step.fill_(step)
        base = layer_id * self.num_experts
        flat = self.slot_for_id.view(-1)
        taken: set[int] = set()
        n = 0
        for e in expert_ids:
            if int(flat[base + e].item()) >= 0:
                continue  # became resident since the scheduler picked it
            victim = -1
            best_key = None
            for slot in range(self.cache_size):
                if slot in taken:
                    continue
                key = (int(self.usage[slot].item()), slot)
                if best_key is None or key < best_key:
                    best_key, victim = key, slot
            if victim < 0:
                break
            taken.add(victim)
            old_id = int(self.id_of_slot[victim].item())
            if old_id >= 0:
                flat[old_id] = -1
            self.id_of_slot[victim] = base + e
            flat[base + e] = victim
            self.usage[victim] = step
            self.evict_slots[n] = victim
            self.src_indices[n] = e
            n += 1
        self.num_indices.fill_(n)
        self.num_missing_full.fill_(n)
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        if n and self.device.type == "cuda":
            # Real H2D through the existing fused copy path. On non-CUDA
            # devices (unit-test fixtures) the bookkeeping above is still
            # exercised; there is no transfer to run. Wall time around the
            # launch measures REAL transfer cost for the capacity model --
            # read on the next tick, never a blocking sync here.
            t0 = time.perf_counter()
            self.copy_missing()
            t1 = time.perf_counter()
            self._prefetch_measure(n, t0, t1)

    def _init_prefetch_capacity(self) -> None:
        """Wire the adaptive transfer-capacity model (deadline scheduler only).

        Seeds the capacity prior from the ``ki bench bw`` profile when one is
        usable for this GPU, and sizes it with this cache's real per-expert
        bytes. Real fetch measurements then replace the seed continuously.
        """
        sched = self.prefetch
        if sched is None:
            return
        cap = sched.capacity
        if cap is None:
            return
        try:
            from kernel_inference.moe.bench_profile import (
                default_profile_path,
                latest_profile_path,
                load_backend_recommendation,  # noqa: F401  (import guard: profile module present)
            )
            import torch as _torch

            uuid = _torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None
            gpu_uuid = None
            if self.device.type == "cuda":
                props = _torch.cuda.get_device_properties(self.device)
                gpu_uuid = getattr(props, "uuid", None)
            path = None
            if gpu_uuid:
                cand = default_profile_path(str(gpu_uuid))
                if os.path.isfile(cand):
                    path = cand
            if path is None:
                path = latest_profile_path()
            if path and os.path.isfile(path):
                import json as _json

                with open(path) as f:
                    prof = _json.load(f)
                prof_gpu = (prof.get("gpu") or {}).get("name")
                if prof_gpu and uuid and prof_gpu != uuid:
                    pass  # benched on another card: keep the tuning prior
                else:
                    fmt = self.quant_format
                    bench_key = {
                        "mxfp4_triton": "mxfp4_triton", "bf16": "bf16",
                        "nvfp4": "nvfp4", "fp8_block": "fp8_block", "ds_fp4": "ds_fp4",
                    }.get(fmt, fmt)
                    entry = (prof.get("dtype_kernels") or {}).get(bench_key) or {}
                    gbs = entry.get("pcie_gather_gbs")
                    if isinstance(gbs, (int, float)) and gbs > 0:
                        cap.seed_bytes_per_s = float(gbs) * 1e9
                        if cap._samples == 0:
                            cap._ema_bytes_per_s = cap.seed_bytes_per_s
        except Exception:
            pass  # capacity model stays on the tuning prior; never break serving
        self._prefetch_size_capacity()

    def _prefetch_size_capacity(self) -> None:
        """Size the capacity model with this cache's real per-expert bytes.

        Safe to call at construction (banks not yet registered -> no-op) and
        again from :meth:`set_bank_sources` once the bank geometry is known.
        """
        cap = self.prefetch.capacity if self.prefetch is not None else None
        bytes_per_expert = 0
        for per_layer, cache in getattr(self, "banks", ()) or ():
            head = per_layer[0]
            bytes_per_expert += head[0].numel() * head.element_size()
        if bytes_per_expert <= 0:
            return
        self.prefetch_expert_bytes = bytes_per_expert
        if cap is not None:
            cap.set_expert_bytes(bytes_per_expert)

    def _prefetch_measure(self, rows: int, t0: float, t1: float) -> None:
        """Queue one real transfer measurement (bytes, wall_s) for the EMA.

        The bytes are the staged rows' real byte count from the bank geometry
        (same idiom as ``cache_budget.expert_bytes_per_slot``); the wall time is
        the observed duration of the copy launch. Read at the next
        :meth:`prefetch_tick`, so the decode hot path never blocks.
        """
        if self.prefetch is None:
            return
        bytes_moved = rows * self.prefetch_expert_bytes
        wall_s = max(1e-9, t1 - t0)
        self._prefetch_measurements.append((bytes_moved, wall_s))

    def prefetch_tick(self, layer_id: int | None = None) -> int:
        """Drive the deadline scheduler: observe timing, pull urgent predictions
        and issue their fetches. Returns how many fetches were issued.

        Cheap when disabled (single attribute check) and cheap when enabled: one
        heap pop per issued item, no scans over the expert space.
        """
        sched = self.prefetch
        if sched is None:
            return 0
        import time as _time

        now = _time.monotonic()
        if self._step_start is not None:
            sched.timing.observe_step(now - self._step_start)
        self._step_start = now
        # Fold any real transfer measurements into the adaptive capacity model
        # (EMA of effective bytes/ms) BEFORE the ordering/feasibility decisions
        # below, so they price against the latest observed shared capacity.
        for bytes_moved, wall_s in getattr(self, "_prefetch_measurements", ()):
            sched.record_transfer(bytes_moved, wall_s)
        if hasattr(self, "_prefetch_measurements"):
            self._prefetch_measurements.clear()
        # Normal-path (decode miss) transfer measurements, captured as CUDA
        # event pairs around the H2D launch; read LAZILY here so the decode hot
        # path never blocks on the measurement.
        for ev0, ev1, n in getattr(self, "_copy_measurements", ()):
            try:
                if not ev0.query() or not ev1.query():
                    continue
                ms = ev0.elapsed_time(ev1)
            except Exception:
                continue
            if ms and ms > 0:
                sched.record_transfer(n * self.prefetch_expert_bytes, ms / 1e3)
        if hasattr(self, "_copy_measurements"):
            self._copy_measurements.clear()
        sched.update(now)

        ready = sched.pop_ready(now=now)
        if not ready:
            return 0
        by_layer: dict[int, list[int]] = {}
        for req in ready:
            sched.on_issued(req, now=now)
            by_layer.setdefault(req.layer_id, []).append(req.expert_id)
        for lid, experts in by_layer.items():
            self._prefetch_stage(lid, experts)
        self._decode_step_count += 1
        return len(ready)

    def prefetch_stats(self) -> dict:
        sched = self.prefetch
        if sched is None:
            return {}
        d = sched.stats.as_dict()
        d["pending"] = sched.pending_count
        d["inflight"] = sched.inflight_count
        cap = sched.capacity
        if cap is not None:
            d["capacity"] = cap.snapshot()
        return d

    def cache_state(self):
        """Read-only snapshot handed to the policy for victim selection."""
        from kernel_inference.moe.cache_policy import CacheState

        return CacheState(
            num_layers=self.num_layers,
            num_experts=self.num_experts,
            cache_size=self.cache_size,
            slot_for_id=self.slot_for_id,
            id_of_slot=self.id_of_slot,
            usage=self.usage,
            step=self.step,
        )

    def lookup(self, layer_id: int, expert_ids: torch.Tensor):
        """Classify this step's router demand: (hits_mask, misses_mask).

        Pure read of the slot map -- no mutation, no policy call. ``expert_ids``
        is the raw (pre-rewrite) id tensor, shape [K]; the masks match it.
        """
        ids = expert_ids.view(-1).long()
        slots = self.slot_for_id[layer_id][ids]
        hits = slots >= 0
        return hits, ~hits

    def assign_slots(self, layer_id: int, required_ids: torch.Tensor, victims: torch.Tensor, *, _step_advanced: bool = False):
        """Execute one layer-step's admission decision (pure mechanism).

        ``required_ids`` is the router demand for this layer (raw expert ids,
        duplicates allowed); ``victims`` is the policy's slot choice, aligned
        1:1 with the DISTINCT MISS subset of ``required_ids`` in first-seen
        order. This method:

        1. bumps the LRU usage of resident (hit) experts -- mirroring lru_ensure
           Phase 1's hit store;
        2. reads every victim's current owner BEFORE any write (the kernel's
           ``debug_barrier`` contract) and evicts them;
        3. installs each miss into its victim slot;
        4. stages the copy plan (``evict_slots`` / ``src_indices`` /
           ``num_indices``) so :meth:`copy_missing` moves exactly these rows.

        Returns ``(hits, misses, evicted, admitted)`` as layer-local expert-id
        lists, so the caller (or the decision trace) can record the outcome.

        The policy only produced the victim list; every map mutation, clock bump,
        and copy-plan write happens here. No policy ever touches these tensors.
        """
        base = layer_id * self.num_experts
        flat = self.slot_for_id.view(-1)
        seen: set[int] = set()
        uniq: list[int] = []
        for e in required_ids.view(-1).tolist():
            e = int(e)
            if e not in seen:
                seen.add(e)
                uniq.append(e)

        # --- Phase 1: split hit/miss and bump the hit usage (LRU clock) -----
        # The step advances once per admission call, exactly like lru_ensure.
        if _step_advanced:
            step = int(self.step.item())
        else:
            step = int(self.step.item()) + 1
            self.step.fill_(step)
        hits: list[int] = []
        misses: list[int] = []
        for e in uniq:
            slot = int(flat[base + e].item())
            if slot >= 0:
                hits.append(e)
                self.usage[slot] = step  # hit -> not evictable this call
            else:
                misses.append(e)

        victim_list = [int(v) for v in victims.view(-1).tolist()]
        if len(victim_list) != len(misses):
            raise ValueError(
                f"assign_slots: victims ({len(victim_list)}) must align with misses "
                f"({len(misses)}) for layer {layer_id}"
            )

        # --- Phase 2: read old owners BEFORE any map write ------------------
        old_ids = [int(self.id_of_slot[v].item()) for v in victim_list]
        evicted: list[int] = []
        for v, old in zip(victim_list, old_ids):
            if old >= 0:
                flat[old] = -1
                evicted.append(old % self.num_experts if old >= base else old)

        # --- Phase 3: install the misses -----------------------------------
        admitted: list[int] = []
        for e, v in zip(misses, victim_list):
            self.id_of_slot[v] = base + e
            flat[base + e] = v
            self.usage[v] = step
            admitted.append(e)

        # --- Phase 4: stage the copy plan for copy_missing -----------------
        n = len(misses)
        for i, (e, v) in enumerate(zip(misses, victim_list)):
            self.evict_slots[i] = v
            self.src_indices[i] = e  # layer-local expert row
        self.num_indices.fill_(n)
        self.num_missing_full.fill_(n)

        return hits, misses, evicted, admitted

    def _trace_record(
        self,
        layer_id: int,
        required,
        *,
        hits,
        misses,
        gpu_misses=None,
        cpu_misses=None,
        victims=None,
        evicted=None,
        admitted=None,
    ):
        """Append one decision-trace row (only when trace_decisions is on).

        Records FULL router demand plus the cache/hybrid classification, so a
        future predictor can distinguish "expert demanded" from "expert
        admitted": a hybrid CPU-computed miss shows up in ``required`` and
        ``cpu_misses`` but never in ``admitted``.
        """
        if not self.trace_decisions:
            return
        req = [int(x) for x in required]
        self.decision_trace.append(
            {
                "token": self._trace_token,
                "layer": layer_id,
                "required": req,
                "hits": list(hits),
                "misses": list(misses),
                "gpu_misses": None if gpu_misses is None else list(gpu_misses),
                "cpu_misses": None if cpu_misses is None else list(cpu_misses),
                "victims": [] if victims is None else [int(v) for v in victims],
                "evicted": [] if evicted is None else list(evicted),
                "admitted": [] if admitted is None else list(admitted),
            }
        )
        self._trace_token += 1

    def admit_experts(self, layer_id: int, expert_ids: torch.Tensor):
        """High-level mechanism entry: lookup -> policy -> assign, in one call.

        Explicit (non-fused) decision path: splits router demand into hits/misses,
        asks the policy for one victim per MISS, then executes the admission.
        Returns the assign_slots outcome (hits, misses, evicted, admitted). It does
        NOT rewrite expert_ids to slots and does NOT run copy_missing -- callers
        that need those do them explicitly, keeping the layers visible.

        The fused hot path (ensure_experts) skips this and lets the kernel do
        decision+install together; this method exists for tests, traces, and
        future policies that decide separately from install.
        """
        hits, misses = self.lookup(layer_id, expert_ids)
        miss_ids = [int(e) for e, m in zip(expert_ids.view(-1).tolist(), misses.tolist()) if m]
        miss_t = torch.tensor(miss_ids, dtype=torch.int32, device=expert_ids.device)
        self.step.fill_(int(self.step.item()) + 1)
        victims = self.policy.choose_victims(
            layer_id=layer_id,
            incoming_expert_ids=miss_t,
            cache_state=self.cache_state(),
        )
        out = self.assign_slots(layer_id, expert_ids, victims, _step_advanced=True)
        if self.trace_decisions:
            h, m, evicted, admitted = out
            self._trace_record(
                layer_id,
                [int(x) for x in expert_ids.view(-1).tolist()],
                hits=h,
                misses=m,
                gpu_misses=m,
                cpu_misses=[],
                victims=victims.view(-1).tolist(),
                evicted=evicted,
                admitted=admitted,
            )
        return out

    def _ensure_experts_traced(self, layer_id: int, expert_ids: torch.Tensor) -> None:
        """Offload admission through the explicit policy split, with tracing."""
        from kernel_inference.moe.cache_policy import AccessObservation

        self.policy.observe_access(AccessObservation(layer_id, expert_ids, None, None, None, None))
        required = expert_ids.view(-1).tolist()
        hits, misses = self.lookup(layer_id, expert_ids)
        hit_ids = [int(e) for e, h in zip(required, hits.tolist()) if h]
        miss_ids = [int(e) for e, m in zip(required, misses.tolist()) if m]
        # Advance the LRU clock once for this call BEFORE asking for victims:
        # lru_ensure does `step = load(step)+1` at the top of its kernel, so a
        # slot whose usage == step is a this-call hit and must not be evicted.
        self.step.fill_(int(self.step.item()) + 1)
        for expert in set(hit_ids):
            self.usage[int(self.slot_for_id[layer_id, expert])] = self.step
        miss_t = torch.tensor(miss_ids, dtype=torch.int32, device=expert_ids.device)
        victims = self.policy.choose_victims(
            layer_id=layer_id,
            incoming_expert_ids=miss_t,
            cache_state=self.cache_state(),
        )
        h, m, evicted, admitted = self.assign_slots(layer_id, expert_ids, victims, _step_advanced=True)
        # Rewrite expert_ids -> slot ids in place (the GEMM depends on this).
        flat = expert_ids.view(-1)
        base = layer_id * self.num_experts
        for i in range(flat.numel()):
            e = int(flat[i].item())
            flat[i] = int(self.slot_for_id.view(-1)[base + e].item())
        self._trace_record(
            layer_id,
            required,
            hits=h,
            misses=m,
            gpu_misses=m,
            cpu_misses=[],
            victims=victims.view(-1).tolist(),
            evicted=evicted,
            admitted=admitted,
        )

    def _ensure_experts_hybrid_traced(
        self, layer_id: int, expert_ids: torch.Tensor, max_fetch: int, fetch_fraction: float
    ) -> None:
        """Hybrid admission through the explicit policy split, with tracing.

        Mirrors ``ensure_experts_hybrid``: only the capped GPU-fetch subset is
        admitted; the overflow misses are rewritten to -1 for the CPU executor
        and are NEVER admitted to the cache.
        """
        from kernel_inference.moe.offload_kernels import _HYBRID_FETCH_BY_RECENCY
        from kernel_inference.moe.cache_policy import AccessObservation

        self.policy.observe_access(AccessObservation(layer_id, expert_ids, None, None, None, None))
        required = [int(e) for e in expert_ids.view(-1).tolist()]
        hits, misses = self.lookup(layer_id, expert_ids)
        hit_ids = [int(e) for e, h in zip(required, hits.tolist()) if h]
        miss_ids = [int(e) for e, m in zip(required, misses.tolist()) if m]

        # Bandwidth-matched cap (Q16 fixed point), same rule as the kernel.
        frac_q16 = min(1 << 16, max(0, round(fetch_fraction * (1 << 16))))
        if frac_q16 > 0:
            mcount = len(miss_ids)
            lo = (mcount * frac_q16) >> 16
            cost = lambda f: max(f * ((1 << 16) - frac_q16), (mcount - f) * frac_q16)  # noqa: E731
            cap = lo if cost(lo) <= cost(lo + 1) else lo + 1
        else:
            cap = int(max_fetch)
        num_fetch = min(len(miss_ids), cap)

        # Which misses to fetch: BY_RECENCY (most-recently-active first) else lowest id.
        if _HYBRID_FETCH_BY_RECENCY:
            rec = self.expert_recency[layer_id].tolist()
            miss_ids.sort(key=lambda e: (-rec[e], e))
        else:
            miss_ids.sort()
        gpu_misses = miss_ids[:num_fetch]
        cpu_misses = miss_ids[num_fetch:]

        self.step.fill_(int(self.step.item()) + 1)
        for expert in set(hit_ids):
            self.usage[int(self.slot_for_id[layer_id, expert])] = self.step
        miss_t = torch.tensor(gpu_misses, dtype=torch.int32, device=expert_ids.device)
        victims = self.policy.choose_victims(
            layer_id=layer_id,
            incoming_expert_ids=miss_t,
            cache_state=self.cache_state(),
        )
        h, m, evicted, admitted = self.assign_slots(
            layer_id,
            torch.tensor(hit_ids + gpu_misses, dtype=torch.int32, device=expert_ids.device),
            victims,
            _step_advanced=True,
        )
        self.num_missing_full.fill_(len(miss_ids))
        self.num_indices.fill_(len(gpu_misses))

        # Rewrite: hit/fetched -> slot id, CPU-computed overflow -> -1.
        flat = expert_ids.view(-1)
        base = layer_id * self.num_experts
        cpu_set = set(cpu_misses)
        for i in range(flat.numel()):
            e = int(flat[i].item())
            flat[i] = -1 if e in cpu_set else int(self.slot_for_id.view(-1)[base + e].item())
        # Recency bump for every active expert (mirrors the kernel's tail store).
        if _HYBRID_FETCH_BY_RECENCY:
            step = int(self.step.item())
            for e in set(required):
                self.expert_recency[layer_id, e] = step
        self._trace_record(
            layer_id,
            required,
            hits=h,
            misses=m,
            gpu_misses=gpu_misses,
            cpu_misses=cpu_misses,
            victims=victims.view(-1).tolist(),
            evicted=evicted,
            admitted=admitted,
        )

    def enable_decision_trace(self, on: bool = True) -> None:
        """Turn the per-step decision trace on/off. Off by default (zero cost)."""
        self.trace_decisions = on
        if not on:
            self.decision_trace.clear()
            self._trace_token = 0

    def set_bank_sources(
        self,
        sources: dict[str, list[torch.Tensor]],
        layer_residency: list[str] | None = None,
        layer_tags: list | None = None,
        row_tail_bytes: dict[str, list[int]] | None = None,
    ) -> None:
        """Attach the host (CPU pinned) expert source banks and allocate a GPU slot
        cache per bank, following the format's bank schema.

        Every bank is a list of ``num_layers`` tensors, one ``[num_experts, ...]``
        per layer (independent allocations, so each layer can carry its own host
        attributes); each slot cache mirrors the bank's row shape and dtype as one
        unified GPU pool. The row layouts are produced by the weight loaders /
        repackers (see ``_BANK_SCHEMAS`` and :mod:`kernel_inference.layers.quantization.moe.nvfp4`)
        -- the cache machinery is layout-agnostic and just moves rows.

        ``layer_residency`` labels each layer with a ``HostResidency`` value (default: all pinned).
        Non-pinned (LOCKED/PAGEABLE) layers have no device address: they must be in ``cpu_layer_ids`` (set BEFORE this call) and the copy plan skips their rows. Prefill moves them with ``copy_missing``'s whole-layer pageable branch, so prefill overlap is incompatible with them; ``locked_hybrid`` layers also fetch decode misses through ``locked_fetch``.

        ``layer_tags`` names each layer's quant (see :func:`bank_layouts`); layers of different tags never share a pool.

        ``row_tail_bytes`` gives, per bank and layer, how many bytes past the last row the kernel reads; every pool and staging buffer is then followed by that many zero bytes.
        """
        from kernel_inference.moe.legacy_format import canonical_role
        from kernel_inference.moe.host_banks import HostResidency

        # loaders and FTW files may still name the banks the old way (gate_up_packed, ...)
        by_role = {canonical_role(name): per_layer for name, per_layer in sources.items()}
        if set(by_role) != {canonical_role(n) for n in self.bank_schema}:
            raise AssertionError(
                f"banks {sorted(sources)} do not match the {self.quant_format!r} schema {self.bank_schema}"
            )
        sources = {name: by_role[canonical_role(name)] for name in self.bank_schema}
        residency = layer_residency or [HostResidency.PINNED.value] * self.num_layers
        assert len(residency) == self.num_layers, (len(residency), self.num_layers)
        unpinned = frozenset(
            i for i, r in enumerate(residency) if r != HostResidency.PINNED.value
        )
        if unpinned:
            if not unpinned <= self.cpu_layer_ids:
                raise ValueError(
                    f"non-pinned layers {sorted(unpinned - self.cpu_layer_ids)} are not in "
                    f"cpu_layer_ids: a layer without a device address can only decode on "
                    f"the CPU executor (set cache.cpu_layer_ids before set_bank_sources)"
                )
            if self.prefill_overlap:
                raise ValueError(
                    "prefill overlap DMAs from registered banks; it must be disabled "
                    "when any layer is LOCKED/PAGEABLE (the engine does this)"
                )
        if self.tier is not None and (unpinned or self.prefill_overlap or self.decode_target != "gpu"):
            raise ValueError("the NVMe expert tier needs GPU decode from pinned RAM slots without prefill overlap")
        self._unpinned_layers = unpinned
        self.layer_residency = list(residency)
        for name in self.bank_schema:
            per_layer = sources[name]
            assert len(per_layer) == self.num_layers, (name, len(per_layer))
            rows = self.tier.num_slots if self.tier is not None else self.num_experts
            for layer_id, source in enumerate(per_layer):
                assert source.is_contiguous(), f"bank {name!r} layer {layer_id} must be contiguous"
                assert source.size(0) == rows, (name, layer_id, source.shape)
                spec = self.layout[name] if self.layout is not None else None
                if self.layer_layouts is not None:
                    spec = self.layer_layouts[layer_id].get(name)
                    if spec is None and source.numel() != 0:
                        raise ValueError(f"layer {layer_id}'s expert kernel reads no {name!r} bank, so it takes a zero-byte placeholder")
                if spec is not None:
                    if tuple(source.shape[1:]) != tuple(spec.shape) or source.dtype != spec.dtype:
                        raise ValueError(
                            f"bank {name!r} rows are {tuple(source.shape[1:])} {source.dtype} but the expert kernel's layout "
                            f"wants {tuple(spec.shape)} {spec.dtype}; the banks were packed for another kernel"
                        )
            self.bank_sources[name] = list(per_layer)
        keys = bank_layouts(sources, layer_tags)
        unique = list(dict.fromkeys(keys))
        self.layouts = [banks for _, banks in unique]
        self.layer_layout = [unique.index(key) for key in keys]
        for p in range(len(self.pool_sizes)):
            mixed = {self.layer_layout[l] for l, q in enumerate(self.pool_of_layer) if q == p}
            assert len(mixed) == 1, f"slot pool {p} holds layers of {len(mixed)} layouts; a pool needs one"
        self._pad_bytes = [[0] * len(self.bank_schema) for _ in self.layouts]
        if row_tail_bytes is not None:
            tails = {canonical_role(name): per_layer for name, per_layer in row_tail_bytes.items()}
            for k, name in enumerate(self.bank_schema):
                for layer_id, tail in enumerate(tails[canonical_role(name)]):
                    g = self.layer_layout[layer_id]
                    self._pad_bytes[g][k] = max(self._pad_bytes[g][k], -(-tail // 16) * 16)
        self._raw_banks = len(set(self.layouts)) > 1 or any(map(any, self._pad_bytes))
        self._row_bytes = [[math.prod(shape) * dtype.itemsize for dtype, shape in layout] for layout in self.layouts]
        if self._raw_banks:
            # every pool view and staging buffer starts on a row boundary of its own layout
            assert all(r % 16 == 0 for rows in self._row_bytes for r in rows), self._row_bytes
        self._stage_bytes = [
            self.num_experts * max(rows[k] for rows in self._row_bytes) + max(pads[k] for pads in self._pad_bytes)
            for k in range(len(self.bank_schema))
        ]
        self._alloc_banks()
        if not self._stage_fits(1):
            raise ValueError(f"MoE cache of {self.cache_size} slots cannot stage one whole layer of experts")
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning("Disabling MoE prefill overlap: the slot cache cannot hold two whole layers of experts")
            self.prefill_overlap = False
        self._slice_pools()
        self._build_copy_plan()
        # bank geometry is now known: size the adaptive capacity model with the
        # real per-expert byte count (no-op when the scheduler is disabled).
        self._prefetch_size_capacity()
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()

    def _alloc_banks(self) -> None:
        for k, name in enumerate(self.bank_schema):
            if self._raw_banks:
                self.bank_caches[name] = torch.zeros(self._bank_bytes(k, self.pool_sizes), dtype=torch.uint8, device=self.device)
            else:
                dtype, shape = self.layouts[0][k]
                self.bank_caches[name] = torch.zeros((self.cache_size, *shape), dtype=dtype, device=self.device)
        self.banks = [(self.bank_sources[n], self.bank_caches[n]) for n in self.bank_schema]

    def _build_copy_plan(self) -> None:
        self._build_fused_copy_plan()
        if self.tier is not None:
            # the fused copy waits per row, so the tier can answer before its disk reads finish
            self.tier.set_early_answer(self._copy_fused_ok)
            if self.tier.decode_dma:
                self.tier.set_decode_dma_banks(self)
        if self._copy_fused_ok or self.device.type != "cuda" or not self.banks:
            return
        for k, name in enumerate(self.bank_schema):
            for rows in self._row_bytes:
                if rows[k] % 128:
                    raise RuntimeError(
                        f"MoE bank {name!r} rows are {rows[k]} bytes (not a multiple of 128): "
                        f"only the fused multi-bank copy can move them, but it is disabled"
                    )

    def _build_fused_copy_plan(self) -> None:
        """Precompute the fused multi-bank copy descriptor (base addrs + per-row bytes).

        Built once here (and on :meth:`rebuild`, which reallocates the slot caches);
        the addresses are fixed for the cache's lifetime so the descriptor tensors are
        CUDA-graph safe. Disabled (-> per-bank fallback) if any bank's row bytes or base
        address is not 16-byte aligned, or via FREETOKEN_FUSED_COPY=0.
        """
        self._copy_fused_ok = False
        self._copy_dst_ptrs = None
        self._copy_dst_ptrs_pool = None
        self._copy_src_ptrs = None
        self._copy_feat_bytes = None
        self._copy_dst_ptrs_host: list[int] = []
        self._copy_src_ptrs_host: list[list[int]] = []
        self._gather_bank_ids: list[list[int]] = []
        self._gather_feat_bytes: list[torch.Tensor | None] = []
        self._gather_stage_ptrs: list[list[torch.Tensor] | None] = []
        self._gather_pool_ptrs: list[torch.Tensor | None] = []
        if not _FUSED_COPY or self.device.type != "cuda" or not self.banks:
            return
        from kernel_inference.kernel.pinned import device_ptr

        aligned = [self._stage_bytes] + self._row_bytes + self._pool_offsets
        if any(n % 16 for ns in aligned for n in ns) or any(c.data_ptr() % 16 for _, c in self.banks):
            return  # leave fused disabled; copy_missing uses the per-bank path
        dst_ptrs = [cache.data_ptr() for _, cache in self.banks]
        layer_src_ptrs = [[] for _ in range(self.num_layers)]
        for per_layer, _ in self.banks:
            for layer_id, source in enumerate(per_layer):
                if layer_id in self._unpinned_layers:
                    # unregistered layer: no device alias exists, and the row is never consumed (CPU decode; pageable prefill)
                    # a 0 placeholder keeps the descriptor shape
                    layer_src_ptrs[layer_id].append(0)
                    continue
                if source.numel() == 0:
                    layer_src_ptrs[layer_id].append(0)  # placeholder bank: zero bytes per row, never dereferenced
                    continue
                # The kernel dereferences these on the GPU, so store each host bank's
                # device alias (== data_ptr() under UVA identity; differs on
                # Windows/WDDM).
                src_dev = device_ptr(source)
                if src_dev % 16 != 0:
                    return
                layer_src_ptrs[layer_id].append(src_dev)

        def ptrs(values: list[int]) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.int64, device=self.device)

        self._copy_dst_ptrs = ptrs(dst_ptrs)
        self._copy_dst_ptrs_pool = [
            self._copy_dst_ptrs if all(o[p] == 0 for o in self._pool_offsets)
            else ptrs([d + o[p] for d, o in zip(dst_ptrs, self._pool_offsets)])
            for p in range(len(self.pool_sizes))
        ]
        self._copy_src_ptrs = [ptrs(values) for values in layer_src_ptrs]
        self._copy_feat_bytes = [ptrs(rows) for rows in self._row_bytes]
        self._copy_dst_ptrs_host = dst_ptrs
        self._copy_src_ptrs_host = layer_src_ptrs
        # hit-D2D gather serves only the big banks; small banks are whole-layer
        # H2D entries (see _SMALL_BANK_FEAT_BYTES), so their rows never need D2D.
        # The gather copies cache rows of the layer's pool into its staging buffer, row == expert id.
        self._gather_bank_ids = [[k for k, r in enumerate(rows) if r >= _SMALL_BANK_FEAT_BYTES] for rows in self._row_bytes]
        for g, ids in enumerate(self._gather_bank_ids):
            self._gather_feat_bytes.append(ptrs([self._row_bytes[g][k] for k in ids]) if ids else None)
            self._gather_stage_ptrs.append(
                [ptrs([dst_ptrs[k] + b * self._stage_bytes[k] for k in ids]) for b in range(2)] if ids else None
            )
        for p in range(len(self.pool_sizes)):
            ids = self._gather_bank_ids[self._pool_layout(p)]
            self._gather_pool_ptrs.append(ptrs([dst_ptrs[k] + self._pool_offsets[k][p] for k in ids]) if ids else None)
        self._copy_blocks_per_bank = default_blocks_per_bank(self.device)
        self._copy_fused_ok = True

    def validate_rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Pure geometry validation of a rebuild target (no GPU side effects).

        Raises ``ValueError`` if ``cache_size`` is below the ``num_experts`` floor or
        a pool is above the expert kernel's slot cap, or the bank byte segments cannot stage one layer. Called by :meth:`rebuild` and by the engine's
        pre-teardown check, so an invalid target rejects with the old cache intact
        (no destructive free first).
        """
        if getattr(self, 'prediction_stager', None) is not None:
            raise ValueError('Restart with a new cache size when predictive staging is enabled')
        if cache_size < self.num_experts:
            raise ValueError(f"cache_size {cache_size} < num_experts {self.num_experts}")
        # decode kernels see one pool's slots, so the cap applies per pool
        largest = cache_size if pool_sizes is None else max(pool_sizes)
        what = f"moe_cache_size={cache_size}" if largest == cache_size else f"a MoE slot pool of {largest} slots"
        if self.max_slots is not None and largest > self.max_slots:
            raise ValueError(
                f"{what} exceeds the expert kernel's slot limit of {self.max_slots}; "
                f"pass --moe-cache-size {self.max_slots} or less, or let the default kernel serve the experts"
            )
        if self.layout is None and self.quant_format == "nvfp4_marlin" and largest > MARLIN_MAX_CACHE_SIZE:
            raise ValueError(
                f"{what} exceeds the marlin backend's slot limit of "
                f"{MARLIN_MAX_CACHE_SIZE} (vLLM moe_align_block_size caps padded experts at "
                "1024); reduce moe_cache_size or force --quant-backend moe.nvfp4=triton"
            )
        if self._raw_banks and pool_sizes is not None:
            for k, stage in enumerate(self._stage_bytes):
                if self._bank_bytes(k, pool_sizes) < stage:
                    raise ValueError(f"moe_cache_size={cache_size} cannot stage one whole layer of experts")

    def rebuild(self, cache_size: int, pool_sizes: list[int] | None = None) -> None:
        """Resize the GPU slot cache + bookkeeping to ``cache_size`` IN PLACE.

        Keeps the CPU/pinned ``bank_sources`` and the GPU-resident alphas; never
        reloads banks. Tears down prefill-overlap buffers first (their views alias
        the old ``bank_caches``), frees the old GPU tensors, then reallocates. Slots
        cold-start after rebuild. Object identity is preserved so attached layers and
        ``Engine.moe_offload_cache`` stay valid.
        """
        assert self.bank_sources, "set_bank_sources must run before rebuild"
        sizes = [cache_size] if pool_sizes is None else list(pool_sizes)
        assert len(sizes) == len(self.pool_sizes) and sum(sizes) == cache_size and min(sizes) > 0, (sizes, cache_size)
        self.validate_rebuild(cache_size, sizes)
        # 1. Tear down prefill-overlap (its buffer views alias the old bank_caches).
        self.prefill_copy_stream = None
        self.prefill_begin_event = None
        self.prefill_ready_events = []
        self.prefill_release_events = []
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # 2. Drop old GPU tensors (free-before-alloc).
        self.banks = []
        self.bank_caches = {}
        self._pool_bank_views = []
        self._stage_views = []
        self._stage_tails = []
        self.cache_size = cache_size
        self.pool_sizes = sizes
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
        # 3. Reallocate the slot cache from the retained host sources.
        self._alloc_banks()
        # 4. Reallocate cache_size-shaped bookkeeping; reset the slot map (cold start).
        self.slot_for_id.fill_(-1)
        self.id_of_slot = torch.full((cache_size,), -1, dtype=torch.int32, device=self.device)
        self.usage = torch.zeros((cache_size,), dtype=torch.int64, device=self.device)
        self._slice_pools()
        self._build_copy_plan()  # slot caches were reallocated -> refresh fused-copy addrs
        plan_slots = max(self.num_experts, cache_size)
        self.evict_slots = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self._split_deferred = torch.zeros((plan_slots,), dtype=torch.int32, device=self.device)
        self._split_rows = torch.arange(plan_slots, dtype=torch.int64, device=self.device)
        self.src_indices = torch.empty((plan_slots,), dtype=torch.int32, device=self.device)
        self.step.zero_()
        self.active_mask.zero_()
        self.num_indices.zero_()
        self.num_missing_full.zero_()
        self.expert_recency.fill_(-1)
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        # a rebuild is a cold start for the cache; carrying pre-rebuild hit/miss counts over would skew every post-rebuild stats report
        self.lru_stats.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()
        self.decode_freq.zero_()
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self._hit_d2d_fallback_logged = False  # geometry changed; re-log if still unusable
        # 5. Re-evaluate prefill overlap against the new size.
        if self.prefill_overlap and not self._stage_fits(2):
            logger.warning(
                f"Disabling MoE prefill overlap on rebuild: cache_size {cache_size} "
                f"cannot hold two whole layers of experts (2*num_experts {2 * self.num_experts} slots of one layout)."
            )
            self.prefill_overlap = False
        if self.prefill_overlap:
            self._init_prefill_overlap_buffers()

    def set_alphas(
        self, gate_up_alpha: torch.Tensor | None, down_alpha: torch.Tensor | None
    ) -> None:
        """Attach the marlin/b12x per-expert global scales (``[L*E]``, GPU resident).

        These are kernel-preprocessed scalars, far too small to bother offloading;
        the forward path looks them up per slot with :meth:`alphas_for_slots` /
        :meth:`alphas_for_layer` (pure device-side lookups, CUDA-graph safe).
        ``(None, None)`` is a no-op so callers can pass a format's (possibly
        absent) alphas through unconditionally.
        """
        if gate_up_alpha is None and down_alpha is None:
            return
        assert gate_up_alpha is not None and down_alpha is not None
        total = self.num_layers * self.num_experts
        assert gate_up_alpha.shape == down_alpha.shape == (total,)
        self.gate_up_alpha = gate_up_alpha.to(self.device)
        self.down_alpha = down_alpha.to(self.device)

    def set_cpu_executor(self, executor) -> None:
        """Attach the CPU MoE executor (``decode_target`` in {"cpu", "hybrid"}).

        The executor owns the persistent worker pool, the pinned activation/result
        IO buffers, and the ``cudaLaunchHostFunc`` submit/sync plumbing. It reads
        experts straight from this cache's host ``bank_sources`` (no extra copy).
        """
        assert self.decode_target in ("cpu", "hybrid"), (
            "set_cpu_executor requires decode_target in {'cpu','hybrid'}"
        )
        self.cpu_executor = executor

    def is_cpu_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id`` decodes on the CPU executor (vs the GPU offload path)."""
        return layer_id in self.cpu_layer_ids and layer_id not in self.locked_hybrid

    def is_unpinned_layer(self, layer_id: int) -> bool:
        """Whether ``layer_id``'s host banks have no device address (LOCKED/PAGEABLE): the GPU slot-gather paths cannot serve it.
        ``copy_missing`` takes the whole-layer pageable branch, which presumes materialize's position == expert id; a locked_hybrid layer's decode fetches go through ``locked_fetch`` instead."""
        return layer_id in self._unpinned_layers

    def alphas_for_slots(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Per-slot global scales for a decode call, or ``None`` when the format
        keeps no GPU-resident alphas (bf16 / triton-nvfp4). Slots of other layers
        yield garbage values, but only slots routed to -- and those belong to
        ``layer_id`` -- are ever read by the grouped GEMM."""
        if self.gate_up_alpha is None:
            return None
        id_of_slot, _ = self.pool_state(layer_id)
        idx = layer_id * self.num_experts + (
            id_of_slot.clamp(min=0).long() % self.num_experts
        )
        return self.gate_up_alpha[idx], self.down_alpha[idx]

    def alphas_for_layer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Global scales for a full-layer prefill (overlap or materialize), where
        position == expert id (contiguous slices, no gather); ``None`` when the
        format keeps no GPU-resident alphas."""
        if self.gate_up_alpha is None:
            return None
        lo = layer_id * self.num_experts
        hi = lo + self.num_experts
        return self.gate_up_alpha[lo:hi], self.down_alpha[lo:hi]

    def _init_prefill_overlap_buffers(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        self._prefill_buffer_has_release_event = [False, False]
        # the double buffers are the staging views (_slice_pools), on top of the first pools' slots
        if self.device.type == "cuda":
            self.prefill_copy_stream = torch.cuda.Stream(device=self.device)
            self.prefill_ready_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_release_events = [torch.cuda.Event() for _ in range(2)]
            self.prefill_begin_event = torch.cuda.Event()
        if self.prefill_hit_d2d and self.device.type == "cuda":
            self._prefill_slot_snapshot = torch.empty(
                (self.num_layers, self.num_experts), dtype=torch.int32, pin_memory=True
            )
            self._prefill_snapshot_np = self._prefill_slot_snapshot.numpy()
            self._prefill_hit_dst = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_src = torch.empty(
                (self.num_experts,), dtype=torch.int32, device=self.device
            )
            self._prefill_hit_num = torch.zeros((1,), dtype=torch.int64, device=self.device)

    def _invalidate_prefill_buffer(self, buffer_id: int, layer_id: int) -> None:
        """Take buffer ``buffer_id``'s slots for staging ``layer_id``."""
        slots = self._inval[buffer_id]
        old_ids = self.id_of_slot[slots]
        self.slot_for_id.view(-1)[old_ids[old_ids >= 0].long()] = -1
        self.id_of_slot[slots] = -1
        # usage=0 makes these slots the oldest, so the argmin(usage) victim selection in
        # ensure_experts evicts them first.
        self.usage[slots] = 0
        self._stage_dirty[buffer_id] = True
        # the pad may hold rows of a wider layout or of a pool
        for tail in self._stage_tails[self.layer_layout[layer_id]][buffer_id]:
            tail.zero_()

    def begin_prefill(self) -> None:
        if not self.prefill_overlap:
            return
        self._prefill_buffer_layer = [None, None]
        self._prefill_buffer_released = [True, True]
        if self.prefill_copy_stream is not None:
            # Fence this prefill's copy-stream work behind everything already enqueued
            # on the compute stream. The release/ready events only order against the
            # *previous prefill*; under overlap scheduling a new prefill can be enqueued
            # while the preceding decode batch is still running, and that decode may
            # have loaded experts into the slots the buffers borrow -- without this
            # fence the first prefetch would stomp bytes a running GEMM is reading.
            self.prefill_begin_event.record(torch.cuda.current_stream(self.device))
            self.prefill_copy_stream.wait_event(self.prefill_begin_event)
        self._prefill_hit_d2d_active = self.prefill_hit_d2d and self._hit_d2d_usable()
        if self._prefill_hit_d2d_active:
            # The copy stream is fenced behind the previous decode, so the snapshot
            # observes its final slot map; one host sync per chunk, then per-layer
            # classification is pure host math.
            with torch.cuda.stream(self.prefill_copy_stream):
                self._prefill_slot_snapshot.copy_(self.slot_for_id, non_blocking=True)
            self.prefill_copy_stream.synchronize()

    def prefetch_prefill_layer(self, layer_id: int) -> None:
        if not self.prefill_overlap or layer_id >= self.num_layers:
            return
        if layer_id < 0:
            raise ValueError(f"Invalid prefill layer id: {layer_id}")

        assert self.banks and self._stage_views

        buffer_id = layer_id % 2
        if self._prefill_buffer_layer[buffer_id] == layer_id:
            return
        if self._prefill_buffer_layer[buffer_id] is not None:
            assert self._prefill_buffer_released[buffer_id], (
                "Prefill overlap buffer is being reused before release"
            )

        def copy() -> None:
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, buffer_id)):
                view.copy_(per_layer[layer_id], non_blocking=True)

        if self._prefill_hit_d2d_active:
            self._prefetch_split(layer_id, buffer_id)
        elif self.prefill_copy_stream is None:
            copy()
        else:
            with torch.cuda.stream(self.prefill_copy_stream):
                if self._prefill_buffer_has_release_event[buffer_id]:
                    self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
                copy()
                self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

        self._prefill_buffer_layer[buffer_id] = layer_id
        self._prefill_buffer_released[buffer_id] = False

    def _hit_d2d_usable(self) -> bool:
        """Whether the hit-D2D split can serve this prefill; logs the first fallback.

        The flag is an auto-fallback optional: any unusable condition must degrade
        to the legacy full-layer copy AND say so once in the server log, so a
        configuration that silently runs the legacy path is visible.
        """
        from kernel_inference.kernel.fast_index_copy import _skip_fast_index_copy_enabled

        if self._prefill_slot_snapshot is None or self.prefill_copy_stream is None:
            reason = "prefill overlap buffers are not initialized for this device"
        elif _skip_fast_index_copy_enabled():
            reason = "FREETOKEN_SKIP_FAST_INDEX_COPY is set (the hit gather would be a no-op)"
        elif not self._copy_fused_ok:
            reason = "the fused copy plan is unavailable (bank alignment or FREETOKEN_FUSED_COPY=0)"
        elif all(stable >= s for stable, s in zip(self._pool_stable_from, self.pool_sizes)):
            reason = (
                f"cache_size {self.cache_size} leaves no hit region "
                f"(every slot lies under the prefill staging buffers of {2 * self.num_experts} experts)"
            )
        elif not self._resolve_batch_memcpy():
            reason = "batch memcpy is unavailable"  # resolve logged the specifics
        else:
            return True
        if not self._hit_d2d_fallback_logged:
            logger.warning(
                f"MoE prefill hit-D2D requested but unavailable ({reason}); "
                "falling back to full-layer copies"
            )
            self._hit_d2d_fallback_logged = True
        return False

    def _resolve_batch_memcpy(self) -> bool:
        if self._batch_memcpy is None:
            try:
                from kernel_inference.kernel.batch_memcpy import load_batch_memcpy

                self._batch_memcpy = load_batch_memcpy()
            except Exception as exc:  # noqa: BLE001 -- any build/runtime gap => legacy path
                logger.warning(f"MoE prefill hit-D2D disabled ({exc}); using full-layer copies")
                self._batch_memcpy = False
        return self._batch_memcpy is not False

    def _prefetch_split(self, layer_id: int, buffer_id: int) -> None:
        """Hit/miss-split prefetch of one expert layer into the double buffer.

        Resident experts are gathered cache -> buffer on the CURRENT stream, fully
        device-side: a one-launch compaction reads the LIVE slot_for_id row into
        fixed-shape gather indices (no host round trip), then fast_index_copy_multi
        moves the rows. Serializing the gather before this layer's GEMMs costs its
        plain duration instead of nondeterministic SM contention. Misses cross
        PCIe as ONE batch memcpy of coalesced expert-id runs on the copy
        stream, under the existing release/ready event discipline; its host-built
        run list comes from the begin-of-chunk snapshot because the batch API
        takes HOST pointer arrays. Live-vs-snapshot cannot disagree: the only
        chunk-internal writer (buffer invalidation) rewrites slots already below
        the pool's staging threshold, and those slots (and -1) are misses on both sides
        -- the buffers own those slots, so their bytes are volatile within the
        chunk. Hit and miss row sets are disjoint, so the streams need no
        ordering against each other.
        """
        import numpy as np

        from kernel_inference.kernel.fast_index_copy import fast_index_copy_multi_jit
        from kernel_inference.moe.offload_kernels import prefill_hit_compact

        E = self.num_experts
        layout = self.layer_layout[layer_id]
        pool = self.pool_of_layer[layer_id]
        snap = self._prefill_snapshot_np[layer_id]
        hit_mask = snap >= self._pool_stable_from[pool]
        self.prefill_hit_rows += int(hit_mask.sum())
        self.prefill_total_rows += E
        if self._gather_feat_bytes[layout] is not None:
            prefill_hit_compact(self, layer_id)
            # blocks_per_bank=64 vs the PCIe-tuned default of 8: HBM D2D needs the
            # wider grid (~22 GB/s per 1024-thread block on H100).
            fast_index_copy_multi_jit(
                self._gather_stage_ptrs[layout][buffer_id],
                self._gather_pool_ptrs[pool],
                self._gather_feat_bytes[layout],
                self._prefill_hit_dst,
                self._prefill_hit_src,
                self._prefill_hit_num,
                blocks_per_bank=64,
            )
        miss = np.nonzero(~hit_mask)[0]
        with torch.cuda.stream(self.prefill_copy_stream):
            if self._prefill_buffer_has_release_event[buffer_id]:
                self.prefill_copy_stream.wait_event(self.prefill_release_events[buffer_id])
            self._invalidate_prefill_buffer(buffer_id, layer_id)
            if miss.size:
                run_starts = np.concatenate(([0], np.nonzero(np.diff(miss) != 1)[0] + 1))
                starts = miss[run_starts]
                lengths = np.diff(np.concatenate((run_starts, [miss.size])))
            dst, src, nbytes = [], [], []
            for b, feat in enumerate(self._row_bytes[layout]):
                stage = self._copy_dst_ptrs_host[b] + buffer_id * self._stage_bytes[b]
                if feat == 0:
                    continue
                if feat < _SMALL_BANK_FEAT_BYTES:
                    # Whole layer as one entry, EVEN with zero misses: it keeps every
                    # batch entry above the driver's async floor and covers the hit
                    # rows the gather skips for these banks.
                    dst.append(stage)
                    src.append(self._copy_src_ptrs_host[layer_id][b])
                    nbytes.append(E * feat)
                elif miss.size:
                    dst.extend(stage + starts * feat)
                    src.extend(self._copy_src_ptrs_host[layer_id][b] + starts * feat)
                    nbytes.extend(lengths * feat)
            if dst:
                self._batch_memcpy(
                    torch.tensor(dst, dtype=torch.int64),
                    torch.tensor(src, dtype=torch.int64),
                    torch.tensor(nbytes, dtype=torch.int64),
                    torch.cuda.current_stream(self.device).cuda_stream,
                )
            self.prefill_ready_events[buffer_id].record(self.prefill_copy_stream)

    def wait_prefill_layer(self, layer_id: int) -> tuple[torch.Tensor, ...]:
        """Full-layer ``[num_experts, ...]`` bank views for ``layer_id``, one per
        registered bank in registration order: bf16 ``(gate_up, down)``; nvfp4
        marlin/b12x ``(gate_up_packed, gate_up_scale, down_packed, down_scale)``;
        nvfp4 native adds the two global banks after each scale bank."""
        assert self.prefill_overlap
        assert self._stage_views
        self.prefetch_prefill_layer(layer_id)
        buffer_id = layer_id % 2
        assert self._prefill_buffer_layer[buffer_id] == layer_id
        if self.prefill_ready_events:
            torch.cuda.current_stream(self.device).wait_event(self.prefill_ready_events[buffer_id])
        return self.stage_views(layer_id, buffer_id)

    def release_prefill_layer(self, layer_id: int) -> None:
        if layer_id == self.num_layers - 1:
            # the staged slots were invalidated and nothing registers them within the forward, so their bytes are free to clear
            for b in range(2):
                if self._stage_dirty[b]:
                    # staged rows left there may be shifted or of another quant, and kernels still read them: MMQ past a slot's last row, weight-0 routes on slot 0
                    for (_, cache), stage in zip(self.banks, self._stage_bytes):
                        cache.view(-1).view(torch.uint8)[b * stage : (b + 1) * stage].zero_()
                    self._stage_dirty[b] = False
        if not self.prefill_overlap:
            return
        buffer_id = layer_id % 2
        if self._prefill_buffer_layer[buffer_id] != layer_id:
            return
        if self.prefill_release_events:
            self.prefill_release_events[buffer_id].record(torch.cuda.current_stream(self.device))
            self._prefill_buffer_has_release_event[buffer_id] = True
        self._prefill_buffer_released[buffer_id] = True

    def ensure_experts(self, layer_id: int, expert_ids: torch.Tensor, wait: bool = True, *, dma: bool = False) -> None:
        if self.collect_decode_freq:
            # ``expert_ids`` still holds raw expert ids here (the kernel rewrites them to
            # slot ids in place), so snapshot the routing histogram before that happens.
            ids = expert_ids.reshape(-1).long()
            self.decode_freq[layer_id].scatter_add_(0, ids, torch.ones_like(ids))
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        if self.trace_decisions:
            # Explicit split path (used only when tracing): lookup -> policy ->
            # assign_slots. Produces identical state to the fused kernel but
            # leaves a decision record. NOT the production hot path.
            self._ensure_experts_traced(layer_id, expert_ids)
        else:
            # Policy decides victims AND (for LRU) installs them in one fused kernel
            # call -- identical to the pre-refactor behavior, no extra hot-path work.
            self.policy.ensure(self, layer_id, expert_ids)
        if self.tier is not None:
            if wait and not dma:
                self.tier.resolve(self, layer_id)
            else:
                self.tier.post(self, layer_id, dma=dma)

    def finish_ensure(self, layer_id: int) -> None:
        """After ``ensure_experts(..., wait=False)`` and work that leaves the cache alone: the tier's answer."""
        if self.tier is not None:
            self.tier.wait(self)

    def ensure_experts_hybrid(
        self, layer_id: int, expert_ids: torch.Tensor, weights: torch.Tensor, clamp: bool = False
    ) -> HybridRoutes:
        """Capped-fetch LRU for the hybrid backend.

        Like :meth:`ensure_experts` but assigns slots to (and schedules copies for) at
        most ``hybrid_max_fetch`` -- or ``~hybrid_fetch_fraction * misses`` when the
        fraction is set -- of this step's missing experts; the overflow misses are
        left non-resident and ``expert_ids`` is rewritten to their cache slot (hit or
        freshly fetched) or ``-1`` (overflow -> compute on the CPU). ``num_indices`` holds
        the capped fetch count (for ``copy_missing``); ``num_missing_full`` the pre-cap
        miss count (for stats). All device-side / fixed-shape, so it is CUDA-graph safe.
        Returns the routes split between GPU and CPU (:class:`kernel_inference.moe.offload_kernels.HybridRoutes`)."""
        if self.collect_decode_freq:
            ids = expert_ids.reshape(-1).long()
            self.decode_freq[layer_id].scatter_add_(0, ids, torch.ones_like(ids))
        self._pending_src_layer = layer_id
        self._pending_whole_layer = False
        if self.trace_decisions:
            # _ensure_experts_hybrid_traced predates the HybridRoutes split (weights, clamp, fetch cap)
            raise NotImplementedError("decision tracing does not cover hybrid decode; trace with decode_target='gpu'")
        fraction = self.hybrid_fetch_fraction[layer_id] if self.hybrid_fetch_fraction is not None else 0.0
        max_fetch, cap = self.hybrid_max_fetch, None
        if layer_id in self.locked_hybrid:
            # a locked layer fetches through the staging, so at most its rows per step
            (max_fetch, fraction), cap = self.locked_fetch.plan[layer_id], self.locked_fetch.max_fetch
        self._pending_fetch_cap = cap
        return self.policy.ensure_hybrid(self, layer_id, expert_ids, max_fetch, fraction, weights, clamp, cap)

    def materialize_layer(self, layer_id: int) -> None:
        from kernel_inference.moe.offload_kernels import materialize_layer

        if self.tier is not None:
            raise RuntimeError("the NVMe expert tier holds no whole layer in RAM; prefill must go through the slot cache")

        self._pending_src_layer = layer_id
        self._pending_whole_layer = True
        materialize_layer(self, layer_id)

    def reset(self) -> None:
        from kernel_inference.moe.offload_kernels import reset_cache

        reset_cache(self)
        # Per-expert recency is not cache_size-shaped, so reset_cache leaves it alone; wipe
        # it here so a new sequence starts with cold hybrid fetch priorities.
        self.expert_recency.fill_(-1)

    def reset_stats(self) -> None:
        self.prefill_hit_rows = 0
        self.prefill_total_rows = 0
        self.lru_stats.zero_()
        self.stat_missing.zero_()
        self.stat_active.zero_()
        self.stat_calls.zero_()
        self.stat_fetched.zero_()
        self.stat_missing_layer.zero_()
        self.stat_active_layer.zero_()
        self.stat_fetched_layer.zero_()
        self.stat_steps_layer.zero_()

    def record_decode_stats(self, layer_id: int) -> None:
        """No-op: ``ensure_experts`` accumulates into ``lru_stats`` inside its own launch.

        Kept so the hybrid and non-hybrid call sites stay symmetric. The previous version
        was eight torch ops per layer per step, all captured into the decode graph.
        """

    def decode_miss_stats(self) -> dict:
        if self.decode_target == "hybrid":
            active = int(self.stat_active.item())
            missing = int(self.stat_missing.item())
            calls = int(self.stat_calls.item())
        else:
            active, missing, calls = (int(x) for x in self.lru_stats.sum(0))
        fetched = int(self.stat_fetched.item())
        return {
            "layer_calls": calls,
            "active_per_layer": (active / calls) if calls else 0.0,
            "missing_per_layer": (missing / calls) if calls else 0.0,
            "miss_rate": (missing / active) if active else 0.0,
            # hybrid: how the misses split between PCIe fetch (GPU) and CPU compute.
            "fetched_per_layer": (fetched / calls) if calls else 0.0,
            "cpu_per_layer": ((missing - fetched) / calls) if calls else 0.0,
            "fetch_rate": (fetched / missing) if missing else 0.0,
            # prefill hit-D2D split: expert rows served from the cache (D2D) vs all
            # rows prefetched into the double buffer since the last reset.
            "prefill_hit_rows": self.prefill_hit_rows,
            # deadline-prefetch observability (empty dict when disabled)
            "prefetch": self.prefetch_stats(),
            "prefill_rows": self.prefill_total_rows,
            "nvme_tier": self.tier.stats() if self.tier is not None else None,
        }

    def decode_stats_line(self) -> str | None:
        """Decode stats since the last call by layer group (pinned, locked with slots, CPU-only), as one log line; zeroes the counters."""
        if self.decode_target == "hybrid":
            rows = torch.stack([self.stat_steps_layer, self.stat_active_layer, self.stat_missing_layer, self.stat_fetched_layer], 1).tolist()
        else:
            # offload copies every miss
            cols = self.lru_stats.t()
            rows = torch.stack([cols[Stat.CALLS], cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.MISS]], 1).tolist()
        self.reset_stats()
        groups = (("pinned", [l for l in range(self.num_layers) if l not in self.cpu_layer_ids]), ("locked", sorted(self.locked_hybrid)))
        parts = []
        for name, layers in groups:
            steps, active, missing, fetched = (sum(rows[l][k] for l in layers) for k in range(4))
            if steps and active:
                parts.append(
                    f"{name} {_layers(len(layers))}: hit {1 - missing / active:.1%}, per layer-step "
                    f"miss {missing / steps:.2f} fetch {fetched / steps:.2f} cpu {(missing - fetched) / steps:.2f}"
                )
        cpu_only = self.cpu_layer_ids - self.locked_hybrid
        if cpu_only:
            parts.append(f"cpu-only {_layers(len(cpu_only))}")
        return "MoE decode, " + "; ".join(parts) if parts else None

    def decode_miss_stats_per_layer(self) -> dict:
        """Per-MoE-layer realized decode stats for one (reset_stats-delimited) window.

        Requires ``collect_stats`` and the call sites passing ``layer_id``. Returns python
        lists indexed by MoE-layer id: missing/active experts per step and the realized
        miss_rate (missing/active) -- i.e. how cacheable each layer's routing actually was
        under the running LRU. Reads device tensors once (no per-step host sync)."""
        if self.decode_target == "hybrid":
            steps = self.stat_steps_layer.tolist()
            missing = self.stat_missing_layer.tolist()
            active = self.stat_active_layer.tolist()
        else:
            cols = self.lru_stats.t().tolist()
            active, missing, steps = cols[Stat.ACTIVE], cols[Stat.MISS], cols[Stat.CALLS]
        fetched = self.stat_fetched_layer.tolist()
        per_layer = []
        for L in range(self.num_layers):
            s, m, a, f = steps[L], missing[L], active[L], fetched[L]
            per_layer.append({
                "layer": L,
                "pool": self.pool_of_layer[L],
                "pool_slots": self.pool_slots(L),
                "steps": s,
                "active_per_step": (a / s) if s else 0.0,
                "missing_per_step": (m / s) if s else 0.0,
                "miss_rate": (m / a) if a else 0.0,
                "fetched_per_step": (f / s) if s else 0.0,
            })
        return {"per_layer": per_layer}

    def decode_routing_stats(self) -> dict:
        """Per-layer decode routing concentration, for cache-skew analysis.

        Uses the histogram from ``collect_decode_freq``. The ``oracle_hit`` is the best a
        per-layer LRU holding ``cache_size/num_layers`` slots could achieve on the observed
        (stationary) routing distribution -- i.e. an upper bound on hit rate that depends
        purely on how skewed routing is, independent of any LRU/LFU dynamics.
        """
        freq = self.decode_freq.float()
        total = freq.sum(dim=1)
        valid = total > 0
        if int(valid.sum()) == 0:
            return {}
        slots_per_layer = self.cache_size / self.num_layers
        C = max(1, int(round(slots_per_layer)))
        sorted_f, _ = torch.sort(freq, dim=1, descending=True)
        oracle_hit = (sorted_f[:, :C].sum(dim=1)[valid] / total[valid]).mean().item()
        ws = (freq > 0).sum(dim=1).float()
        cdf = torch.cumsum(sorted_f, dim=1) / total.clamp(min=1).unsqueeze(1)
        cover90 = ((cdf < 0.9).sum(dim=1).float() + 1)[valid]
        p = freq / total.clamp(min=1).unsqueeze(1)
        ent = -(p * p.clamp(min=1e-12).log()).sum(dim=1)[valid]
        norm_ent = (ent / torch.log(torch.tensor(float(self.num_experts)))).mean().item()
        return {
            "slots_per_layer": slots_per_layer,
            "working_set_mean": ws[valid].mean().item(),
            "working_set_max": int(ws[valid].max().item()),
            "experts_for_90pct": cover90.mean().item(),
            "oracle_hit_at_slots": oracle_hit,
            "norm_entropy": norm_ent,
        }

    def fused_fetch_plan(self, layer_id: int) -> dict | None:
        """The pending copy plan plus this layer's host-bank device addresses, for an expert GEMM that
        reads missing experts from the host and fills their slots itself; None keeps ``copy_missing``."""
        if (not _FUSED_MISS_FETCH or not self._copy_fused_ok or self.prediction_stager is not None
                or self.prefetch is not None or self.decode_target != "gpu" or self._pending_whole_layer
                or layer_id in self._unpinned_layers or self.is_cpu_layer(layer_id)):
            return None
        from kernel_inference.moe.legacy_format import canonical_role

        addrs = {canonical_role(name): addr for name, addr in zip(self.bank_schema, self._copy_src_ptrs_host[layer_id])}
        if any(not addr for addr in addrs.values()):
            return None
        return dict(src=self.src_indices, dst=self.evict_slots, num=self.num_indices,
                    gate_up=(addrs["gate_up"], addrs["gate_up_scale"], addrs["gate_up_global"]),
                    down=(addrs["down"], addrs["down_scale"], addrs["down_global"]))

    def split_copy_ok(self, layer_id: int) -> bool:
        """``copy_missing_split`` applies: the tier's early answers with the fused per-row ready copy."""
        return (_SPLIT_GEMM and self._copy_fused_ok and self.tier is not None and self.prediction_stager is None
                and not self._pending_whole_layer and layer_id not in self._unpinned_layers)

    def copy_missing_split(self, mode: int) -> None:
        """``copy_missing`` in two halves: mode 0 copies the rows already in host RAM and marks the rest deferred;
        mode 1 waits for the deferred rows and copies them."""
        from kernel_inference.kernel.fast_index_copy import fast_index_copy_multi_ready_split_jit

        layer_id = self._pending_src_layer
        fast_index_copy_multi_ready_split_jit(
            self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]], self._copy_src_ptrs[layer_id],
            self._copy_feat_bytes[self.layer_layout[layer_id]],
            self.evict_slots, self.src_indices, self.num_indices, self.tier.seq, self.tier.rows_addr,
            self._split_deferred, mode, blocks_per_bank=self._copy_blocks_per_bank)

    def deferred_route_mask(self, slots: torch.Tensor) -> torch.Tensor:
        """[T, top_k] bool: the routes whose cache slot waits for a deferred row (after ``copy_missing_split(0)``)."""
        live = (self._split_rows < self.num_indices) & (self._split_deferred != 0)
        dst = torch.where(live, self.evict_slots, -2)
        return (slots.to(torch.int32).unsqueeze(-1) == dst).any(-1)

    def copy_missing(self) -> None:
        assert self.banks, "set_bank_sources must register the banks first"
        layer_id = self._pending_src_layer
        assert layer_id is not None, "no staged misses (ensure_experts/materialize_layer first)"
        if self.prediction_stager is not None and not self._pending_whole_layer:
            self.prediction_stager.copy_demand(layer_id)
            return
        if layer_id in self._unpinned_layers:
            if not self._pending_whole_layer:
                if layer_id in self.locked_hybrid:
                    self.locked_fetch.copy(self, layer_id)
                    return
                raise RuntimeError(
                    f"layer {layer_id} is unpinned: its only copy is the whole-layer "
                    f"pageable materialize (position == expert id); ensure_experts's "
                    f"LRU slot remap cannot be honored without a device alias"
                )
            # the only copy a non-pinned layer ever needs is the non-overlap prefill materialize, which schedules the whole layer into staging buffer 0 with position == expert id -- a plain synchronous pageable H2D copy
            # never CUDA-graph captured: prefill is not captured, and decode of an unpinned layer routes to the CPU executor or, locked_hybrid, to the staged fetch above
            for (per_layer, _), view in zip(self.banks, self.stage_views(layer_id, 0)):
                view.copy_(per_layer[layer_id])
            return
        meas = self._copy_measurement_begin()
        # materialize stages rows of staging buffer 0; ensure stages slots local to the layer's pool
        whole = self._pending_whole_layer
        if self._copy_fused_ok and self.tier is not None:
            from kernel_inference.kernel.fast_index_copy import fast_index_copy_multi_ready_jit

            # the tier answered early: each row waits until its expert is in RAM (RAM hits go first)
            fast_index_copy_multi_ready_jit(
                self._copy_dst_ptrs if whole else self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]],
                self._copy_src_ptrs[layer_id],
                self._copy_feat_bytes[self.layer_layout[layer_id]],
                self.evict_slots,
                self.src_indices,
                self.num_indices,
                self.tier.seq,
                self.tier.rows_addr,
                blocks_per_bank=self._copy_blocks_per_bank,
            )
            self._copy_measurement_end(meas)
            return
        if self._copy_fused_ok:
            from kernel_inference.kernel.fast_index_copy import fast_index_copy_multi_jit

            # One launch copies the missing rows for every bank (instead of one launch per
            # bank). evict_slots/src_indices/num_indices are shared across banks;
            # src_indices holds layer-local expert rows, resolved against this layer's
            # source pointers (layer_id is a static int per captured graph node).
            fast_index_copy_multi_jit(
                self._copy_dst_ptrs if whole else self._copy_dst_ptrs_pool[self.pool_of_layer[layer_id]],
                self._copy_src_ptrs[layer_id],
                self._copy_feat_bytes[self.layer_layout[layer_id]],
                self.evict_slots,
                self.src_indices,
                self.num_indices,
                blocks_per_bank=self._copy_blocks_per_bank,
            )
            self._copy_measurement_end(meas)
            return

        from kernel_inference.kernel import fast_index_copy_jit

        views = self.stage_views(layer_id, 0) if whole else self.pool_bank_views(layer_id)
        for (per_layer, _), cache in zip(self.banks, views):
            if cache.numel() == 0:
                continue
            fast_index_copy_jit(
                cache,
                self.evict_slots,
                per_layer[layer_id],
                self.src_indices,
                self.num_indices,
            )
        self._copy_measurement_end(meas)

    def _copy_measurement_begin(self):
        """Opt-in real transfer measurement of the NORMAL miss path.

        Only constructed when the deadline prefetch scheduler is enabled
        (adaptive transfer-capacity model is active); strict no-op otherwise.
        Graph capture skips measurement because the dynamic row count needs a
        device-to-host read. Elapsed time is read at the next tick.
        """
        if (self.prefetch is None or self.device.type != "cuda"
                or torch.cuda.is_current_stream_capturing()):
            return None
        n = int(self.num_indices.item())
        if n <= 0:
            return None
        # Capture is excluded above; ordinary timing events also work on ROCm,
        # which rejects external events when they are first recorded.
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(torch.cuda.current_stream(self.device))
        return (ev0, ev1, n)

    def _copy_measurement_end(self, meas) -> None:
        if meas is None:
            return
        ev0, ev1, n = meas
        ev1.record(torch.cuda.current_stream(self.device))
        # Deferred: read at the next prefetch_tick, after the copy has landed.
        if not hasattr(self, "_copy_measurements"):
            self._copy_measurements = []
        self._copy_measurements.append((ev0, ev1, n))


def _layers(n: int) -> str:
    return f"{n} layer" if n == 1 else f"{n} layers"


def iter_offload_moe_layers(model) -> Iterator:
    from kernel_inference.layers import OffloadMoELayer, iter_moe_layers

    return (layer for layer in iter_moe_layers(model) if isinstance(layer, OffloadMoELayer))


def attach_offload_moe_cache(model, cache: OffloadMoeCache) -> list:
    layers = list(iter_offload_moe_layers(model))
    for layer in layers:
        layer.offload_cache = cache
    return layers
