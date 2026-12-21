"""NVMe expert tier (``--moe-expert-source nvme``): the routed experts stay in the checkpoint on disk, host
RAM holds a fixed pool of expert slots, and the GPU slot cache fills from that pool.

``ExpertTier`` (``kernel/csrc/row_store/expert_tier.cpp``) owns the pool. ``resolve`` is captured into the
decode graphs right after the slot-cache ensure: it hands the layer's misses to the tier's doorbell thread,
WAITs while the thread maps each one to a RAM slot (reading it from disk when it is not resident), and
rewrites ``src_indices`` to those slots, so ``copy_missing`` and the fused fetch read the pool exactly as
they read a whole-model host bank. ``post_prefetch`` hands predicted experts to the same thread without
waiting.

A model family opts in with ``nvme_expert_pieces(config, layout)``: the checkpoint tensors that, laid end
to end, make up each bank row of one expert.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Callable

import torch

from kernel_inference.utils import init_logger

logger = init_logger(__name__)


@dataclass(frozen=True)
class ExpertPiece:
    """One checkpoint tensor copied verbatim into ``bank``'s row at ``dst_offset``."""

    bank: str
    dst_offset: int
    nbytes: int
    tensor: Callable[[int, int], str]  # (layer, expert) -> checkpoint tensor name


@dataclass(frozen=True)
class PieceSources:
    """Where every (layer, expert, piece) sits on disk: ``paths[file[i]]`` at byte ``offset[i]``."""

    paths: list[str]
    file: torch.Tensor  # int64 [layers * experts * pieces]
    offset: torch.Tensor  # int64 [layers * experts * pieces]


def _shard_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


def check_pieces(pieces: list[ExpertPiece], layout: dict[str, tuple[tuple[int, ...], torch.dtype]]) -> None:
    """Each bank row must be tiled exactly by its pieces: no gaps, no overlap."""
    for role, (shape, dtype) in layout.items():
        row = torch.Size(shape).numel() * torch.empty((), dtype=dtype).element_size()
        spans = sorted((p.dst_offset, p.dst_offset + p.nbytes) for p in pieces if p.bank == role)
        at = 0
        for lo, hi in spans:
            if lo != at:
                raise ValueError(f"bank {role!r}: pieces leave a gap or overlap at byte {at}")
            at = hi
        if at != row:
            raise ValueError(f"bank {role!r}: pieces cover {at} of {row} row bytes")
    unknown = {p.bank for p in pieces} - set(layout)
    if unknown:
        raise ValueError(f"pieces name banks outside the layout: {sorted(unknown)}")


def locate_pieces(folder: str, pieces: list[ExpertPiece], num_layers: int, num_experts: int) -> PieceSources:
    """Resolve every piece to its shard and byte offset from the safetensors headers (no tensor is read)."""
    from kernel_inference.models.loader import safetensors_weight_map

    shard_of = safetensors_weight_map(folder)
    headers: dict[str, tuple[dict, int]] = {}
    paths: list[str] = []
    path_idx: dict[str, int] = {}
    n = num_layers * num_experts * len(pieces)
    file = torch.empty(n, dtype=torch.int64)
    offset = torch.empty(n, dtype=torch.int64)
    file_np, offset_np = file.numpy(), offset.numpy()
    i = 0
    for layer in range(num_layers):
        for expert in range(num_experts):
            for piece in pieces:
                name = piece.tensor(layer, expert)
                shard = shard_of.get(name)
                if shard is None:
                    raise KeyError(f"expert tensor {name} is not in {folder}")
                if shard not in headers:
                    headers[shard] = _shard_header(os.path.join(folder, shard))
                    path_idx[shard] = len(paths)
                    paths.append(os.path.join(folder, shard))
                header, base = headers[shard]
                start, end = header[name]["data_offsets"]
                if end - start != piece.nbytes:
                    raise ValueError(f"{name} holds {end - start} bytes, its bank piece wants {piece.nbytes}")
                file_np[i] = path_idx[shard]
                offset_np[i] = base + start
                i += 1
    return PieceSources(paths, file, offset)


def mirror_pieces(sources: PieceSources, mirror: str, fraction: float, num_pieces: int) -> PieceSources:
    """Read ``fraction`` of the experts from ``mirror``, a byte-identical copy of the checkpoint folder on another
    drive (same shard names; each shard's size must match). The experts are picked by a fixed hash of their index, so
    the split is the same every run and spreads evenly over layers; an expert's pieces stay on one drive."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"mirror fraction must be in [0, 1], got {fraction}")
    mirrored = []
    for path in sources.paths:
        twin = os.path.join(mirror, os.path.basename(path))
        if not os.path.isfile(twin) or os.path.getsize(twin) != os.path.getsize(path):
            raise ValueError(f"mirror {twin} is missing or differs in size from {path}")
        mirrored.append(twin)
    n = len(sources.paths)
    expert = torch.arange(sources.file.numel(), dtype=torch.int64) // num_pieces
    # golden-ratio hash: experts in [0, fraction) of the unit interval go to the mirror
    on_mirror = ((expert.double() * 0.6180339887498949) % 1.0) < fraction
    file = torch.where(on_mirror, sources.file + n, sources.file)
    return PieceSources(sources.paths + mirrored, file, sources.offset.clone())


def stripe_pieces(sources: PieceSources, mirror: str) -> tuple[PieceSources, torch.Tensor]:
    """``sources`` with ``mirror``'s twin shards appended (as ``mirror_pieces`` checks them) and, per piece source,
    its twin's file index, for ``NvmeExpertTier.set_stripe``: every expert is then read from both drives."""
    both = mirror_pieces(sources, mirror, 0.0, 1)
    return both, sources.file + len(sources.paths)


# DeepSeek-V4.1-Flash reuse model for ram_policy="learned" (kernel/triton/expert_hint.py feature order, then the
# bias); logistic, 200-token horizon, fitted on 8 recorded prompts with an offline
# eviction study
DSV41_EVICT_WEIGHTS = [0.420561, -0.209681, 0.093243, -3.066308, 0.145048, 0.121157, 10.197103, -0.002316, 1.519698, 1.000776, -1.009164, -1.648077, -0.458114, 0.804434, 0.381757, -0.380852, 0.695876, 0.05671, 0.026324, 0.027812, -0.010313, 0.04867, -0.030277, -0.015638, -0.695864, 0.035951, -0.199225, -1.032314, 0.163601, 0.208121, 0.20194, -0.036216, -0.079115, -4.662745]

# --moe-nvme-prefetch learned: logistic "the next layer picks this router-ahead guess" over expert_hint.PREFETCH_FEATURES,
# fitted on the same prompts; reads guesses at p >= threshold
DSV41_PREFETCH_MODEL = dict(
    weights=[-1.003645, 0.875196, 0.391481, -0.263581, -0.356413, 0.102641, 0.268236, -0.082099, 0.009868],
    mu=[14.238453, -0.142451, 0.233223, 0.210729, 0.202986, -8.203862, -6.909358, 6.335259, 2.612095],
    sd=[5.94919, 0.177673, 0.103381, 0.088827, 0.091701, 1.564509, 1.889234, 1.570194, 0.538604],
    bias=-4.169004,
    threshold=0.4,
)


class NvmeExpertTier:
    """The RAM pool plus its doorbell: ``sources`` replaces a whole-model host bank in ``OffloadMoeCache``."""

    def __init__(
        self,
        sources: PieceSources,
        pieces: list[ExpertPiece],
        layout: dict[str, tuple[tuple[int, ...], torch.dtype]],
        *,
        num_layers: int,
        num_experts: int,
        num_slots: int,
        readers: int = 16,
        prefetch_cap: int = 0,
        max_prefetch: int = 16,
        prefetch_readers: int | None = None,
        chunk_bytes: int = 1 << 20,
        direct_io: bool = True,
        pin: bool = True,
        ram_policy: str = "lfu",
        decode_dma: bool = False,
    ) -> None:
        from kernel_inference.kernel import _row_store
        from kernel_inference.kernel.pinned import alloc_pinned_tensor
        from kernel_inference.kernel.triton.expert_tier import warm_doorbell
        from kernel_inference.moe.host_banks import HostBank

        check_pieces(pieces, layout)
        if decode_dma:
            if not (torch.version.hip and pin and set(layout) == {"gate_up", "gate_up_scale", "down", "down_scale"}):
                raise ValueError("decode SDMA needs ROCm and pinned native FP4 expert banks")
            if int(os.environ.get("GPU_MAX_HW_QUEUES", "4")) < 2 or os.environ.get("HSA_ENABLE_SDMA") == "0":
                raise ValueError("decode SDMA needs at least two hardware queues and SDMA enabled")
        device = torch.device("cuda", torch.cuda.current_device())
        # the doorbell kernels must not first load inside a graph capture
        warm_doorbell(device, decode_dma=decode_dma)
        self.num_layers, self.num_experts, self.num_slots = num_layers, num_experts, num_slots
        self.prefetch_cap = prefetch_cap
        self.decode_dma = decode_dma
        roles = list(layout)
        self._banks = {role: HostBank((num_slots, *shape), dtype) for role, (shape, dtype) in layout.items()}
        if pin:
            for bank in self._banks.values():
                bank.pin()
        # every layer reads the same pool: src_indices carry RAM slots, not expert ids
        self.sources = {role: [bank.tensor] * num_layers for role, bank in self._banks.items()}
        self.slot_bytes = sum(bank.tensor[0].numel() * bank.tensor.element_size() for bank in self._banks.values())

        # the doorbell (kernel/triton/expert_tier.py): tagged words, each written by one side only
        self._ready = alloc_pinned_tensor(1, dtype=torch.int64)
        self._done = alloc_pinned_tensor(1, dtype=torch.int64)
        self._req = alloc_pinned_tensor(2 + num_experts * (2 if decode_dma else 1), dtype=torch.int64)
        self._resp = alloc_pinned_tensor(num_experts, dtype=torch.int64)
        self._rows = alloc_pinned_tensor(num_experts, dtype=torch.int64)
        self._pf_flags = alloc_pinned_tensor(num_layers, dtype=torch.int64)
        self._pf_ids = alloc_pinned_tensor(num_layers, max(prefetch_cap, 1), dtype=torch.int32)
        for buf in (self._ready, self._done, self._req, self._resp, self._rows, self._pf_flags):
            buf.zero_()
        self._pf_ids.fill_(-1)
        self._dma_done = alloc_pinned_tensor(2, dtype=torch.int64).zero_() if decode_dma else None
        self._seq = torch.zeros(1, dtype=torch.int64, device=device)
        self._pf_seq = torch.zeros(num_layers, dtype=torch.int64, device=device)
        self._fence = torch.zeros(1, dtype=torch.int32, device=device)
        piece_count = len(pieces)
        self._tier = _row_store.ExpertTier(
            paths=sources.paths,
            num_layers=num_layers,
            num_experts=num_experts,
            num_slots=num_slots,
            piece_bank=[roles.index(p.bank) for p in pieces],
            piece_dst=[p.dst_offset for p in pieces],
            piece_bytes=[p.nbytes for p in pieces],
            bank_base=[self._banks[r].tensor.data_ptr() for r in roles],
            bank_row_bytes=[self._banks[r].tensor[0].numel() * self._banks[r].tensor.element_size() for r in roles],
            piece_file=sources.file,
            piece_offset=sources.offset,
            ready=self._ready.data_ptr(),
            done=self._done.data_ptr(),
            req=self._req.data_ptr(),
            resp=self._resp.data_ptr(),
            rows=self._rows.data_ptr(),
            req_cap=num_experts,
            pf_flags=[self._pf_flags[i].data_ptr() for i in range(num_layers)] if prefetch_cap else [],
            pf_ids=self._pf_ids.data_ptr(),
            pf_cap=max(prefetch_cap, 1),
            readers=readers,
            max_prefetch=max_prefetch if prefetch_cap else 0,
            prefetch_readers=prefetch_readers or max(1, readers // 2),
            chunk_bytes=chunk_bytes,
            # research baseline: FREETOKEN_NVME_PAGE_CACHE=1 reads through the OS page cache and keeps what it read
            direct_io=direct_io and os.environ.get("FREETOKEN_NVME_PAGE_CACHE") != "1",
            policy=ram_policy,
        )
        self._readers = readers
        self._piece_count = piece_count
        self._oracle = False
        self.hints = None
        if ram_policy == "learned":
            from kernel_inference.kernel.triton.expert_hint import ExpertHints

            self.hints = ExpertHints(num_layers, num_experts, DSV41_EVICT_WEIGHTS, device)
            self._tier.set_hints(self.hints.hint.data_ptr(), self.hints.w_lfu, self.hints.pos.data_ptr(),
                                 self.hints.w_pos_lfu)
            if prefetch_cap:
                model = dict(DSV41_PREFETCH_MODEL)
                if p := os.environ.get("FREETOKEN_NVME_PREFETCH_P"):  # research: threshold sweeps
                    model["threshold"] = float(p)
                self.hints.set_prefetch_model(**model)

    # ---------------- device side (captured) ----------------

    def resolve(self, cache, layer_id: int) -> None:
        """After ``ensure_experts``: rewrite the staged misses' ``src_indices`` from expert ids to RAM slots."""
        from kernel_inference.kernel.triton.expert_tier import post_request, wait_answer

        post_request(cache.src_indices, cache.num_indices, self._seq, self._fence, self._req.data_ptr(),
                     self._ready.data_ptr(), layer_id, self.num_experts)
        wait_answer(cache.src_indices, cache.num_indices, self._seq, self._done.data_ptr(), self._resp.data_ptr(),
                    self.num_experts)

    def post(self, cache, layer_id: int, *, dma: bool = False) -> None:
        """``resolve``'s first half: ring the doorbell, so the disk reads run under the work before ``wait``."""
        from kernel_inference.kernel.triton.expert_tier import post_request

        post_request(cache.src_indices, cache.num_indices, self._seq, self._fence, self._req.data_ptr(),
                     self._ready.data_ptr(), layer_id, self.num_experts, dma_dst=cache.evict_slots if dma else None)

    def set_decode_dma_banks(self, cache) -> None:
        from kernel_inference.moe.legacy_format import canonical_role

        assert self._dma_done is not None
        roles = [canonical_role(name) for name in cache.bank_schema]
        banks = [
            {role: tensor.data_ptr() for role, tensor in zip(roles, cache.pool_bank_views(layer))}
            for layer in range(self.num_layers)
        ]
        self._tier.set_decode_dma(
            self._seq.device.index, self._dma_done.data_ptr(),
            [[layer[role] for role in self._banks] for layer in banks],
            [cache.pool_slots(layer) for layer in range(self.num_layers)],
            [int(role.startswith("down")) for role in self._banks],
        )

    def wait_dma(self, stage: int) -> None:
        from kernel_inference.kernel.triton.expert_tier import wait_dma

        wait_dma(self._seq, self._dma_done[stage].data_ptr())

    def wait(self, cache) -> None:
        from kernel_inference.kernel.triton.expert_tier import wait_answer

        wait_answer(cache.src_indices, cache.num_indices, self._seq, self._done.data_ptr(), self._resp.data_ptr(),
                    self.num_experts)

    @property
    def seq(self) -> torch.Tensor:
        """The device request counter: the current request's sequence number after ``resolve``."""
        return self._seq

    @property
    def rows_addr(self) -> int:
        """Pinned int64 per request row, tagged with the request's seq once that expert is in RAM."""
        return self._rows.data_ptr()

    def set_stripe(self, twin_file: torch.Tensor, fraction: float) -> None:
        """Read ``fraction`` of every expert's chunks from its twin (``stripe_pieces``), interleaved with the
        others, so a single expert's read runs on both drives. Before the first request."""
        self._tier.set_stripe(twin_file, fraction)

    def set_early_answer(self, on: bool) -> None:
        """Answer before the disk reads finish; only for a GPU copy that waits on ``rows_addr`` per row."""
        self._tier.set_early_answer(on)

    def set_stage_ahead(self, on: bool, depth: int = 1) -> None:
        """Prefill: each layer's first prefill-sized request queues the next ``depth`` layers' missing experts as
        prefetches."""
        self._tier.set_stage_ahead(on, depth)

    def set_sweep_evict(self, on: bool) -> None:
        """During a prefill pass (prefill-sized requests, layers ascending) evict residents of the layers the pass
        has finished first; a decode step ends the pass. Only with the learned RAM policy."""
        self._tier.set_sweep_evict(on)

    def post_prefetch(self, layer_id: int, ids: torch.Tensor) -> None:
        """Hand predicted expert ids for ``layer_id`` to the tier; the GPU does not wait."""
        if not self.prefetch_cap or not 0 <= layer_id < self.num_layers:
            return
        from kernel_inference.kernel.triton.expert_tier import post_prefetch_ids

        flat = ids.reshape(-1)
        post_prefetch_ids(flat, min(flat.numel(), self.prefetch_cap), self._pf_seq[layer_id:], self._fence,
                          self._pf_ids[layer_id].data_ptr(), self._pf_flags[layer_id].data_ptr())

    @property
    def predicts(self) -> bool:
        return self.prefetch_cap > 0

    # ---------------- host side ----------------

    def raise_if_unhealthy(self) -> None:
        err = self._tier.error()
        if err:
            raise RuntimeError(f"NVMe expert tier failed; this step's expert outputs are invalid: {err}")

    def stats(self) -> dict:
        return dict(self._tier.stats())

    def reset_stats(self) -> None:
        self._tier.reset_stats()

    def trace(self) -> torch.Tensor:
        """Requests served since the last call (at most 65536): int64 rows of [seq, layer, n, disk reads,
        seen ns, answered ns], steady clock."""
        return self._tier.trace()

    def id_trace(self) -> torch.Tensor:
        """Demand keys (layer * num_experts + expert) since the last call, once ``record_ids(True)``."""
        return self._tier.id_trace()

    def record_ids(self, on: bool) -> None:
        self._tier.set_record_ids(on)

    def report(self, since: dict | None, seconds: float) -> str:
        """One log line for the counters gained since ``since`` (an earlier ``stats()``), over ``seconds``."""
        now = self.stats()
        d = {k: now[k] - (since or {}).get(k, 0) for k in now if isinstance(now[k], (int, float))}
        misses = max(d["experts"], 1)
        issued = d["prefetch_issued"]
        prefetch = (f"; prefetch {issued} issued, {d['prefetch_used'] / max(issued, 1):.0%} used, "
                    f"{d['prefetch_no_cold']} no cold slot, victims {now.get('victim_p10_50_90', '-')}"
                    if self.predicts or self._oracle else "")
        if self._oracle:
            prefetch += f", {d['oracle_mismatches']} requests off the record"
        timing = (f"{d['dma_experts']} SDMA experts; tier service {d['wait_seconds']:.1f} s" if self.decode_dma
                  else f"GPU waited {d['wait_seconds']:.1f} s")
        return (f"NVMe tier: {d['experts']} GPU misses in {seconds:.0f} s: {d['ram_hits'] / misses:.0%} from RAM, "
                f"{d['disk_reads'] / misses:.0%} read from disk, {d['waited_on_prefetch'] / misses:.0%} met a prefetch in flight"
                f"{prefetch}; disk {d['bytes_read'] / max(seconds, 1e-9) / 1e9:.2f} GB/s; "
                f"{timing}; {now['resident']}/{now['slots']} RAM slots filled")

    def record_requests(self, path: str) -> None:
        """Append every request's GPU misses to ``path`` (int64 seq, int32 layer, int32 n, int32 keys), for
        ``set_oracle``."""
        self._tier.record_to(path)

    def set_oracle(self, path: str, ahead: int, max_prefetch: int = 96, recall: float = 1.0, waste: float = 0.0) -> None:
        """Research: prefetch from ``record_requests``' file of a run of the same requests -- serving request seq
        reads the misses of seq + 1 .. seq + ``ahead`` ahead, the ceiling of any predictor at that lookahead; ``recall``
        < 1 skips that share of the right reads and ``waste`` adds that many wrong ones per request."""
        import numpy as np

        raw = np.fromfile(path, dtype=np.uint8)
        records, at = {}, 0
        while at + 16 <= raw.size:
            seq = int(raw[at : at + 8].view(np.int64)[0])
            layer, n = (int(v) for v in raw[at + 8 : at + 16].view(np.int32))
            if at + 16 + 4 * n > raw.size:
                break
            records[seq] = (layer, raw[at + 16 : at + 16 + 4 * n].view(np.int32))
            at += 16 + 4 * n
        size = max(records, default=0) + 2
        counts, layers = np.zeros(size, dtype=np.int64), np.full(size, -1, dtype=np.int32)
        for seq, (layer, keys) in records.items():
            counts[seq + 1], layers[seq] = keys.size, layer
        keys = np.concatenate([records[q][1] for q in sorted(records)]) if records else np.zeros(0, dtype=np.int32)
        self._tier.set_oracle(torch.from_numpy(np.cumsum(counts)), torch.from_numpy(keys), torch.from_numpy(layers),
                              ahead, max_prefetch, recall, waste)
        self._oracle = True
        logger.info_rank0(f"NVMe tier oracle: {len(records)} recorded requests from {path}, {ahead} ahead, "
                          f"recall {recall:g}, {waste:g} wrong reads per request")

    def slot_of(self, layer: int, expert: int) -> int:
        return int(self._tier.slot_of(layer, expert))

    def describe(self) -> str:
        return (f"{self.num_slots} RAM slots ({self.num_slots * self.slot_bytes / 2**30:.1f} GiB, "
                f"{self.num_slots / (self.num_layers * self.num_experts):.1%} of the experts), "
                f"{self._tier.io_backend()}, prediction {'on' if self.predicts else 'off'}")

    def close(self) -> None:
        self._tier.close()


__all__ = ["ExpertPiece", "NvmeExpertTier", "PieceSources", "check_pieces", "locate_pieces", "mirror_pieces",
           "stripe_pieces"]
