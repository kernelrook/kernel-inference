"""NVMe expert tier: pieces resolved from safetensors headers, the host doorbell protocol, eviction, prefetch,
and the captured resolve feeding the offload cache's copy."""

from __future__ import annotations

import ctypes
import json
import time
from types import SimpleNamespace

import pytest
import torch

from kernel_inference.moe.nvme_tier import ExpertPiece, NvmeExpertTier, check_pieces, locate_pieces

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU for flags and pinned memory")

L, E = 3, 8
# bank "a" row = t1 | t2, bank "b" row = t3; odd sizes keep the shard offsets unaligned
SIZES = {"t1": 1000, "t2": 3096, "t3": 5120}
LAYOUT = {"a": ((4096,), torch.uint8), "b": ((5120,), torch.uint8)}
PIECES = [
    ExpertPiece("a", 0, 1000, lambda l, e: f"layers.{l}.experts.{e}.t1"),
    ExpertPiece("a", 1000, 3096, lambda l, e: f"layers.{l}.experts.{e}.t2"),
    ExpertPiece("b", 0, 5120, lambda l, e: f"layers.{l}.experts.{e}.t3"),
]


def _value(l: int, e: int, name: str) -> torch.Tensor:
    g = torch.Generator().manual_seed(l * 1000 + e * 10 + int(name[1]))
    return torch.randint(0, 256, (SIZES[name],), dtype=torch.uint8, generator=g)


def _expected(l: int, e: int) -> dict[str, torch.Tensor]:
    return {"a": torch.cat([_value(l, e, "t1"), _value(l, e, "t2")]), "b": _value(l, e, "t3")}


@pytest.fixture
def ckpt(tmp_path):
    from safetensors.torch import save_file

    weight_map = {}
    for l in range(L):
        # a 3-byte pad tensor first, so no expert tensor starts on a page boundary
        tensors = {f"layers.{l}.pad": torch.zeros(3, dtype=torch.uint8)}
        for e in range(E):
            for name in SIZES:
                tensors[f"layers.{l}.experts.{e}.{name}"] = _value(l, e, name)
        shard = f"model-{l:05d}.safetensors"
        save_file(tensors, str(tmp_path / shard))
        weight_map.update({k: shard for k in tensors})
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    return tmp_path


def _peek(addr: int) -> int:
    return ctypes.c_int64.from_address(addr).value


def _tagged(seq: int, value: int) -> int:
    word = ((seq & 0x7FFFFFFF) << 32) | (value & 0xFFFFFFFF)
    return word - (1 << 64) if word >= 1 << 63 else word


def _request(tier: NvmeExpertTier, layer: int, ids: list[int]) -> list[int]:
    """What the captured resolve does, from the host: the request tagged with the next seq, ready := seq, wait done."""
    seq = tier._test_seq = getattr(tier, "_test_seq", 0) + 1
    words = [_tagged(seq, layer), _tagged(seq, len(ids))] + [_tagged(seq, e) for e in ids]
    tier._req[: len(words)] = torch.tensor(words, dtype=torch.int64)
    tier._ready[0] = seq
    deadline = time.monotonic() + 10
    while _peek(tier._done.data_ptr()) < seq:
        assert time.monotonic() < deadline, "tier never answered"
    tier.raise_if_unhealthy()
    answer = tier._resp[: len(ids)].tolist()
    assert all(w >> 32 == seq & 0x7FFFFFFF for w in answer), answer
    return [w & 0xFFFFFFFF for w in answer]


def _make(ckpt, slots: int, **kw) -> NvmeExpertTier:
    sources = locate_pieces(str(ckpt), PIECES, L, E)
    return NvmeExpertTier(sources, PIECES, LAYOUT, num_layers=L, num_experts=E, num_slots=slots, pin=False, **kw)


def _check_rows(tier: NvmeExpertTier, layer: int, ids: list[int], slots: list[int]) -> None:
    for e, s in zip(ids, slots):
        for role, want in _expected(layer, e).items():
            assert torch.equal(tier.sources[role][layer][s], want), (layer, e, role)


def test_pieces_must_tile_each_row():
    check_pieces(PIECES, LAYOUT)
    with pytest.raises(ValueError, match="gap or overlap"):
        check_pieces(PIECES[1:], LAYOUT)
    with pytest.raises(ValueError, match="cover"):
        check_pieces(PIECES[:2], {"a": ((4096,), torch.uint8), "b": ((5001,), torch.uint8)})


def test_locate_rejects_a_size_mismatch(ckpt):
    bad = [ExpertPiece("a", 0, 999, PIECES[0].tensor)]
    with pytest.raises(ValueError, match="holds 1000 bytes"):
        locate_pieces(str(ckpt), bad, L, E)


@pytest.mark.parametrize("direct_io, chunk_bytes", [(True, 1 << 20), (True, 4096), (False, 4096)])
def test_demand_reads_land_in_ram_slots(ckpt, direct_io, chunk_bytes):
    tier = _make(ckpt, slots=2 * E + 1, direct_io=direct_io, chunk_bytes=chunk_bytes)
    try:
        slots = _request(tier, 1, [3, 0, 7])
        assert len(set(slots)) == 3
        _check_rows(tier, 1, [3, 0, 7], slots)
        again = _request(tier, 1, [7, 3])
        assert again == [slots[2], slots[0]]
        stats = tier.stats()
        assert (stats["disk_reads"], stats["ram_hits"], stats["requests"]) == (3, 2, 2)
        assert _request(tier, 2, []) == []
    finally:
        tier.close()


@pytest.mark.parametrize("policy", ["lfu", "lru", "learned"])
def test_eviction_keeps_every_response_correct(ckpt, policy):
    tier = _make(ckpt, slots=2 * E + 1, ram_policy=policy)
    try:
        g = torch.Generator().manual_seed(0)
        for step in range(60):
            layer = step % L
            ids = torch.randperm(E, generator=g)[: 1 + step % E].tolist()
            slots = _request(tier, layer, ids)
            assert len(set(slots)) == len(ids)
            _check_rows(tier, layer, ids, slots)
        stats = tier.stats()
        assert stats["resident"] == 2 * E + 1 and stats["disk_reads"] > 2 * E + 1
    finally:
        tier.close()


@pytest.mark.parametrize("policy, kept", [("lfu", True), ("lru", False)])
def test_lfu_keeps_an_often_demanded_expert_through_scans(ckpt, policy, kept):
    # the pool only sees GPU misses: an expert demanded again and again must outlive scans of one-off experts
    tier = _make(ckpt, slots=2 * E + 1, ram_policy=policy)
    try:
        others = [(l, e) for l in range(L) for e in range(E) if (l, e) != (0, 0)]
        g = torch.Generator().manual_seed(1)
        for _ in range(4):
            for _ in range(3):
                _request(tier, 0, [0])
            for i in torch.randperm(len(others), generator=g)[: 2 * E + 2].tolist():
                _request(tier, *[[x] if j else x for j, x in enumerate(others[i])])
        assert (tier.slot_of(0, 0) >= 0) == kept
    finally:
        tier.close()


def test_learned_policy_evicts_the_lowest_hint(ckpt):
    # hints outweigh demand counts here: a twice-demanded expert with a low hint goes first, a never-again
    # demanded one with a high hint survives every scan
    tier = _make(ckpt, slots=2 * E + 1, ram_policy="learned")
    try:
        hint = tier.hints.hint.view(L, E)
        hint[0, 0], hint[0, 1] = 100.0, -100.0
        _request(tier, 0, [0])
        _request(tier, 0, [1])
        _request(tier, 0, [1])
        for e in range(2, E):
            _request(tier, 0, [e])
        _request(tier, 1, list(range(E)))
        _request(tier, 2, [0, 1])  # 18 experts in 17 slots: the first eviction
        assert tier.slot_of(0, 1) < 0 and tier.slot_of(0, 2) >= 0
        for l in (1, 2, 1, 2):
            _request(tier, l, list(range(E)))
        assert tier.slot_of(0, 0) >= 0
        assert ", learned, " in tier.describe()
    finally:
        tier.close()


def test_the_last_response_survives_until_the_next_doorbell(ckpt):
    tier = _make(ckpt, slots=2 * E + 2, prefetch_cap=E, max_prefetch=1)
    try:
        first = _request(tier, 0, list(range(E)))
        # prefetches between doorbells may only take slots outside the last response
        for l in (1, 2):
            tier._pf_ids[l, :E] = torch.arange(E, dtype=torch.int32)
            tier._pf_flags[l] = 1
        time.sleep(0.2)
        _check_rows(tier, 0, list(range(E)), first)
    finally:
        tier.close()


def test_prefetched_experts_serve_the_next_request(ckpt):
    tier = _make(ckpt, slots=4 * E, prefetch_cap=4, max_prefetch=8)
    try:
        _request(tier, 0, [1])
        tier._pf_ids[2, :4] = torch.tensor([5, 6, -1, 6], dtype=torch.int32)
        tier._pf_flags[2] = 1
        deadline = time.monotonic() + 5
        while tier.slot_of(2, 5) < 0 or tier.slot_of(2, 6) < 0:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        slots = _request(tier, 2, [6, 5, 4])
        _check_rows(tier, 2, [6, 5, 4], slots)
        stats = tier.stats()
        assert (stats["prefetch_issued"], stats["prefetch_used"], stats["disk_reads"]) == (2, 2, 2)
    finally:
        tier.close()


def test_oracle_replays_a_recorded_run_as_prefetch(ckpt, tmp_path):
    """A run's recorded requests, replayed as an oracle two requests ahead: every later request finds its experts
    read ahead, every prefetch gets used, and the responses stay right."""
    g = torch.Generator().manual_seed(3)
    schedule = [(i % L, torch.randperm(E, generator=g)[: 1 + i % 3].tolist()) for i in range(30)]
    record = tmp_path / "requests.bin"
    first = _make(ckpt, slots=4 * E)
    try:
        first.record_requests(str(record))
        for layer, ids in schedule:
            _check_rows(first, layer, ids, _request(first, layer, ids))
        recorded = first.stats()
    finally:
        first.close()

    replay = _make(ckpt, slots=4 * E)
    try:
        replay.set_oracle(str(record), ahead=2, max_prefetch=8)
        for layer, ids in schedule:
            time.sleep(0.005)  # the GPU computes between requests: the prefetches land
            _check_rows(replay, layer, ids, _request(replay, layer, ids))
        stats = replay.stats()
    finally:
        replay.close()
    assert stats["oracle_mismatches"] == 0
    assert stats["prefetch_issued"] > 0 and stats["prefetch_used"] == stats["prefetch_issued"]
    assert stats["disk_reads"] < recorded["disk_reads"]
    assert stats["disk_reads"] + stats["prefetch_issued"] == recorded["disk_reads"]  # the same reads, just earlier


def test_a_noisy_oracle_skips_right_reads_and_adds_wrong_ones(ckpt, tmp_path):
    """recall < 1 leaves some of the recorded misses to demand reads; waste reads experts nobody asked for."""
    g = torch.Generator().manual_seed(5)
    schedule = [(i % L, torch.randperm(E, generator=g)[:2].tolist()) for i in range(40)]
    record = tmp_path / "requests.bin"
    first = _make(ckpt, slots=4 * E)
    try:
        first.record_requests(str(record))
        for layer, ids in schedule:
            _request(first, layer, ids)
    finally:
        first.close()

    def replay(**kw):
        tier = _make(ckpt, slots=4 * E)
        try:
            tier.set_oracle(str(record), ahead=1, max_prefetch=8, **kw)
            for layer, ids in schedule:
                time.sleep(0.005)
                _check_rows(tier, layer, ids, _request(tier, layer, ids))
            return tier.stats()
        finally:
            tier.close()

    perfect, half, wasteful = replay(), replay(recall=0.5), replay(waste=1.0)
    assert half["prefetch_issued"] < perfect["prefetch_issued"] and half["disk_reads"] > perfect["disk_reads"]
    assert half["prefetch_used"] == half["prefetch_issued"]
    assert wasteful["prefetch_issued"] > wasteful["prefetch_used"] >= perfect["prefetch_used"] - 2


def _gpu_cache(tier: NvmeExpertTier):
    from kernel_inference.layers.quantization.moe.base import BankSpec
    from kernel_inference.moe.offload_cache import OffloadMoeCache

    layout = {role: BankSpec(shape, dtype) for role, (shape, dtype) in LAYOUT.items()}
    cache = OffloadMoeCache(num_layers=L, num_experts=E, cache_size=E, device=torch.device("cuda", torch.cuda.current_device()),
                            layout=layout)
    cache.tier = tier
    cache.set_bank_sources(tier.sources)
    return cache


def _check_gpu_rows(cache, layer: int, ids: list[int], slots: list[int]) -> None:
    for e, s in zip(ids, slots):
        for role, want in _expected(layer, e).items():
            assert torch.equal(cache.bank_caches[role][s].cpu(), want), (layer, e, role)


def test_resolve_feeds_copy_missing_eager_and_captured(ckpt):
    # 17 RAM slots for 24 experts and 8 GPU slots: replays keep recycling both
    tier = NvmeExpertTier(locate_pieces(str(ckpt), PIECES, L, E), PIECES, LAYOUT, num_layers=L, num_experts=E,
                          num_slots=2 * E + 1)
    try:
        cache = _gpu_cache(tier)
        device = cache.device
        topk = torch.tensor([[2, 5]], dtype=torch.int32, device=device)
        cache.ensure_experts(1, topk)
        cache.copy_missing()
        torch.cuda.synchronize()
        _check_gpu_rows(cache, 1, [2, 5], topk.view(-1).tolist())

        graphs, inputs = [], []
        stream = torch.cuda.Stream()
        for layer in range(L):
            ids = torch.zeros((1, 2), dtype=torch.int32, device=device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream):
                with torch.cuda.graph(graph, stream=stream):
                    cache.ensure_experts(layer, ids)
                    cache.copy_missing()
            graphs.append(graph)
            inputs.append(ids)
        g = torch.Generator().manual_seed(1)
        for step in range(48):
            layer = step % L
            want = torch.randperm(E, generator=g)[:2].tolist()
            inputs[layer].copy_(torch.tensor([want], dtype=torch.int32))
            graphs[layer].replay()
            torch.cuda.synchronize()
            tier.raise_if_unhealthy()
            _check_gpu_rows(cache, layer, want, inputs[layer].view(-1).tolist())
        assert tier.stats()["disk_reads"] > 2 * E + 1
    finally:
        tier.close()


def test_captured_prediction_reaches_the_tier(ckpt):
    tier = NvmeExpertTier(locate_pieces(str(ckpt), PIECES, L, E), PIECES, LAYOUT, num_layers=L, num_experts=E,
                          num_slots=4 * E, prefetch_cap=2, max_prefetch=4)
    try:
        pred = torch.zeros((1, 2), dtype=torch.int64, device=torch.device("cuda", torch.cuda.current_device()))
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                tier.post_prefetch(2, pred)
        for want in ([3, 6], [1, 7]):
            pred.copy_(torch.tensor([want]))
            graph.replay()
            torch.cuda.synchronize()
            deadline = time.monotonic() + 5
            while any(tier.slot_of(2, e) < 0 for e in want):
                assert time.monotonic() < deadline, tier.stats()
                time.sleep(0.001)
            for e in want:
                for role, expected in _expected(2, e).items():
                    assert torch.equal(tier.sources[role][2][tier.slot_of(2, e)], expected)
    finally:
        tier.close()


def test_captured_resolves_do_not_stall(ckpt):
    # a request flag left in L2 held each resolve until an unrelated writeback: ~36 ms, ~18 us once flushed
    tier = _make(ckpt, slots=L * E)
    try:
        cache = SimpleNamespace(src_indices=torch.zeros(E, dtype=torch.int32, device="cuda"),
                                num_indices=torch.zeros(1, dtype=torch.int64, device="cuda"))
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                for _ in range(10):
                    for layer in range(L):
                        tier.resolve(cache, layer)
        graph.replay()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        per_resolve = (time.perf_counter() - t0) / (3 * 10 * L)
        assert per_resolve < 2e-3, f"{per_resolve * 1e3:.1f} ms per captured resolve"
    finally:
        tier.close()


def test_back_to_back_captured_layers_keep_their_requests(ckpt):
    # each layer stages fresh ids into the shared src_indices right after the previous layer's answer was
    # fetched back into it: an answer landing late (an H2D copy node did) turned the next request into slots
    tier = _make(ckpt, slots=L * E)
    try:
        rounds, k = 12, 3
        g = torch.Generator().manual_seed(0)
        table = torch.stack([torch.randperm(E, generator=g)[:k] for _ in range(rounds * L)]).to(torch.int32).cuda()
        out = torch.full((rounds * L, k), -1, dtype=torch.int32, device="cuda")
        cache = SimpleNamespace(src_indices=torch.zeros(E, dtype=torch.int32, device="cuda"),
                                num_indices=torch.full((1,), k, dtype=torch.int64, device="cuda"))
        graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            with torch.cuda.graph(graph, stream=stream):
                for i in range(rounds * L):
                    cache.src_indices[:k].copy_(table[i])
                    tier.resolve(cache, i % L)
                    out[i].copy_(cache.src_indices[:k])
        for _ in range(3):
            graph.replay()
            torch.cuda.synchronize()
            tier.raise_if_unhealthy()
            got = out.cpu()
            for i, ids in enumerate(table.cpu().tolist()):
                for e, slot in zip(ids, got[i].tolist()):
                    assert tier.slot_of(i % L, e) == slot, (i, e, slot)
    finally:
        tier.close()


def test_report_counts_the_window(ckpt):
    tier = _make(ckpt, slots=2 * E + 1)
    try:
        _request(tier, 0, [1, 2])
        since = tier.stats()
        _request(tier, 0, [1, 2, 3, 4])
        line = tier.report(since, 2.0)
        assert "4 GPU misses" in line and "50% from RAM" in line and "50% read from disk" in line
    finally:
        tier.close()


def test_a_prefill_sized_request_stages_the_next_layer(ckpt):
    """With stage-ahead on, the first request of a layer that asks for at least half of its experts (a prefill piece)
    queues the next layer's missing experts: they serve the next layer from RAM. A decode-sized request stages
    nothing, and a second request of the same layer does not stage again."""
    tier = _make(ckpt, slots=3 * E + 1)
    try:
        tier.set_stage_ahead(True)
        _request(tier, 0, [0, 1])  # decode-sized: no staging
        assert tier.stats()["staged"] == 0
        _request(tier, 0, list(range(E // 2, E)))  # prefill-sized: stages layer 1
        assert tier.stats()["staged"] == E
        _request(tier, 0, list(range(E)))  # same layer again: nothing new
        assert tier.stats()["staged"] == E
        deadline = time.monotonic() + 10
        while tier.stats()["resident"] < 2 * E:
            assert time.monotonic() < deadline, "staged reads never landed"
            time.sleep(0.01)
        reads = tier.stats()["disk_reads"]
        slots = _request(tier, 1, list(range(E)))
        _check_rows(tier, 1, list(range(E)), slots)
        stats = tier.stats()
        assert stats["disk_reads"] == reads and stats["prefetch_used"] == E  # all served by the staged reads
    finally:
        tier.close()


def test_stage_depth_queues_several_layers_ahead(ckpt):
    """depth 2: a layer-0 prefill-sized request stages layers 1 and 2; both then serve from RAM."""
    tier = _make(ckpt, slots=3 * E + 1)
    try:
        tier.set_stage_ahead(True, 2)
        _request(tier, 0, list(range(E // 2, E)))
        assert tier.stats()["staged"] == 2 * E
        deadline = time.monotonic() + 10
        while tier.stats()["resident"] < E // 2 + 2 * E:
            assert time.monotonic() < deadline, "staged reads never landed"
            time.sleep(0.01)
        reads = tier.stats()["disk_reads"]
        for layer in (1, 2):
            _check_rows(tier, layer, list(range(E)), _request(tier, layer, list(range(E))))
        assert tier.stats()["disk_reads"] == reads
    finally:
        tier.close()


def test_mirror_pieces_sends_a_fixed_share_of_experts_to_the_copy(tmp_path):
    import pytest

    from kernel_inference.moe.nvme_tier import PieceSources, mirror_pieces

    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    for d in (a, b):
        (d / "s1.safetensors").write_bytes(b"x" * 64)
        (d / "s2.safetensors").write_bytes(b"y" * 32)
    experts, pieces = 1000, 3
    file = torch.arange(experts * pieces) % 2
    offset = torch.arange(experts * pieces) * 8
    src = PieceSources([str(a / "s1.safetensors"), str(a / "s2.safetensors")], file, offset)
    out = mirror_pieces(src, str(b), 0.35, pieces)
    assert out.paths[2:] == [str(b / "s1.safetensors"), str(b / "s2.safetensors")]
    assert torch.equal(out.offset, offset) and torch.equal(out.file % 2, file)
    on_mirror = (out.file >= 2).view(experts, pieces)
    assert (on_mirror.all(1) | ~on_mirror.any(1)).all()  # an expert's pieces stay on one drive
    assert abs(on_mirror[:, 0].float().mean().item() - 0.35) < 0.02
    assert torch.equal(mirror_pieces(src, str(b), 0.0, pieces).file, file)
    (b / "s2.safetensors").write_bytes(b"y" * 31)
    with pytest.raises(ValueError, match="differs in size"):
        mirror_pieces(src, str(b), 0.35, pieces)


@pytest.mark.parametrize("sweep", [True, False])
def test_a_prefill_pass_evicts_the_layers_it_has_finished_first(ckpt, sweep):
    """Layer 2's residents are the learned policy's cheapest victims, layer 0's its dearest. During a prefill pass
    (prefill-sized requests, layers ascending) sweep eviction takes layer 0's -- finished, not read again by this
    pass -- and keeps layer 2's, which the pass is about to reach. Without it the learned policy takes layer 2's."""
    tier = _make(ckpt, slots=2 * E + 1, ram_policy="learned")
    try:
        tier.set_sweep_evict(sweep)
        hint = tier.hints.hint.view(L, E)
        hint[0], hint[2] = 100.0, -100.0
        _request(tier, 2, [0, 1, 2])  # decode-sized: resident, no pass
        _request(tier, 0, list(range(E)))  # the pass starts: 11 of 17 slots used
        _check_rows(tier, 1, list(range(E)), _request(tier, 1, list(range(E))))  # needs 2 evictions
        kept = [tier.slot_of(2, e) >= 0 for e in (0, 1, 2)]
        if sweep:
            assert all(kept) and tier.stats()["sweep_evictions"] == 2
        else:
            assert not all(kept) and tier.stats()["sweep_evictions"] == 0
        _request(tier, 0, [3])  # a decode step (a smaller layer): the pass is over
        assert tier.stats()["sweep_evictions"] == (2 if sweep else 0)
    finally:
        tier.close()


@pytest.mark.parametrize("fraction", [0.0, 0.5, 1.0])
def test_a_striped_expert_reads_its_chunks_from_both_drives(ckpt, tmp_path_factory, fraction):
    from safetensors.torch import save_file

    from kernel_inference.moe.nvme_tier import stripe_pieces

    # the "mirror" holds every expert tensor inverted, so each byte shows which drive it came from
    twin = tmp_path_factory.mktemp("twin")
    for l in range(L):
        tensors = {f"layers.{l}.pad": torch.zeros(3, dtype=torch.uint8)}
        for e in range(E):
            for name in SIZES:
                tensors[f"layers.{l}.experts.{e}.{name}"] = 255 - _value(l, e, name)
        save_file(tensors, str(twin / f"model-{l:05d}.safetensors"))
    sources, twin_file = stripe_pieces(locate_pieces(str(ckpt), PIECES, L, E), str(twin))
    tier = NvmeExpertTier(sources, PIECES, LAYOUT, num_layers=L, num_experts=E, num_slots=2 * E + 1, pin=False,
                          chunk_bytes=4096)
    tier.set_stripe(twin_file, fraction)
    try:
        slots = _request(tier, 2, [5, 1])
        # 4 chunks per expert in queue order: t1, t2, t3[:4096], t3[4096:]; fraction f sends chunk k to the twin
        # when floor((k + 1) f) > floor(k f)
        on_twin = [int((k + 1) * fraction) > int(k * fraction) for k in range(4)]
        for e, s in zip([5, 1], slots):
            parts = [_value(2, e, "t1"), _value(2, e, "t2"), _value(2, e, "t3")[:4096], _value(2, e, "t3")[4096:]]
            parts = [255 - p if t else p for p, t in zip(parts, on_twin)]
            assert torch.equal(tier.sources["a"][2][s], torch.cat(parts[:2]))
            assert torch.equal(tier.sources["b"][2][s], torch.cat(parts[2:]))
        assert sum(on_twin) == round(4 * fraction)
    finally:
        tier.close()
