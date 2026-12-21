"""The NVMe expert tier on the tiny quantized model: experts read from the checkpoint through a RAM pool too small
for the model and a one-layer GPU cache give the same logits as the whole model in RAM, with and without the
next-layer prediction."""

from __future__ import annotations

import pytest
import torch

from .common import N_LAYERS, VOCAB, requires_cuda, write_tiny_checkpoint
from .harness import TinyEngine

pytestmark = requires_cuda

E = 8


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("dsv41-tiny-fp4")
    write_tiny_checkpoint(str(folder), quantized=True)
    return str(folder)


def _run(engine: TinyEngine, prompt: list[int], steps: int) -> list[torch.Tensor]:
    req = engine.new_request(0, prompt, max_new=steps + 1)
    logits = [engine.prefill([req])]
    engine.finish_prefill([req])
    for _ in range(steps):
        token = int(logits[-1][0].argmax())
        logits.append(engine.decode([req], [token]))
    return logits


@pytest.mark.parametrize(("prefetch", "decode_dma"), [
    (False, False),
    (True, False),
    pytest.param(False, True, marks=pytest.mark.skipif(not torch.version.hip, reason="decode SDMA requires ROCm")),
])
def test_tier_matches_ram_banks(checkpoint, prefetch, decode_dma):
    g = torch.Generator().manual_seed(3)
    prompt = torch.randint(3, VOCAB, (200,), generator=g).tolist()
    ram = TinyEngine(checkpoint, quantized=True)
    want = _run(ram, prompt, 24)
    # 21 RAM slots for 48 experts: the pool keeps evicting
    tiered = TinyEngine(checkpoint, quantized=True,
                        nvme=dict(slots=2 * E + 5, cache_size=E, prefetch=prefetch, decode_dma=decode_dma))
    try:
        got = _run(tiered, prompt, 24)
        tiered.tier.raise_if_unhealthy()
        for step, (a, b) in enumerate(zip(want, got)):
            assert torch.equal(a, b), step
        stats = tiered.tier.stats()
        assert stats["disk_reads"] > 2 * E + 5 and stats["resident"] == 2 * E + 5
        if prefetch:
            assert stats["prefetch_issued"] > 0
        if decode_dma:
            assert stats["dma_experts"] > 0
            layers = tiered.model.model.layers.op_list
            baseline = ram.model.model.layers.op_list
            x = torch.randn(1, tiered.args.dim, device="cuda", dtype=torch.bfloat16)
            ids = torch.empty((1, tiered.args.n_activated_experts), dtype=torch.int32, device="cuda")
            weights = torch.full_like(ids, 0.5, dtype=torch.float32)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = [layer.ffn.experts._decode_routed(x, weights, ids.clone()) for layer in layers]
            for pair in ([0, 1], [3, 5], [6, 7], [0, 1]):
                ids.copy_(torch.tensor([pair], dtype=torch.int32))
                graph.replay()
                for layer, out in zip(baseline, outputs):
                    want = layer.ffn.experts._decode_routed(x, weights, ids.clone())
                    assert torch.equal(out, want)
                tiered.tier.raise_if_unhealthy()
    finally:
        tiered.tier.close()
    assert N_LAYERS * E > 2 * E + 5
