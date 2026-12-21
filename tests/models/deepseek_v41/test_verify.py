"""Speculative verify on the tiny quantized model: every row of a verify step (``forward_verify`` + ``VerifyRows``) is
bit-identical to the plain decode step at its position, and what a step commits leaves the request where the plain
steps would -- whatever the drafts got wrong. Both replay modes, the Engram disk table, and a verify crossing a KV page."""

from __future__ import annotations

import pytest
import torch

from .common import requires_cuda, tiny_text_config, write_tiny_checkpoint
from .test_reference_parity import _engram_table_for, _tokens

pytestmark = requires_cuda

# (rows, leading rows right, plain steps after): row 0 is the request's own token, rows 1 .. are drafts; a draft after
# the right ones is wrong; then that many plain decode steps
SCHEDULE = [(6, 5, 0), (5, 1, 2), (4, 0, 0), (2, 1, 3), (6, 3, 1), (3, 2, 2), (6, 0, 0), (5, 4, 1), (6, 5, 2), (4, 2, 4)]


@pytest.mark.parametrize("mode", ["exact", "bounded"])
@pytest.mark.parametrize("prompt_len", [28, 300, 378])  # 28: windows not yet full; 378: verifies cross the KV page at 384
@pytest.mark.parametrize("experts", ["ram", "nvme"])  # nvme: the NVMe tier behind a GPU cache that keeps evicting
def test_verify_rows_match_plain_decode(tmp_path, mode, prompt_len, experts):
    from .harness import TinyEngine

    tensors = write_tiny_checkpoint(str(tmp_path), seed=11, quantized=True)
    text = tiny_text_config(moe_intermediate_size=256)
    prompt = _tokens(prompt_len, 1).tolist()
    steps = sum(good + 1 + plain_after for _, good, plain_after in SCHEDULE) + 1

    E = text["n_routed_experts"]
    nvme = dict(slots=2 * E + 5, cache_size=E) if experts == "nvme" else None
    engines = []

    def engine():
        eng = TinyEngine(str(tmp_path), swa_decoder_replay=mode, quantized=True, nvme=nvme)
        _engram_table_for(eng, tensors, text)
        engines.append(eng)
        return eng

    try:
        _run(engine, prompt, steps, text)
    finally:  # the tiers' reader threads must stop before their pinned pools go
        for eng in engines:
            if eng.tier is not None:
                eng.tier.close()


def _run(engine, prompt, steps, text):
    ref = engine()
    req = ref.new_request(0, prompt, max_new=steps + 8)
    tokens = [int(ref.prefill([req])[0].argmax())]
    ref.finish_prefill([req])
    plain = []  # plain[i]: the logits of the step that reads tokens[i] (at position prompt_len + i)
    for _ in range(steps):
        plain.append(ref.decode([req], [tokens[-1]])[0])
        tokens.append(int(plain[-1].argmax()))

    eng = engine()
    req = eng.new_request(0, prompt, max_new=steps + 8)
    eng.prefill([req])
    eng.finish_prefill([req])
    i = 0
    for rows, good, plain_after in SCHEDULE:
        ids = tokens[i : i + rows]
        if good + 1 < rows:
            ids[good + 1] = (ids[good + 1] + 7) % text["vocab_size"]  # a wrong draft
        logits, commit = eng.verify(req, ids)
        for r in range(good + 1):
            assert torch.equal(logits[r], plain[i + r]), (i, r)
        if good + 1 < rows:
            assert not torch.equal(logits[good + 1], plain[i + good + 1])  # the wrong draft did reach its row
        commit(good)
        i += good + 1
        for _ in range(plain_after):
            assert torch.equal(eng.decode([req], [tokens[i]])[0], plain[i]), i
            i += 1
    assert torch.equal(eng.decode([req], [tokens[i]])[0], plain[i])
