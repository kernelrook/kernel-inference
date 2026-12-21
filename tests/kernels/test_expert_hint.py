"""Eviction hints (kernel/triton/expert_hint.py) against a torch model of the same features."""

from __future__ import annotations

import math

import pytest
import torch

from kernel_inference.kernel.triton.expert_hint import NUM_WEIGHTS, RATES, TOP_N, ExpertHints

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

L, E, K = 3, 384, 6


class Reference:
    def __init__(self, weights):
        self.w = torch.tensor(weights, dtype=torch.float64)
        self.ema = torch.zeros(L, 3 * len(RATES), E, dtype=torch.float64)
        self.last = torch.full((L, E), -1e4, dtype=torch.float64)
        self.clock = torch.zeros(L, dtype=torch.float64)
        self.start = torch.zeros(L, dtype=torch.float64)

    def update(self, layer, logits, ids, on_gpu, prefill):
        T = logits.shape[0]
        s = torch.sqrt(torch.nn.functional.softplus(logits.double()))
        top = (s.argsort(-1, descending=True).argsort(-1) < TOP_N).double()
        pick = torch.zeros(T, E, dtype=torch.float64).scatter_(1, ids.long().cpu(), 1.0)
        self.clock[layer] += T
        if prefill:
            self.start[layer] = self.clock[layer]
        pos = torch.log1p(self.clock[layer] - self.start[layer])
        picked = pick.amax(0) > 0
        self.last[layer][picked] = self.clock[layer]
        feats = []
        for i, r in enumerate(RATES):
            keep = (1 - r) ** T
            for j, x in enumerate((s, pick, top)):
                self.ema[layer, 3 * i + j] = self.ema[layer, 3 * i + j] * keep + (1 - keep) * x.mean(0)
            feats += [self.ema[layer, 3 * i], self.ema[layer, 3 * i + 1].clamp_min(1e-4).log(),
                      self.ema[layer, 3 * i + 2].clamp_min(1e-4).log()]
        since = self.clock[layer] - self.last[layer]
        feats += [torch.log1p(since).clamp_max(10), torch.zeros(E, dtype=torch.float64),
                  (on_gpu.cpu() | picked).double(), torch.log(2 + since).clamp_max(10)]
        base = [f for i, f in enumerate(feats) if i != 13]
        feats += [pos.expand(E), torch.zeros(E, dtype=torch.float64)] + [pos * f for f in base]
        return torch.stack(feats, -1) @ self.w[:NUM_WEIGHTS] + self.w[NUM_WEIGHTS], pos


def test_hints_follow_the_reference_over_decode_and_prefill_steps():
    device = torch.device("cuda")
    g = torch.Generator().manual_seed(0)
    weights = (torch.randn(NUM_WEIGHTS + 1, generator=g) * 0.5).tolist()
    hints = ExpertHints(L, E, weights, device)
    ref = Reference(weights)
    slot_for_id = torch.full((L, E), -1, dtype=torch.int32, device=device)
    for step in range(30):
        layer = step % L
        T = 5 if step in (4, 13) else 1  # a prefill, and verify-like rows that are not one
        logits = (torch.randn(T, E, generator=g) * 2).to(device)
        ids = torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]).to(torch.int32).to(device)
        slot_for_id[layer, torch.randint(0, E, (40,), generator=g)] = 1
        want, pos = ref.update(layer, logits.cpu(), ids, slot_for_id[layer] >= 0, prefill=step == 4)
        hints.update(layer, logits, ids, slot_for_id, prefill=step == 4)
        torch.cuda.synchronize()
        got = hints.hint.view(L, E)[layer].double()
        assert torch.allclose(got, want, rtol=1e-4, atol=1e-3), (step, (got - want).abs().max().item())
        assert math.isclose(hints.pos[layer].item(), pos.item(), rel_tol=1e-5, abs_tol=1e-6)
    # layers keep separate clocks; the prefill at step 4 (layer 1) restarted its position
    assert hints.clock[:, 0].tolist() == [10.0, 18.0, 10.0]
    assert hints.clock[:, 1].tolist() == [0.0, 6.0, 0.0]
    assert (math.isclose(hints.w_lfu, weights[13]), math.isclose(hints.w_pos_lfu, weights[17])) == (True, True)


def test_prefetch_selection_follows_the_reference():
    from kernel_inference.kernel.triton.expert_hint import PREFETCH_FEATURES, PREFETCH_PER_ROW, PREFETCH_TOP

    device = torch.device("cuda")
    g = torch.Generator().manual_seed(1)
    hints = ExpertHints(L, E, [0.0] * (NUM_WEIGHTS + 1), device)
    hints.state.copy_(torch.rand(L, 13, E, generator=g).to(device))
    hints.state[:, 12] = torch.randint(0, 50, (L, E), generator=g).float().to(device)
    hints.clock[:, 0] = 60.0
    n = len(PREFETCH_FEATURES)
    w, mu, sd = torch.randn(n, generator=g), torch.randn(n, generator=g), torch.rand(n, generator=g) + 0.5
    hints.set_prefetch_model(w.tolist(), mu.tolist(), sd.tolist(), bias=-0.5, threshold=0.4)
    slot_for_id = torch.full((L, E), -1, dtype=torch.int32, device=device)
    slot_for_id[1, torch.randint(0, E, (100,), generator=g)] = 3
    T = 3
    ahead = (torch.randn(T, E, generator=g) * 2).to(device)
    bias = (torch.randn(E, generator=g) * 0.1).to(device)
    got = hints.select(1, ahead, bias, slot_for_id).view(T, PREFETCH_PER_ROW).cpu()

    st = hints.state[1].double().cpu()
    for t in range(T):
        key = torch.sqrt(torch.nn.functional.softplus(ahead[t].double().cpu())) + bias.double().cpu()
        order = key.argsort(descending=True)
        rank = torch.full((E,), float(PREFETCH_TOP), dtype=torch.float64)
        rank[order[:PREFETCH_TOP]] = torch.arange(PREFETCH_TOP, dtype=torch.float64)
        feats = torch.stack([rank, key - key[order[5]], st[0], st[6], st[9], st[7].clamp_min(1e-4).log(),
                             st[10].clamp_min(1e-4).log(), torch.log(61.0 - st[12]), torch.log1p(rank)], -1)
        p = torch.sigmoid(((feats - mu.double()) / sd.double()) @ w.double() - 0.5)
        want = (rank < PREFETCH_TOP) & (slot_for_id[1].cpu() < 0) & (p >= 0.4)
        ids = got[t][got[t] >= 0]
        assert set(ids.tolist()) == set(torch.nonzero(want).view(-1).tolist()[:PREFETCH_PER_ROW]) or (
            want.sum() > PREFETCH_PER_ROW and len(ids) == PREFETCH_PER_ROW), (t, ids, torch.nonzero(want).view(-1))
        assert want.any(), "the test should select something"


def test_a_prefill_piece_sums_its_rows_in_parallel_like_one_program():
    """Long calls split the rows into blocks; the features match the one-program kernel to fp32 rounding and the
    eviction order they give is the same."""
    import kernel_inference.kernel.triton.expert_hint as eh

    torch.manual_seed(0)
    E, L = 384, 4
    w = (torch.randn(eh.NUM_WEIGHTS + 1) * 0.1).tolist()
    par, ser = eh.ExpertHints(L, E, w, torch.device("cuda")), eh.ExpertHints(L, E, w, torch.device("cuda"))
    slot = torch.randint(-1, 5, (L, E), dtype=torch.int32, device="cuda")
    for step in range(3):
        logits = torch.randn(2048, E, device="cuda") * 3
        ids = torch.topk(logits, 6, -1).indices.to(torch.int32)
        par.update(1, logits, ids, slot, prefill=step == 0)
        saved, eh._PARALLEL_MIN_ROWS = eh._PARALLEL_MIN_ROWS, 10**9
        try:
            ser.update(1, logits, ids, slot, prefill=step == 0)
        finally:
            eh._PARALLEL_MIN_ROWS = saved
    torch.cuda.synchronize()
    torch.testing.assert_close(par.state, ser.state, atol=1e-5, rtol=1e-5)
    assert torch.equal(par.clock, ser.clock) and torch.equal(par.pos, ser.pos)
    hp, hs = par.hint.view(L, E)[1], ser.hint.view(L, E)[1]
    torch.testing.assert_close(hp, hs, atol=1e-5, rtol=1e-5)
    assert torch.equal(torch.argsort(hp), torch.argsort(hs))
