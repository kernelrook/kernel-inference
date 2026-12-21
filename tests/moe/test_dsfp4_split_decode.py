"""The two-pass ds_fp4 decode (ready routes, then the deferred ones) has the one-pass bits."""

import pytest
import torch

import kernel_inference.moe.fused_ds_fp4 as ds

S, H, I, TOP_K = 64, 1024, 512, 6
LIMIT = 7.0

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _case(T, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def u8(*shape, low=0, high=256):
        return torch.randint(low, high, shape, dtype=torch.uint8, generator=g).cuda()

    banks = (u8(S, 2 * I, H // 2), u8(S, 2 * I, H // 32, low=118, high=134), u8(S, H, I // 2),
             u8(S, H, I // 32, low=118, high=134))
    x = (torch.randn(T, H, dtype=torch.bfloat16, generator=g) * 0.1).cuda()
    # verify rows share slots, as MTP rows do
    pool = torch.randperm(S, generator=g)[: TOP_K + 3]
    slots = torch.stack([pool[torch.randperm(len(pool), generator=g)[:TOP_K]] for _ in range(T)])
    slots = slots.to(torch.int32).cuda().contiguous()
    w = torch.rand(T, TOP_K, generator=g)
    w = (w / w.sum(-1, keepdim=True)).float().cuda().contiguous()
    deferred = torch.isin(slots, pool[torch.randperm(len(pool), generator=g)[:3]].cuda().int())
    return x, slots, w, banks, deferred


@pytest.mark.parametrize("dedup", [False, True])
@pytest.mark.parametrize("T", [1, 4, 6])
def test_split_decode_has_the_one_pass_bits(monkeypatch, T, dedup):
    monkeypatch.setattr(ds, "_DEDUP", dedup)
    for seed in range(3):
        x, slots, w, banks, deferred = _case(T, seed)
        ref = ds.routed_experts_fp4(x.clone(), slots, w, *banks, LIMIT, act_block=32)
        calls = []
        out = ds.routed_experts_fp4_split(x.clone(), slots, w, *banks, LIMIT, deferred, lambda: calls.append(1),
                                          act_block=32)
        assert calls == [1]
        assert torch.equal(out, ref)
