"""exp-score MoE cache-policy tests.

Covers the ported keep-score semantics (freq * exp(-lam * token_age)):

* scorer monotonicity (higher freq -> higher score, older -> lower, freq 0 -> 0).
* victim selection: free slots fill first, then lowest keep-score; tie-break by
  raw frequency then slot id.
* same-step hits (usage == step) are not evictable.
* frequency decay halves counters every ``freq_decay_interval`` tokens.
* the policy is registered and instantiable via the cache-policy registry.
* end-to-end admission through the cache picks exp-score victims (not LRU): a
  cold expert is evicted before a hot one even if the cold one was touched more
  recently by the LRU clock.

CPU tests cover policy math and admission; CUDA tests compare fused admission
and graph replay against the CPU reference when a GPU is available.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from kernel_inference.moe.cache_policy import available_policies, create_policy
from kernel_inference.moe.exp_score import (
    DEFAULT_EXP_SCORE_DECAY,
    DEFAULT_EXP_SCORE_LAM,
    exp_score_value,
    select_exp_score_victims,
)
from kernel_inference.moe.exp_score_policy import ExpScorePolicy
from kernel_inference.moe.offload_cache import OffloadMoeCache


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_device_observation_updates_clock_on_graph_replay(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for graph capture")
    cache = SimpleNamespace(num_layers=1, num_experts=4, device=torch.device(device))
    policy = ExpScorePolicy(cache=cache, freq_decay_interval=100)
    req = torch.tensor([0, 2], dtype=torch.int32, device=device)
    policy._observe_device(cache, 0, req)
    if device == "cuda":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            policy._observe_device(cache, 0, req)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            policy._observe_device(cache, 0, req)
        req.copy_(torch.tensor([1, 3], dtype=torch.int32, device=device))
        graph.replay()
        graph.replay()
        torch.cuda.synchronize()
        assert policy._token_t.item() == 3
        assert policy.last.tolist() == [[1, 3, 1, 3]]
    else:
        req.copy_(torch.tensor([1, 3], dtype=torch.int32))
        policy._observe_device(cache, 0, req)
        assert policy._token_t.item() == 1
        assert policy.last.tolist() == [[0, 1, 0, 1]]


def _make_cache(num_layers=1, num_experts=8, cache_size=12, **kw):
    cache = OffloadMoeCache(
        num_layers=num_layers,
        num_experts=num_experts,
        cache_size=cache_size,
        device=torch.device("cpu"),
        decode_target="gpu",
        **kw,
    )
    cache.set_bank_sources(
        {
            "gate_up": [torch.randn(num_experts, 4, 4) for _ in range(num_layers)],
            "down": [torch.randn(num_experts, 4, 4) for _ in range(num_layers)],
        }
    )
    return cache


# --------------------------------------------------------------------------- #
# Scorer math
# --------------------------------------------------------------------------- #
def test_scorer_frequency_monotonic():
    assert exp_score_value(10, 0, 0.045) > exp_score_value(5, 0, 0.045)


def test_scorer_age_decays():
    assert exp_score_value(10, 0, 0.045) > exp_score_value(10, 50, 0.045)


def test_scorer_zero_freq_is_zero():
    assert exp_score_value(0, 0, 0.045) == 0.0


def test_scorer_exact_formula():
    assert math.isclose(exp_score_value(4, 10, 0.05), 4 * math.exp(-0.5))


# --------------------------------------------------------------------------- #
# Victim selection
# --------------------------------------------------------------------------- #
def test_free_slots_fill_first():
    victims = select_exp_score_victims(
        n_miss=1,
        cache_size=3,
        id_of_slot=[-1, 5, 9],
        usage=[1, 1, 1],
        step=5,
        num_experts=4,
        freq=[[0] * 4, [0, 3, 0, 0], [0] * 4],
        last=[[-1] * 4, [-1, 0, -1, -1], [-1] * 4],
        token=1,
        lam=0.045,
    )
    assert victims == [0]


def test_lowest_score_evicted_after_free():
    victims = select_exp_score_victims(
        n_miss=2,
        cache_size=3,
        id_of_slot=[-1, 5, 9],
        usage=[1, 1, 1],
        step=5,
        num_experts=4,
        freq=[[0] * 4, [0, 3, 0, 0], [0] * 4],
        last=[[-1] * 4, [-1, 0, -1, -1], [-1] * 4],
        token=1,
        lam=0.045,
    )
    assert victims[0] == 0
    # gid5 -> (layer1, expert1) freq 3; gid9 -> (layer2, expert1) freq 0 => coldest.
    assert victims[1] == 2


def test_same_step_hit_not_evictable():
    # slot 1 has usage == step (a hit this call) => not evictable; only slot 2 is.
    with pytest.raises(RuntimeError, match="evictable"):
        select_exp_score_victims(
            n_miss=2,
            cache_size=2,
            id_of_slot=[5, 9],
            usage=[7, 7],
            step=7,
            num_experts=4,
            freq=[[0] * 4, [0, 3, 0, 0], [0] * 4],
            last=[[-1] * 4, [-1, 0, -1, -1], [-1] * 4],
            token=1,
            lam=0.045,
        )


def test_tie_break_by_frequency_then_slot():
    # two residents, identical age, different freq -> lower freq evicted first.
    victims = select_exp_score_victims(
        n_miss=1,
        cache_size=2,
        id_of_slot=[1, 2],   # gid1 = (layer0,expert1) freq2 ; gid2 = (layer0,expert2) freq1
        usage=[1, 1],
        step=9,
        num_experts=4,
        freq=[[0, 2, 1, 0]],
        last=[[0, 0, 0, 0]],
        token=5,
        lam=0.045,
    )
    # lower freq (gid2 -> slot1) is evicted.
    assert victims == [1]


# --------------------------------------------------------------------------- #
# Registry + cache integration
# --------------------------------------------------------------------------- #
def test_exp_score_registered():
    assert "exp-score" in available_policies()


def test_exp_score_policy_instantiates_with_tuning():
    cache = _make_cache()
    p = create_policy("exp-score", cache=cache, lam=0.03, freq_decay_interval=20)
    assert isinstance(p, ExpScorePolicy)
    assert p.lam == 0.03
    assert p.freq_decay_interval == 20


def test_exp_score_defaults_match_reference():
    cache = _make_cache()
    p = create_policy("exp-score", cache=cache)
    assert p.lam == DEFAULT_EXP_SCORE_LAM
    assert p.freq_decay_interval == DEFAULT_EXP_SCORE_DECAY


def test_exp_score_freq_decay_halves():
    cache = _make_cache()
    p = create_policy("exp-score", cache=cache, freq_decay_interval=2)
    req = torch.tensor([0, 1], dtype=torch.int32)
    from kernel_inference.moe.cache_policy import AccessObservation

    def obs(layer=0, required=req):
        return AccessObservation(
            layer_id=layer,
            required=required,
            hits=None,
            misses=None,
            gpu_misses=None,
            cpu_misses=None,
        )

    p.observe_access(obs())  # token 0
    assert int(p.freq[0, 0]) == 1
    # layer rewind advances the token clock; decay triggers at token % 2 == 0.
    p.observe_access(obs())  # token 1 (layer 0 <= last_layer 0)
    p.observe_access(obs())  # token 2 -> decay
    assert int(p.freq[0, 0]) <= 2  # halved relative to un-decayed count


@pytest.mark.parametrize("interval", [1, 2])
def test_exp_score_decay_once_per_token(interval):
    cache = _make_cache(num_layers=2)
    policy = ExpScorePolicy(cache=cache, freq_decay_interval=interval)
    req = torch.tensor([0, 0], dtype=torch.int32)
    policy.freq.fill_(16)
    for token in range(3):
        expected = policy.freq.clone()
        expected[0, 0] += 2
        if token > 0 and token % interval == 0:
            expected >>= 1
        expected[1, 0] += 2
        for layer in range(2):
            policy._observe_device(cache, layer, req)
        assert torch.equal(policy.freq, expected)
        assert policy._token_t.item() == token


@pytest.mark.parametrize("trace", [False, True])
def test_exp_score_production_admission_keeps_hot_expert(trace):
    cache = _make_cache(num_layers=2, num_experts=4, cache_size=4, cache_policy="exp-score")
    cache.enable_decision_trace(trace)
    for expert in [0, 0, 0, 1, 2, 3]:
        cache.ensure_experts(0, torch.tensor([expert], dtype=torch.int32))
    cache.ensure_experts(1, torch.tensor([0], dtype=torch.int32))
    assert cache.slot_for_id[0, 0] >= 0
    assert cache.slot_for_id[0, 1] == -1
    assert cache.slot_for_id[1, 0] >= 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_exp_score_hybrid_fetches_frequent_miss_before_recent_miss(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    cache = OffloadMoeCache(
        num_layers=1, num_experts=4, cache_size=4, device=torch.device(device),
        decode_target="hybrid", cache_policy="exp-score",
        hybrid_max_fetch=1,
    )
    cache.policy.freq[0, 1] = 5
    cache.expert_recency[0, 0] = 100
    ids = torch.tensor([0, 1], dtype=torch.int32, device=device)
    cache.ensure_experts_hybrid(0, ids, torch.ones(ids.shape, device=device))
    assert ids.tolist()[0] == -1
    assert ids.tolist()[1] >= 0
    assert int(cache.src_indices[0]) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("interval", [1, 3])
@pytest.mark.parametrize("fraction", [0.0, 0.415])
@pytest.mark.parametrize("num_experts,num_routes", [(7, 9), (8, 4)])
def test_exp_score_fused_admission_graph_matches_reference(interval, fraction, num_experts, num_routes):
    def make(device):
        return OffloadMoeCache(
            num_layers=2, num_experts=num_experts, cache_size=num_experts, device=torch.device(device),
            decode_target="hybrid", cache_policy="exp-score",
            exp_score_decay_interval=interval,
        )

    gpu, ref = make("cuda"), make("cpu")
    offsets = [0, 0, 2, 4, 2, 3, 4, 6, 2][:num_routes]
    initial = torch.tensor(offsets, dtype=torch.int32, device="cuda")
    req = initial.clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for layer in range(2):
            gpu.policy.ensure_hybrid(gpu, layer, req, 2, fraction)
            req.copy_(initial)
    torch.cuda.current_stream().wait_stream(stream)
    for layer in range(2):
        ref.policy.ensure_hybrid(ref, layer, req.cpu(), 2, fraction)
    graphs = []
    for layer in range(2):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            gpu.policy.ensure_hybrid(gpu, layer, req, 2, fraction)
        graphs.append(graph)
    for token in range(20):
        for layer, graph in enumerate(graphs):
            ids = torch.tensor(
                [(token + offset) % num_experts for offset in offsets],
                dtype=torch.int32,
            )
            req.copy_(ids)
            graph.replay()
            expected = ids.clone()
            ref.policy.ensure_hybrid(ref, layer, expected, 2, fraction)
            assert torch.equal(req.cpu(), expected)
            for name in ["slot_for_id", "id_of_slot", "usage", "num_indices", "num_missing_full"]:
                assert torch.equal(getattr(gpu, name).cpu(), getattr(ref, name))
            assert torch.equal(gpu.policy.freq.cpu(), ref.policy.freq)
            assert torch.equal(gpu.policy.last.cpu(), ref.policy.last)
            assert gpu.policy._token_t.item() == ref.policy._token_t.item()


def test_exp_score_end_to_end_evicts_cold_first():
    """Through the real cache: a rarely-used expert is evicted before a hot one,
    even when the LRU clock would prefer otherwise.
    """
    cache = _make_cache(num_layers=1, num_experts=4, cache_size=4, cache_policy="exp-score")
    policy = cache.policy
    assert isinstance(policy, ExpScorePolicy)

    from kernel_inference.moe.cache_policy import AccessObservation

    def touch(ids):
        policy.observe_access(
            AccessObservation(
                layer_id=0,
                required=torch.tensor(ids, dtype=torch.int32),
                hits=None,
                misses=None,
                gpu_misses=None,
                cpu_misses=None,
            )
        )

    touch([0])
    touch([0])
    touch([0])
    touch([1])

    cache.assign_slots(
        0, torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        torch.tensor([0, 1, 2, 3], dtype=torch.int32), _step_advanced=False,
    )
    cache.step.fill_(int(cache.step.item()) + 1)
    state = cache.cache_state()

    victims = policy.choose_victims(
        layer_id=0,
        incoming_expert_ids=torch.tensor([0], dtype=torch.int32),
        cache_state=state,
    )
    # Expert 2/3 were never touched (freq 0 -> score 0) so they are the coldest
    # and evict first (slot 2, lowest id among the tied freq-0 pair). This proves
    # exp-score ranks by frequency, NOT by the LRU usage clock.
    assert int(victims.view(-1)[0]) == 2
