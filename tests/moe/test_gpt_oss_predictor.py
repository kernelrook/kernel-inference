import gc
from types import SimpleNamespace

import pytest
import torch

from kernel_inference.moe.gpt_oss_predictor import CAPTURE_LOCATION, GptOssPredictor


def checkpoint(tmp_path):
    path = tmp_path / 'predictor.pt'
    torch.save(dict(format_version=1, architecture='warm-router-linear',
        config=dict(hidden_size=4, num_experts=4, num_layers=1, correction=False, routing_history=False),
        trace_metadata=dict(model=str(tmp_path), capture_location=CAPTURE_LOCATION, top_k=2),
        state_dict=dict(router_weight=torch.eye(4)[None], router_bias=torch.zeros(1, 4))), path)
    layers = [SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(hidden_size=4, num_experts=4, top_k=2)))]
    return path, layers


def collect_before_capture():
    # Earlier cases leave cache <-> stager cycles holding pinned banks; collecting them mid-capture
    # frees host memory and invalidates the graph, and this torch no longer collects on capture entry.
    gc.collect()


def make_predictor(tmp_path, device='cpu', kind='gpt-oss', count=1):
    path, layers = checkpoint(tmp_path)
    state = torch.load(path, weights_only=True)
    state['config']['num_layers'] = count
    state['state_dict']['router_weight'] = state['state_dict']['router_weight'].repeat(count, 1, 1)
    state['state_dict']['router_bias'] = state['state_dict']['router_bias'].repeat(count, 1)
    torch.save(state, path)
    layers *= count
    predictor_class = GptOssPredictor
    if kind == 'qwen':
        from kernel_inference.moe.qwen4_predictor import Qwen4Predictor
        predictor_class = Qwen4Predictor
        state = torch.load(path, weights_only=True)
        state['trace_metadata']['capture_location'] = Qwen4Predictor.capture_location
        torch.save(state, path)
    return predictor_class(path, layers, torch.device(device), model_path=tmp_path, k=2,
                           report=tmp_path / 'report.json')


def test_prediction_coverage_and_no_router_mutation(tmp_path):
    p = make_predictor(tmp_path)
    ids = torch.tensor([[0, 1], [0, 2]])
    before = ids.clone()
    p.batch(SimpleNamespace(size=2))
    p.begin(0, torch.tensor([[4., 3., 2., 1.], [4., 3., 2., 1.]]))
    p.target(0, ids)
    torch.testing.assert_close(ids, before)
    metrics = p.statistics()
    assert metrics['samples'] == 2
    assert metrics['metrics']['recall@2'] == .75
    assert metrics['metrics']['full_hit@2'] == .5
    assert metrics['metrics']['mean_missed@2'] == .5
    assert metrics['metrics']['precision@2'] == .75
    assert metrics['aggregate_accuracy'] == dict(predicted_experts=2,
        correct_expert_selections=3, actual_expert_selections=4, accuracy=.75, accuracy_pct=75,
        scope='all measured decode tokens and layers; selected routed experts')
    p.write_report()
    assert (tmp_path / 'report.json').exists()
    p.reset()
    assert p.statistics()['samples'] == 0


def test_padded_graph_rows_are_excluded(tmp_path):
    p = make_predictor(tmp_path)
    p.batch(SimpleNamespace(size=1))
    p.begin(0, torch.eye(4)[:2])
    p.target(0, torch.tensor([[0, 2], [1, 2]]))
    assert p.statistics()['samples'] == 1


def test_mismatched_checkpoint_is_rejected(tmp_path):
    path, layers = checkpoint(tmp_path)
    state = torch.load(path, weights_only=True)
    state['trace_metadata']['capture_location'] = 'post-attention'
    torch.save(state, path)
    with pytest.raises(ValueError, match='pre-attention'):
        GptOssPredictor(path, layers, torch.device('cpu'), model_path=tmp_path, k=2)


def test_qwen_predictor_uses_distinct_tap_and_pools_layers(tmp_path):
    from kernel_inference.moe.qwen4_predictor import Qwen4Predictor

    path, layers = checkpoint(tmp_path)
    with pytest.raises(ValueError, match='pre-attention'):
        Qwen4Predictor(path, layers, torch.device('cpu'), model_path=tmp_path, k=2)
    state = torch.load(path, weights_only=True)
    state['trace_metadata']['capture_location'] = Qwen4Predictor.capture_location
    state['config']['num_layers'] = 2
    state['state_dict']['router_weight'] = torch.eye(4).repeat(2, 1, 1)
    state['state_dict']['router_bias'] = torch.zeros(2, 4)
    torch.save(state, path)
    p = Qwen4Predictor(path, layers * 2, torch.device('cpu'), model_path=tmp_path, k=2)
    p.batch(SimpleNamespace(size=1))
    for layer, ids in enumerate(([[0, 1]], [[0, 2]])):
        p.begin(layer, torch.tensor([[4., 3., 2., 1.]]))
        p.target(layer, torch.tensor(ids))
    assert p.statistics()['aggregate_accuracy']['accuracy'] == .75
    assert p.statistics()['aggregate_accuracy']['actual_expert_selections'] == 4
    assert p.statistics()['capture_location'] == Qwen4Predictor.capture_location


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU graph replay')
def test_qwen_forecast_mixer_overlaps_and_preserves_residual(tmp_path):
    p = make_predictor(tmp_path, 'cuda', 'qwen')
    p.prediction_stream = torch.cuda.Stream()
    original = torch.tensor([[1., 2., 3., 4., 1., 2., 3., 4.]], device='cuda')
    hidden = original.clone()
    actual = torch.tensor([[2, 3]], device='cuda')
    streams = []
    def mix(x):
        streams.append(torch.cuda.current_stream())
        return x.view(1, 2, 4).sum(1), None
    mixer = SimpleNamespace(mix=mix)
    def execute():
        hidden.copy_(original)
        p.begin_from_residual(0, hidden, mixer)
        hidden.zero_()
        p.target(0, actual)
    for _ in range(3):
        execute()
    torch.cuda.synchronize()
    assert all(stream == p.prediction_stream for stream in streams)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        execute()
    p.reset()
    graph.replay()
    torch.cuda.synchronize()
    assert p.statistics()['metrics']['recall@2'] == 1
    assert p.statistics()['samples'] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU graph replay')
@pytest.mark.parametrize('asynchronous', [False, True])
@pytest.mark.parametrize('kind', ['gpt-oss', 'qwen'])
def test_graph_replay_records_real_rows_without_host_prediction(tmp_path, asynchronous, kind):
    p = make_predictor(tmp_path, 'cuda', kind)
    if asynchronous:
        p.prediction_stream = torch.cuda.Stream()
    hidden = torch.tensor([[4., 3., 2., 1.], [1., 2., 3., 4.]], device='cuda')
    actual = torch.tensor([[0, 1], [2, 3]], device='cuda')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            p.begin(0, hidden)
            p.target(0, actual)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        p.begin(0, hidden)
        p.target(0, actual)
    p.reset()
    p.batch(SimpleNamespace(size=1))
    graph.replay()
    assert p.statistics()['samples'] == 1
    p.batch(SimpleNamespace(size=2))
    graph.replay()
    result = p.statistics()
    assert result['samples'] == 3
    assert result['metrics']['recall@2'] == 1
    assert result['metrics']['full_hit@2'] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires asynchronous GPU prediction')
def test_async_prediction_keeps_pre_attention_snapshot(tmp_path):
    p = make_predictor(tmp_path, 'cuda')
    p.prediction_stream = torch.cuda.Stream()
    hidden = torch.tensor([[4., 3., 2., 1.]], device='cuda')
    p.begin(0, hidden)
    hidden.copy_(torch.tensor([[1., 2., 3., 4.]], device='cuda'))
    p.target(0, torch.tensor([[0, 1]], device='cuda'))
    assert p.statistics()['metrics']['recall@2'] == 1
    assert p.stager is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires asynchronous GPU prediction')
def test_close_drains_outstanding_prediction_before_report(tmp_path):
    p = make_predictor(tmp_path, 'cuda')
    p.prediction_stream = torch.cuda.Stream()
    predicted = p.begin(0, torch.tensor([[4., 3., 2., 1.]], device='cuda'))
    p.close()
    assert p.prediction_stream.query()
    torch.testing.assert_close(predicted.cpu().long(), torch.tensor([[0, 1]]))
    assert not p.predictions
    assert (tmp_path / 'report.json').exists()


def test_gpt_oss_hooks_use_pre_attention_same_layer(monkeypatch):
    from kernel_inference.models.gpt_oss import model
    events = []
    hidden, residual = torch.tensor([[2., 3.]]), torch.tensor([[4., 5.]])
    layer = object.__new__(model.GptOssDecoderLayer)
    layer._layer_id = 7
    layer.input_layernorm = SimpleNamespace(forward=lambda x, r: (hidden, residual))
    layer.post_attention_layernorm = SimpleNamespace(forward=lambda x, r: (x, r))
    layer.self_attn = SimpleNamespace(forward=lambda x: events.append(('attention', x.clone())) or x + 10)
    layer.mlp = SimpleNamespace(forward=lambda x: x)
    layer.expert_predictor = SimpleNamespace(begin=lambda l, x: events.append(('prediction', l, x.clone())))
    phase = SimpleNamespace(is_prefill=False)
    monkeypatch.setattr(model, 'get_global_ctx', lambda: SimpleNamespace(batch=phase))
    layer.forward(hidden)
    assert [event[0] for event in events] == ['prediction', 'attention']
    assert events[0][1] == 7
    torch.testing.assert_close(events[0][2], hidden)
    events.clear()
    phase.is_prefill = True
    layer.forward(hidden)
    assert [event[0] for event in events] == ['attention']
    layer.expert_predictor = None
    phase.is_prefill = False
    events.clear()
    layer.forward(hidden)
    assert [event[0] for event in events] == ['attention']


@pytest.mark.parametrize('offload', [False, True])
def test_gpt_oss_targets_precede_slot_rewrite(monkeypatch, offload):
    import kernel_inference.core
    from kernel_inference.models.gpt_oss import moe
    layer = object.__new__(moe.GptOssOffloadMoELayer if offload else moe.GptOssMoELayer)
    layer.layer_id, layer.top_k = 3, 2
    ids, weights = torch.tensor([[1, 2]]), torch.tensor([[.6, .4]])
    monkeypatch.setattr(moe, '_route', lambda logits, k: (weights, ids.clone()))
    monkeypatch.setattr(kernel_inference.core, 'get_global_ctx', lambda: SimpleNamespace(batch=SimpleNamespace(is_prefill=False)))
    observed = []
    layer.expert_predictor = SimpleNamespace(target=lambda l, actual: observed.append((l, actual.clone())))
    def execute(hidden, w, actual):
        actual.fill_(99)
        return hidden
    layer.routed_forward = execute
    layer.forward(torch.ones(1, 2), torch.zeros(1, 3))
    assert observed[0][0] == 3
    torch.testing.assert_close(observed[0][1], ids)


def test_same_layer_and_token_alignment_are_enforced(tmp_path):
    p = make_predictor(tmp_path)
    hidden = torch.ones(2, 4)
    result = p.begin(0, hidden)
    assert result.shape == (2, 2)
    with pytest.raises(ValueError, match='Duplicate'):
        p.begin(0, hidden)
    with pytest.raises(ValueError, match='token rows'):
        p.target(0, torch.tensor([[0, 1]]))
    p.begin(0, hidden)
    with pytest.raises(KeyError):
        p.target(1, torch.tensor([[0, 1], [0, 1]]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires mapped RAM/GPU staging')
@pytest.mark.parametrize('policy', ['lru', 'exp-score', 'predictive'])
@pytest.mark.parametrize('kind', ['gpt-oss', 'qwen'])
@pytest.mark.parametrize('layer_id', [0, 1])
@pytest.mark.parametrize('bank_dtype', [torch.float32, torch.uint8])
def test_gpu_staging_wrong_forecast_demand_fallback_and_graph(tmp_path, policy, kind, layer_id, bank_dtype):
    from kernel_inference.kernel.pinned import copy_to_pinned_tensor
    from kernel_inference.moe.offload_cache import OffloadMoeCache
    from kernel_inference.moe.gpt_oss_predictor_staging import GptOssStaging
    cache = OffloadMoeCache(num_layers=2, num_experts=4, cache_size=6, device=torch.device('cuda'),
                            cache_policy=policy, prefill_overlap=False)
    sources = {name: [copy_to_pinned_tensor(torch.stack([torch.full((4, 4), offset+e+100*l, dtype=bank_dtype) for e in range(4)])) for l in range(2)]
               for name, offset in [('gate_up', 10), ('down', 20)]}
    cache.set_bank_sources(sources)
    p = make_predictor(tmp_path, 'cuda', kind, count=2)
    p.cache = cache
    p.stager = GptOssStaging(cache, slots=2, budget=2)
    p.stager.runtime = p.runtime
    cache.prediction_stager = p.stager
    hidden = torch.tensor([[4., 3., 2., 1.]], device='cuda')
    raw = torch.tensor([[0, 2]], device='cuda', dtype=torch.int32)
    def execute():
        p.begin(layer_id, hidden)
        p.target(layer_id, raw)
        ids = raw.clone()
        cache.ensure_experts(layer_id, ids)
        cache.copy_missing()
    execute()
    torch.cuda.synchronize()
    assert cache.cache_size == 4
    assert int(cache.slot_for_id[layer_id, 1]) == -1
    for expert in (0, 2):
        slot = int(cache.slot_for_id[layer_id, expert])
        for name in sources:
            torch.testing.assert_close(cache.bank_caches[name][slot].cpu(), sources[name][layer_id][expert])
    runtime = p.statistics()['runtime']
    assert runtime['staged_experts'] == 2
    assert runtime['consumed_staged_experts'] == 1
    assert runtime['gpu_coverage_after_staging_wait'] == .5
    collect_before_capture()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        execute()
    for _ in range(2):
        cache.reset()
        p.reset()
        graph.replay()
        torch.cuda.synchronize()
        assert int(cache.slot_for_id[layer_id, 1]) == -1
        assert p.statistics()['runtime']['consumed_staged_experts'] == 1
        for expert in (0, 2):
            slot = int(cache.slot_for_id[layer_id, expert])
            for name in sources:
                torch.testing.assert_close(cache.bank_caches[name][slot].cpu(), sources[name][layer_id][expert])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires mapped RAM/GPU admission')
@pytest.mark.parametrize('kind', ['gpt-oss', 'qwen'])
@pytest.mark.parametrize('layer_id', [0, 1])
def test_gpu_admission_installs_forecasts_in_persistent_slots_and_graph(tmp_path, kind, layer_id):
    from kernel_inference.kernel.pinned import copy_to_pinned_tensor
    from kernel_inference.moe.offload_cache import OffloadMoeCache
    from kernel_inference.moe.gpt_oss_predictor_staging import PredictiveAdmission
    cache = OffloadMoeCache(num_layers=2, num_experts=4, cache_size=6, device=torch.device('cuda'),
                            cache_policy='lru', prefill_overlap=False)
    sources = {name: [copy_to_pinned_tensor(torch.stack([torch.full((4, 4), offset+e+100*l, dtype=torch.uint8) for e in range(4)])) for l in range(2)]
               for name, offset in [('gate_up', 10), ('down', 20)]}
    cache.set_bank_sources(sources)
    p = make_predictor(tmp_path, 'cuda', kind, count=2)
    p.cache = cache
    p.admission = PredictiveAdmission(cache, candidates=2)
    hidden = torch.tensor([[4., 3., 2., 1.]], device='cuda')
    raw = torch.tensor([[0, 2]], device='cuda', dtype=torch.int32)
    def execute():
        p.begin(layer_id, hidden)
        p.target(layer_id, raw)
        ids = raw.clone()
        cache.ensure_experts(layer_id, ids)
        cache.copy_missing()
    def check():
        # Forecast {0, 1}, actual {0, 2}: 0 is admitted early, 1 is a wasted admission, 2 loads on demand.
        for expert in (0, 1, 2):
            slot = int(cache.slot_for_id[layer_id, expert])
            assert slot >= 0
            for name in sources:
                torch.testing.assert_close(cache.bank_caches[name][slot].cpu(), sources[name][layer_id][expert])
        runtime = p.statistics()['runtime']
        assert (runtime['staged_experts'], runtime['consumed_staged_experts']) == (2, 1)
        assert (runtime['persistent_gpu_hits'], runtime['gpu_coverage_after_staging_wait']) == (0, .5)
        assert p.statistics()['mode'] == 'admission'
    execute()
    torch.cuda.synchronize()
    assert cache.cache_size == 6
    check()
    collect_before_capture()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        execute()
    for _ in range(2):
        cache.reset()
        p.reset()
        graph.replay()
        torch.cuda.synchronize()
        check()


@pytest.mark.parametrize('experts', [4, 31, 128, 512])
@pytest.mark.parametrize('budget', [0, 4, 10])
def test_sorted_forecast_matches_quadratic_ranking(experts, budget):
    import triton
    from kernel_inference.moe.gpt_oss_predictor_kernels import rank_and_stage
    from kernel_inference.moe.predictor_rank import rank_and_stage_sorted
    torch.manual_seed(5)
    scores = torch.randint(-3, 4, (1, experts), device='cuda').float()
    scores[0, 0] = -0.
    scores[0, 1] = 0.
    slots = torch.where(torch.arange(experts, device='cuda') % 3 == 0, 0, -1).int()
    def execute(kernel):
        predicted = torch.empty((1, experts), device='cuda', dtype=torch.int32)
        stage_map = torch.empty_like(slots)
        src = torch.full((max(budget, 1),), -1, device='cuda', dtype=torch.int32)
        dst = torch.full_like(src, -1)
        count = torch.zeros(1, device='cuda', dtype=torch.int64)
        kernel[(1,)](scores, predicted, slots, stage_map, src, dst, count,
                     LAYER=0, E=experts, K=min(10, experts), PERSISTENT=experts,
                     BUDGET=budget, STAGING=True, BLOCK_E=triton.next_power_of_2(experts))
        return predicted, stage_map, src, dst, count
    for original, sorted_result in zip(execute(rank_and_stage), execute(rank_and_stage_sorted)):
        torch.testing.assert_close(original, sorted_result, rtol=0, atol=0)


def test_predictive_policy_requires_checkpoint_and_selects_staging():
    from kernel_inference.engine.config import EngineConfig
    from kernel_inference.distributed import DistributedInfo
    args = dict(model_path='unused', tp_info=DistributedInfo(0,1), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='requires a predictor checkpoint'):
        EngineConfig(**args, moe_cache_policy='predictive')
    config = EngineConfig(**args, moe_cache_policy='predictive',
                          moe_predictor_checkpoint='predictor.pt', moe_predictor_base_policy='exp-score')
    assert config.moe_predictor_transfer_mode == 'staging'
    plain = EngineConfig(**args, moe_cache_policy='lru')
    assert plain.moe_predictor_checkpoint is None
    assert plain.moe_predictor_transfer_mode == 'none'
    with pytest.raises(ValueError, match='transfers require a predictor checkpoint'):
        EngineConfig(**args, moe_predictor_transfer_mode='admission')
    admission = EngineConfig(**args, moe_predictor_checkpoint='predictor.pt', moe_predictor_transfer_mode='admission')
    assert admission.moe_cache_policy == 'lru'


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU oracle replay')
def test_oracle_replay_keeps_real_router_and_alignment(tmp_path):
    import importlib.util
    from pathlib import Path
    module_path = Path(__file__).resolve().parents[2] / 'benchmarks/gpt_oss_prediction_replay.py'
    spec = importlib.util.spec_from_file_location('oracle_benchmark', module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    OraclePredictor, RouterRecorder = module.OraclePredictor, module.RouterRecorder
    from kernel_inference.kernel.pinned import copy_to_pinned_tensor
    from kernel_inference.moe.offload_cache import OffloadMoeCache
    from kernel_inference.moe.gpt_oss_predictor_staging import GptOssStaging
    path, layers = checkpoint(tmp_path)
    metadata = torch.load(path, weights_only=True)['trace_metadata']
    record = tmp_path / 'oracle.pt'
    torch.save(dict(metadata=metadata, actual_expert_ids=torch.tensor([[[0,2]],[[1,3]]]),
                    predicted_expert_ids=torch.tensor([[[0,1,2,3]],[[1,2,3,0]]]),
                    prediction_scores=torch.tensor([[[4.,3.,2.,1.]],[[4.,3.,2.,1.]]])), record)
    OraclePredictor.trace_path = record
    p = OraclePredictor(path, layers, torch.device('cuda'), model_path=tmp_path, k=2)
    cache = OffloadMoeCache(num_layers=1, num_experts=4, cache_size=6, device=torch.device('cuda'),
                            cache_policy='predictive', prefill_overlap=False)
    sources = {name: [copy_to_pinned_tensor(torch.arange(64.).reshape(4,4,4))] for name in ('gate_up','down')}
    cache.set_bank_sources(sources)
    p.cache = cache
    p.stager = GptOssStaging(cache, slots=2, budget=2)
    p.stager.runtime = p.runtime
    cache.prediction_stager = p.stager
    hidden = torch.ones(1,4,device='cuda')
    actual = torch.tensor([[0,2]],dtype=torch.int32,device='cuda')
    def execute():
        p.begin(0,hidden)
        p.target(0,actual)
        ids = actual.clone()
        cache.ensure_experts(0,ids)
        cache.copy_missing()
    execute()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        execute()
    p.reset()
    cache.reset()
    graph.replay()
    actual.copy_(torch.tensor([[1,3]],device='cuda'))
    graph.replay()
    torch.cuda.synchronize()
    assert p.statistics()['router_mismatches'] == 0
    assert p.statistics()['metrics']['recall@2'] == 1
    for expert in (1,3):
        slot = int(cache.slot_for_id[0,expert])
        torch.testing.assert_close(cache.bank_caches['gate_up'][slot].cpu(),sources['gate_up'][0][expert])
    recorder = RouterRecorder(1,1,2,'cuda')
    recorder.target(0,actual)
    recorder.enabled.fill_(1)
    recorder.target(0,actual)
    assert recorder.step.item() == 1
    torch.testing.assert_close(recorder.trace[0,0],actual[0])
    module.ReplayPredictor.trace_path = record
    replay = module.ReplayPredictor(path,layers,torch.device('cuda'),model_path=tmp_path,k=2)
    replay.cache, replay.stager = cache,p.stager
    replay.stager.runtime = replay.runtime
    cache.reset()
    actual.copy_(torch.tensor([[0,2]],device='cuda'))
    replay.begin(0,hidden)
    replay.target(0,actual)
    rewritten = actual.clone()
    cache.ensure_experts(0,rewritten)
    cache.copy_missing()
    torch.cuda.synchronize()
    assert replay.statistics()['router_mismatches'] == 0
    assert replay.statistics()['metrics']['recall@2'] == .5
    for expert in (0,2):
        slot = int(cache.slot_for_id[0,expert])
        torch.testing.assert_close(cache.bank_caches['gate_up'][slot].cpu(),sources['gate_up'][0][expert])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires GPU scoring kernel')
@pytest.mark.parametrize('hidden,experts', [(2560, 512), (2880, 128), (100, 31), (4, 4)])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_tiled_linear_scores_match_torch(hidden, experts, dtype):
    from kernel_inference.moe.gpt_oss_predictor_kernels import launch_linear_scores
    x = torch.randn(3, hidden, device='cuda', dtype=torch.bfloat16)
    weight, bias = torch.randn(experts, hidden, device='cuda').to(dtype), torch.randn(experts, device='cuda')
    scores = torch.empty(3, experts, device='cuda')
    launch_linear_scores(x, weight, bias, scores)
    torch.testing.assert_close(scores, x.float() @ weight.float().T + bias, rtol=1e-4, atol=1e-3)
