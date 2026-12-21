"""Bounded GPU predictor-kernel checks and graph latency measurements."""

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
import triton
from kernel_inference.moe.gpt_oss_predictor_kernels import launch_linear_scores, rank_and_stage
from kernel_inference.moe.predictor_rank import rank_and_stage_sorted


def graph_us(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(48):
            fn()
    for _ in range(5):
        graph.replay()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = []
    for _ in range(7):
        start.record()
        for _ in range(20):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / (20 * 48))
    return sorted(samples)[len(samples) // 2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-filter')
    parser.add_argument('--tests-only', action='store_true')
    parser.add_argument('--trace-gc', action='store_true')
    args = parser.parse_args()
    if 'FREETOKEN_RESOURCE_PLAN' not in os.environ:
        raise RuntimeError('run through the research resource guard')
    test_args = ['tests/moe/test_gpt_oss_predictor.py', '-q', '-x']
    if args.test_filter:
        test_args += ['-k', args.test_filter]
    gc_events = []
    capturing = [False]
    if args.trace_gc:
        enter, leave = torch.cuda.graph.__enter__, torch.cuda.graph.__exit__
        def traced_enter(self):
            result = enter(self)
            capturing[0] = True
            return result
        def traced_leave(self, *args):
            try:
                return leave(self, *args)
            finally:
                capturing[0] = False
        def trace_gc(phase, info):
            if capturing[0]:
                gc_events.append(dict(phase=phase, **info))
        torch.cuda.graph.__enter__, torch.cuda.graph.__exit__ = traced_enter, traced_leave
        gc.callbacks.append(trace_gc)
    status = pytest.main(test_args)
    if args.trace_gc:
        print(json.dumps(dict(gc_during_capture=gc_events)), flush=True)
        gc.callbacks.remove(trace_gc)
        torch.cuda.graph.__enter__, torch.cuda.graph.__exit__ = enter, leave
    if status != 0:
        raise RuntimeError('predictor component correctness failed')
    if args.tests_only:
        return
    torch.manual_seed(7)
    experts, hidden = 512, 2560
    x = torch.randn(1, hidden, device='cuda')
    weight = torch.randn(experts, hidden, device='cuda')
    bias = torch.zeros(experts, device='cuda')
    scores = torch.randn(1, experts, device='cuda')
    predicted = torch.empty(1, experts, device='cuda', dtype=torch.int32)
    slots = torch.where(torch.arange(experts, device='cuda') % 3 == 0, 0, -1).int()
    stage_map = torch.empty_like(slots)
    src = torch.empty(10, device='cuda', dtype=torch.int32)
    dst = torch.empty_like(src)
    count = torch.zeros(1, device='cuda', dtype=torch.int64)
    result = dict(scope='isolated GPU kernels in graphs; excludes mixer, copies and model contention',
                  experts=experts, hidden_size=hidden, unit='microseconds_per_layer',
                  gpu=torch.cuda.get_device_name(), torch_version=torch.__version__,
                  resource_plan=json.loads(os.environ['FREETOKEN_RESOURCE_PLAN']),
                  source_sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                      Path(__file__), Path('python/kernel_inference/moe/predictor_rank.py'),
                      Path('python/kernel_inference/moe/gpt_oss_predictor_kernels.py'))})
    result['linear_scores'] = graph_us(lambda: launch_linear_scores(x, weight, bias, scores))
    weight_bf16 = weight.bfloat16()
    result['linear_scores_bf16'] = graph_us(lambda: launch_linear_scores(x, weight_bf16, bias, scores))
    for staging in (False, True):
        for name, kernel in [('quadratic', rank_and_stage), ('sorted', rank_and_stage_sorted)]:
            result[f'{name}_staging_{staging}'] = graph_us(lambda: kernel[(1,)](
                scores, predicted, slots, stage_map, src, dst, count,
                LAYER=0, E=experts, K=10, PERSISTENT=1792, BUDGET=10,
                STAGING=staging, BLOCK_E=experts))
    Path(os.environ['RESEARCH_OUTPUT']).write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
