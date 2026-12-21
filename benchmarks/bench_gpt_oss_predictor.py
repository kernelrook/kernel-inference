"""Repeated deterministic GPT-OSS decode timing with predictor/cache isolation."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import subprocess
import time
from pathlib import Path

import torch
from kernel_inference.core import SamplingParams
from kernel_inference.llm import LLM

PROMPT = ('A train travels 120 miles at 40 miles per hour and then 180 miles at 60 miles per hour. '
          'Explain how to calculate its average speed. Then derive a general formula for two distances '
          'at different speeds, discuss several examples, and explain common mistakes in detail.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', default='results/gpt-oss-predictor/initializer.pt')
    parser.add_argument('--mode', choices=('none', 'shadow', 'staging', 'record', 'replay', 'oracle'), default='none')
    parser.add_argument('--router-trace', default='results/gpt-oss-528/router-trace.pt')
    parser.add_argument('--reference', help='Load a saved predictor implementation for A/B measurement')
    parser.add_argument('--slots', type=int, default=256)
    parser.add_argument('--budget', type=int, default=1)
    parser.add_argument('--staging-slots', type=int, default=1)
    parser.add_argument('--staging-candidates', type=int, default=2)
    parser.add_argument('--tokens', type=int, default=528)
    parser.add_argument('--repetitions', type=int, default=5)
    parser.add_argument('--cpu-threads', type=int, default=4)
    parser.add_argument('--policy', default='lru', choices=('lru', 'exp-score', 'predictive'))
    parser.add_argument('--base-policy', default='lru', choices=('lru', 'exp-score'))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.tokens < 2 or args.repetitions < 1:
        parser.error('Require at least two completion tokens and one repetition')
    if args.cpu_threads < 1:
        parser.error('Require a positive CPU thread count')
    torch.set_num_threads(args.cpu_threads)
    if args.reference:
        import kernel_inference.moe.gpt_oss_predictor as predictor_module
        spec = importlib.util.spec_from_file_location('predictor_reference', args.reference)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        predictor_module.GptOssPredictor = module.GptOssPredictor
    if args.mode == 'shadow' and not args.reference:
        import kernel_inference.moe.gpt_oss_predictor as predictor_module
        from gpt_oss_prediction_replay import ComputeOnlyPredictor
        predictor_module.GptOssPredictor = ComputeOnlyPredictor
    if args.mode in ('oracle', 'replay'):
        import kernel_inference.moe.gpt_oss_predictor as predictor_module
        from gpt_oss_prediction_replay import OraclePredictor, ReplayPredictor
        cls = OraclePredictor if args.mode == 'oracle' else ReplayPredictor
        cls.trace_path = args.router_trace
        predictor_module.GptOssPredictor = cls
    source_paths = [Path(__file__), Path('benchmarks/gpt_oss_prediction_replay.py'),
        *Path('python/kernel_inference/moe').glob('gpt_oss_predictor*.py'),
        *[Path(p) for p in ('python/kernel_inference/moe/predictive_policy.py',
            'python/kernel_inference/moe/cache_policy.py', 'python/kernel_inference/moe/offload_cache.py',
            'python/kernel_inference/kernel/fast_index_copy.py', 'python/kernel_inference/kernel/csrc/jit/fast_index_copy.cuh',
            'python/kernel_inference/engine/config.py','python/kernel_inference/engine/engine.py',
            'python/kernel_inference/scheduler/scheduler.py','python/kernel_inference/server/args.py',
            'python/kernel_inference/models/gpt_oss/model.py','python/kernel_inference/models/gpt_oss/moe.py',
            'python/kernel_inference/models/gpt_oss/weight.py')]]
    if args.reference:
        source_paths.append(Path(args.reference))
    frozen_provenance = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths}
    recorder = None
    if args.mode == 'record':
        from gpt_oss_prediction_replay import RouterRecorder
        from kernel_inference.models.gpt_oss.moe import GptOssOffloadMoELayer
        from kernel_inference.core import get_global_ctx
        state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
        m = state['trace_metadata']
        recorder = RouterRecorder(args.tokens - 1, m['num_layers'], m['top_k'], 'cuda')
        from gpt_oss_prediction_replay import RecordingPredictor
        import kernel_inference.moe.gpt_oss_predictor as predictor_module
        RecordingPredictor.recorder = recorder
        predictor_module.GptOssPredictor = RecordingPredictor
        routed = GptOssOffloadMoELayer.routed_forward
        def record_forward(layer, hidden, weights, actual):
            if not get_global_ctx().batch.is_prefill:
                recorder.target(layer.layer_id, actual)
            return routed(layer, hidden, weights, actual)
        GptOssOffloadMoELayer.routed_forward = record_forward
    torch.manual_seed(0)
    flags = dict(max_running_req=1, max_extend_tokens=128, cuda_graph_max_bs=1,
                 num_token_override=4096, memory_ratio=.96, attention_backend='triton',
                 moe_strategy='offload', moe_cache_size=args.slots, moe_cache_policy=args.policy,
                 moe_predictor_base_policy=args.base_policy,
                 moe_exp_score_lam=.045, moe_exp_score_decay_interval=26,
                 moe_prefill_overlap=False, moe_prefetch_scheduler='none', moe_collect_stats=True,
                 cache_type='naive')
    if args.mode in ('shadow', 'staging', 'oracle', 'replay', 'record'):
        flags.update(moe_predictor_checkpoint=args.checkpoint, moe_predictor_k=12)
    if args.mode in ('staging', 'oracle', 'replay'):
        flags.update(moe_predictor_transfer_mode='staging', moe_predictor_staging_slots=args.staging_slots,
                     moe_predictor_staging_budget=args.budget, moe_predictor_staging_candidates=args.staging_candidates)
    model = LLM(args.model, **flags)
    events = []
    enabled = False
    original = model.engine.forward_batch
    def forward(batch, sampling):
        if not enabled:
            return original(batch, sampling)
        host_start = time.perf_counter()
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(model.engine.stream):
            begin.record()
            result = original(batch, sampling)
            end.record()
        events.append((batch.is_prefill, begin, end, host_start))
        return result
    model.engine.forward_batch = forward
    sampling = SamplingParams(temperature=0, max_tokens=args.tokens, ignore_eos=True)
    results = []
    try:
        model.generate([PROMPT], sampling)
        for repetition in range(args.repetitions):
            torch.manual_seed(0)
            events.clear()
            cache = model.engine.moe_offload_cache
            cache.reset_stats()
            predictor = model.engine.expert_predictor
            if predictor is not None:
                predictor.reset()
            if recorder is not None:
                with torch.cuda.stream(model.engine.stream):
                    recorder.step.zero_()
                    recorder.enabled.fill_(1)
            enabled = True
            start = time.perf_counter()
            output = model.generate([PROMPT], sampling)[0]
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
            enabled = False
            token_ids = output['token_ids']
            if len(token_ids) != args.tokens:
                raise RuntimeError(f'Expected {args.tokens} tokens, received {len(token_ids)}')
            decode = [(a, b, stamp) for prefill, a, b, stamp in events if not prefill]
            prefill = [a.elapsed_time(b) for is_prefill, a, b, _ in events if is_prefill]
            gpu_ms = [a.elapsed_time(b) for a, b, _ in decode]
            wall_decode = start + wall - decode[0][2]
            row = dict(repetition=repetition, completion_tokens=len(token_ids), decode_steps=len(decode),
                wall_seconds=wall, prefill_gpu_ms=sum(prefill), decode_seconds=wall_decode,
                ms_per_token=wall_decode * 1000 / len(decode), tok_s=len(decode) / wall_decode,
                gpu_ms_per_token=sum(gpu_ms) / len(gpu_ms),
                output_sha256=hashlib.sha256(json.dumps(token_ids).encode()).hexdigest(),
                cache=cache.decode_miss_stats(), predictor=predictor.statistics() if predictor else None)
            raw = row['cache']
            misses = round(raw['layer_calls'] * raw['missing_per_layer'])
            actual = round(raw['layer_calls'] * raw['active_per_layer'])
            movement = row['predictor'].get('runtime', {}) if row['predictor'] else {}
            consumed = movement.get('consumed_staged_experts', 0)
            speculative = movement.get('staged_experts', 0)
            expert_bytes = sum(cache._copy_feat_bytes_host)
            steps = len(decode)
            row['movement'] = dict(gpu_cache_hit_rate=1-misses/actual,
                ram_demand_copies_per_token=(misses-consumed)/steps,
                ram_speculative_copies_per_token=speculative/steps,
                ram_to_gpu_bytes_per_token=(misses-consumed+speculative)*expert_bytes/steps,
                gpu_to_gpu_admission_bytes_per_token=consumed*expert_bytes/steps,
                consumed_speculative_bytes_per_token=consumed*expert_bytes/steps,
                wasted_speculative_bytes_per_token=(speculative-consumed)*expert_bytes/steps,
                nvme_decode_bytes_per_token=0)
            if row['predictor'] and row['predictor'].get('router_mismatches', 0):
                raise RuntimeError('Oracle replay routing mismatch; benchmark invalid')
            if getattr(predictor, 'expected_hash', None) and (row['output_sha256'] != predictor.expected_hash or PROMPT != predictor.expected_prompt):
                raise RuntimeError('Replay prompt/output mismatch; benchmark invalid')
            if recorder is not None:
                recorder.enabled.zero_()
                if int(recorder.step.item()) != args.tokens - 1:
                    raise RuntimeError('Router trace token alignment mismatch')
                torch.save(dict(metadata=m, actual_expert_ids=recorder.trace.cpu(), prompt=PROMPT,
                                predicted_expert_ids=recorder.predicted_ids.cpu(),
                                prediction_scores=recorder.predicted_scores.cpu(),
                                output_sha256=row['output_sha256']), args.router_trace)
            results.append(row)
            print(json.dumps({k:v for k,v in row.items() if k not in ('cache','predictor')}), flush=True)
        result = dict(config=vars(args), runtime_flags=flags, prompt=PROMPT, seed=0,
            warmup_completion_tokens=args.tokens, gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
            hip=torch.version.hip, commit=subprocess.check_output(['git','-c',f'safe.directory={Path.cwd()}','rev-parse','HEAD'],text=True).strip(),
            branch=subprocess.check_output(['git','-c',f'safe.directory={Path.cwd()}','branch','--show-current'],text=True).strip(),
            model_config=json.loads((Path(args.model)/'config.json').read_text()),
            checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            provenance=frozen_provenance,
            environment={name: os.environ.get(name) for name in ('FREETOKEN_BANK_CUDA_ALLOC', 'OMP_NUM_THREADS')},
            ram_bytes=os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES'),
            storage='pinned RAM experts; file/page cache used at startup only; no NVMe expert streaming',
            median_ms_per_token=statistics.median(r['ms_per_token'] for r in results),
            median_tok_s=statistics.median(r['tok_s'] for r in results),
            min_tok_s=min(r['tok_s'] for r in results), max_tok_s=max(r['tok_s'] for r in results), runs=results)
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
    finally:
        model.engine.shutdown()


if __name__ == '__main__':
    main()
