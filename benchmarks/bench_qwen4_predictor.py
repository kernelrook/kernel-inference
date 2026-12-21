"""Measure aggregate Qwen4Exp shadow-predictor accuracy on fixed decode workloads."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

import torch
from kernel_inference.core import SamplingParams
from kernel_inference.llm import LLM as _BaseLLM
from kernel_inference.message import DetokenizeMsg
from kernel_inference.mm.config import ENCODER_KINDS, MultimodalConfig


class LLM(_BaseLLM):
    def offline_send_result(self, reply):
        if (getattr(self, "research_request_started", None) is not None
                and self.research_first_token_at is None
                and any(isinstance(msg, DetokenizeMsg) for msg in reply)):
            self.research_first_token_at = time.perf_counter()
        super().offline_send_result(reply)
        for msg in reply:
            # The offline client strips final EOS even with ignore_eos; account for all engine steps.
            if isinstance(msg, DetokenizeMsg) and msg.finished and msg.next_tokens and msg.next_tokens[-1] in self.eos_token_ids:
                self.status_map[msg.uid].output_ids.append(msg.next_tokens[-1])


WINDOW_STEPS = 64
PROMPTS = [
    'Explain how a train travelling 120 miles at 40 mph and 180 miles at 60 mph has an average speed of 50 mph. Show the calculations.',
    'Write a Python function to merge overlapping intervals. Explain its correctness, complexity, and edge cases.',
    'Explain how photosynthesis and cellular respiration exchange energy and matter. Compare their roles in an ecosystem.',
]


# Long single requests for steady-state cache studies (the user measures the last 15 s after 30-60 s).
LONG_PROMPTS = [
    'Write a complete, detailed tutorial of at least 3000 words on building a replicated key-value store in Go: '
    'architecture, the write path, Raft-style replication, snapshots, failure handling and testing, with full code '
    'for every component and an explanation after each listing. Do not summarize or stop early.',
    'Write a long technical report of at least 3000 words comparing techniques for fast language-model inference: '
    'KV caching, paged attention, speculative decoding, quantization formats, mixture-of-experts offloading and '
    'kernel fusion. Give equations, worked numerical examples, trade-offs and a closing comparison table.',
]

# Disjoint from PROMPTS so trace-fitted predictors are evaluated on unseen prompts.
TRACE_PROMPTS = [
    'Write a short story about a lighthouse keeper who finds a message in a bottle.',
    'Translate into French and German: The meeting has been moved to Thursday afternoon because the client is travelling.',
    'Implement a thread-safe LRU cache in Rust and explain the ownership decisions.',
    'What were the main causes of the French Revolution? Answer in a structured list.',
    'Solve for x: 3x^2 - 12x + 9 = 0. Then explain the discriminant and what it tells us.',
    'Write a SQL query that finds the top three customers by revenue per region, with window functions.',
    'Summarise the trade-offs between microservices and a monolith for a five-person startup.',
    'Compose a haiku sequence about autumn in Kyoto, then explain the imagery you chose.',
    'Explain how TCP congestion control works, covering slow start, AIMD and fast retransmit.',
    'Draft a polite email declining a job offer while keeping the door open for the future.',
    'Describe the life cycle of a star from nebula to white dwarf or neutron star.',
    'Write a bash script that backs up a directory with rotation, keeping the last seven archives.',
    'Give a beginner workout plan for three days a week and explain progressive overload.',
    'Prove that the square root of two is irrational, and explain each step plainly.',
    'Explain the difference between a Roth IRA and a traditional IRA with a numeric example.',
    'Write a JavaScript debounce function with TypeScript types and unit tests in Jest.',
]

# Second, larger training set; traces name these train-1NN so both sets fit together.
TRACE_PROMPTS_EXTRA = [
    'Explain the CAP theorem with a concrete example of a partition in a replicated database.',
    'Write a Python class for a min-heap without using heapq, with push, pop and heapify.',
    'Escribe un ensayo breve sobre la importancia de la biodiversidad en los bosques tropicales.',
    'What is the derivative of x^x? Derive it step by step using logarithmic differentiation.',
    'Write a cover letter for a junior data analyst position at a logistics company.',
    'Compare Kubernetes Deployments, StatefulSets and DaemonSets, with YAML examples.',
    'Tell me a bedtime story about a dragon who is afraid of the dark.',
    'Explain how vaccines train the adaptive immune system, including B cells and T cells.',
    'Return a JSON object describing three fictional books with title, author, year and genres.',
    'Write a C function that reverses a singly linked list in place and explain the pointer updates.',
    'What are the pros and cons of nuclear power compared with wind and solar?',
    'Explain Bayes theorem using a medical test example with false positives.',
    'Erkläre den Unterschied zwischen Wetter und Klima in einfachen Worten.',
    'Write a regular expression that validates IPv4 addresses and explain each part.',
    'Plan a three-day itinerary for Lisbon on a moderate budget, including food recommendations.',
    'Explain gradient descent, momentum and Adam, and when each tends to work better.',
    'Write a limerick about a cat who learned to program, then a sonnet on the same theme.',
    'Describe how a bill becomes law in the United States, step by step.',
    'Refactor this description into clean Go code: read lines from stdin, count word frequencies, print the top ten.',
    'Explain the difference between processes and threads, and how context switching works.',
    'How does compound interest work? Calculate the value of 10000 dollars at 5 percent for 20 years.',
    'Summarise the plot of Hamlet and discuss the theme of indecision.',
    'Write unit tests in pytest for a function that parses ISO 8601 dates.',
    'Explain what a monad is to a programmer who knows JavaScript promises.',
    'Give me ten creative names for a coffee shop run by retired astronauts, with taglines.',
    'Explain how public key cryptography and digital signatures work, using RSA as the example.',
    'What causes the seasons on Earth? Correct the common misconception about distance from the Sun.',
    'Write a React component for a searchable, paginated table with hooks.',
    'Explain the rules of chess castling and en passant with examples in algebraic notation.',
    'Analyse the time complexity of quicksort in the best, average and worst cases.',
    'Write a persuasive speech arguing that cities should invest in protected bike lanes.',
    '日本の四季について短い文章を書いてください。',
    'Explain how a transformer language model uses attention, with the equations.',
    'Describe the water cycle for a ten-year-old, then again for a university student.',
    'Write a Dockerfile for a Node.js web service with multi-stage builds and a non-root user.',
    'What is the difference between correlation and causation? Give three real-world examples.',
    'Solve this logic puzzle: three boxes are all mislabelled apples, oranges and mixed; you may draw one fruit from one box. How do you relabel them?',
    'Write a Haskell function computing the Fibonacci sequence lazily and explain laziness.',
    'Explain inflation, its common causes, and how central banks respond with interest rates.',
    'Write a short dialogue between a detective and a suspect in a 1920s noir style.',
]


def install_trace(engine, folder):
    """Record decode-time forecast inputs, router inputs and routing for offline predictor fitting."""
    from kernel_inference.core import get_global_ctx

    predictor = engine.expert_predictor
    layers = engine.model.model.layers.op_list
    count = len(layers)
    step = {}
    tokens = []
    original_begin = predictor.begin
    original_target = predictor.target

    def begin(layer_id, hidden):
        step[('forecast', layer_id)] = hidden[0].to('cpu', torch.bfloat16)
        return original_begin(layer_id, hidden)

    def target(layer_id, actual_ids):
        step[('ids', layer_id)] = actual_ids[0].to('cpu', torch.int16)
        original_target(layer_id, actual_ids)
        if layer_id == count - 1:
            tokens.append((torch.stack([step[('forecast', i)] for i in range(count)]),
                           torch.stack([step[('router', i)] for i in range(count)]),
                           torch.stack([step[('ids', i)] for i in range(count)])))
            step.clear()

    def gate_hook(layer_id, forward):
        def wrapped(hidden):
            if not get_global_ctx().batch.is_prefill:
                step[('router', layer_id)] = hidden[0].to('cpu', torch.bfloat16)
            return forward(hidden)
        return wrapped

    predictor.begin, predictor.target = begin, target
    for index, layer in enumerate(layers):
        layer.mlp.gate.forward = gate_hook(index, layer.mlp.gate.forward)

    def save(name, prompt, output_ids=None):
        forecast, router, ids = (torch.stack(column) for column in zip(*tokens))
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(dict(prompt=prompt, forecast=forecast, router=router, ids=ids, output_ids=output_ids), folder / f'{name}.pt')
        tokens.clear()
        return len(ids)

    return save


def bounded_auto_geometry(geometry, sources, max_bytes):
    from kernel_inference.engine.cache_budget import expert_bytes_per_slot

    if geometry[0] * expert_bytes_per_slot(sources) > max_bytes:
        raise ValueError('automatic expert cache exceeds the guarded byte budget')
    return geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--checkpoint', default='results/qwen3.8-predictor/initializer.pt')
    parser.add_argument('--tokens', type=int, default=1024)
    parser.add_argument('--context-tokens', type=int, default=1024)
    parser.add_argument('--mode', choices=['none', 'shadow', 'shadow-aux', 'staging', 'admission'], default='shadow')
    parser.add_argument('--capture-logits', action='store_true')
    parser.add_argument('--staging-experts', type=int, choices=[2, 4, 6, 8, 10], default=4)
    parser.add_argument('--staging-candidates', type=int, choices=[4, 10])
    parser.add_argument('--repetitions', type=int, default=1)
    parser.add_argument('--cache-size', type=int, default=1792)
    parser.add_argument('--cache-auto', action='store_true')
    parser.add_argument('--memory-ratio', type=float, choices=[.85, .88], default=.85)
    parser.add_argument('--settle-unseen', type=int, default=0, help='warm the cache with this many training prompts instead of the measured ones')
    parser.add_argument('--no-settle', action='store_true', help='skip the unmeasured cache-warming pass (short A/B checks)')
    parser.add_argument('--trace-extra', action='store_true', help='trace only the larger training prompt set')
    parser.add_argument('--trace-long', action='store_true', help='trace only the long-generation prompts')
    parser.add_argument('--mtp-long', type=Path, help='run the long prompts greedy and sampled under --spec-type mtp or mtp-shadow; save outputs and per-position drafts')
    parser.add_argument('--max-extend-tokens', type=int, help='prefill chunk size (default: min(2048, context))')
    parser.add_argument('--mtp-plain-reference', action='store_true', help='--mtp-long under spec: first run each prompt without speculation')
    parser.add_argument('--mtp-profile', type=Path, help='spec mode, eager: profile plain decode and spec decode on the first long prompt')
    parser.add_argument('--sample', action='store_true', help='steady runs sample at temperature 1.0, top_k 20, top_p 0.95')
    parser.add_argument('--mtp-short', action='store_true', help='--mtp-long over the benchmark PROMPTS instead of the long prompts')
    parser.add_argument('--mtp-greedy-only', action='store_true', help='--mtp-long: skip the sampled generations')
    parser.add_argument('--capture-long', type=Path, help='save final residual streams of each long prompt, greedy and sampled (eager), for offline MTP evaluation')
    parser.add_argument('--trace', type=Path, help='write per-prompt routing traces to this folder (eager decode)')
    parser.add_argument('--cache-stats', action='store_true', help='record LRU active/miss counters per 64-step window')
    # the server's speculative flags; the FREETOKEN_QWEN_MTP* variables of older research scripts give the defaults
    mtp_env = {'spec': 'mtp', 'shadow': 'mtp-shadow'}.get(os.environ.get('FREETOKEN_QWEN_MTP', ''), 'none')
    parser.add_argument('--spec-type', choices=['none', 'mtp', 'mtp-shadow'], default=mtp_env)
    parser.add_argument('--draft-max', type=int, default=int(os.environ.get('FREETOKEN_QWEN_MTP_DRAFTS', '1')))
    parser.add_argument('--draft-min', type=int, default=0)
    parser.add_argument('--draft-p-min', type=float, default=0.0)
    parser.add_argument('--draft-vocab', default=os.environ.get('FREETOKEN_QWEN_MTP_DRAFT_VOCAB'))
    parser.add_argument('--draft-vocab-size', type=int, default=int(os.environ.get('FREETOKEN_QWEN_MTP_DRAFT_TOKENS', '32768')))
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.trace and args.mode != 'shadow':
        parser.error('tracing requires shadow mode')
    if not 2 <= args.tokens <= (4096 if args.trace_long or args.capture_long or args.mtp_long else 1024):
        parser.error('require 2..1024 completion tokens (4096 for --trace-long)')
    if args.context_tokens < 32:
        parser.error('context must hold at least 32 tokens')
    if args.repetitions < 1:
        parser.error('require positive repetitions')
    if 'FREETOKEN_RESOURCE_PLAN' not in os.environ:
        parser.error('run through the existing full-model resource guard')
    if 'rocprofiler-sdk' in os.environ.get('LD_PRELOAD', ''):
        # This process is already traced; helper subprocesses inherit the preload and can hang at exit.
        os.environ.pop('LD_PRELOAD')
    torch.set_num_threads(4)
    torch.manual_seed(0)
    flags = dict(max_running_req=1, attention_backend='auto', cache_type='naive',
        cuda_graph_max_bs=1, memory_ratio=args.memory_ratio, num_token_override=args.context_tokens,
        max_seq_len_override=args.context_tokens, max_extend_tokens=min(2048, args.context_tokens), expert_load='serial',
        moe_strategy='offload', moe_cache_size=args.cache_size, moe_cache_policy='lru',
        moe_prefetch_scheduler='none', moe_prefill_overlap=False, ple_backend='disk',
        moe_predictor_checkpoint=args.checkpoint, moe_predictor_k=10,
        moe_predictor_transfer_mode='none',
        mm=MultimodalConfig(disabled_encoders=frozenset(ENCODER_KINDS)))
    flags.update(spec_type=args.spec_type, draft_max=args.draft_max, draft_min=args.draft_min,
                 draft_p_min=args.draft_p_min, draft_vocab=args.draft_vocab, draft_vocab_size=args.draft_vocab_size)
    if args.max_extend_tokens:
        flags['max_extend_tokens'] = args.max_extend_tokens
    if args.cache_auto:
        flags.update(moe_cache_size=0, moe_cache_auto=True, kv_reserve_tokens=args.context_tokens)
        from kernel_inference.engine.engine import Engine

        resource_plan = json.loads(os.environ['FREETOKEN_RESOURCE_PLAN'])
        if not resource_plan.get('cache_auto'):
            parser.error('automatic sizing requires an explicit guarded byte budget')
        original_auto = Engine._resolve_auto_moe_cache_size
        def guarded_auto(self, config, banks, method=None, **kwargs):
            geometry = original_auto(self, config, banks, method, **kwargs)
            return bounded_auto_geometry(geometry, banks.sources, resource_plan['max_expert_cache_bytes'])
        Engine._resolve_auto_moe_cache_size = guarded_auto
    if args.cache_stats:
        flags['moe_collect_stats'] = True
    if args.trace or args.capture_long or args.mtp_profile:
        # Host copies of per-layer tensors cannot run inside graph replay.
        flags['cuda_graph_max_bs'] = 0
    if args.mode == 'none':
        flags['moe_predictor_checkpoint'] = None
    elif args.mode == 'staging':
        flags.update(moe_predictor_transfer_mode='staging', moe_predictor_staging_slots=args.staging_experts,
                     moe_predictor_staging_budget=args.staging_experts,
                     moe_predictor_staging_candidates=args.staging_candidates or args.staging_experts)
    elif args.mode == 'admission':
        flags.update(moe_predictor_transfer_mode='admission', moe_predictor_staging_candidates=args.staging_experts)
    restore = None
    if args.capture_logits:
        import importlib.util
        from kernel_inference.engine.sample import Sampler

        spec = importlib.util.spec_from_file_location('logit_capture', 'scripts/logit_capture.py')
        capture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(capture)
        manifest = Path(args.output).with_suffix('.capture.json')
        restore = capture.install_hooks(LLM, Sampler, manifest)
    sources = [Path(__file__), Path('scripts/build_qwen4_predictor.py'),
        Path('python/kernel_inference/moe/qwen4_predictor.py'),
        Path('python/kernel_inference/moe/gpt_oss_predictor.py'),
        Path('python/kernel_inference/moe/gpt_oss_predictor_kernels.py'),
        Path('python/kernel_inference/moe/predictor_rank.py'),
        Path('python/kernel_inference/moe/gpt_oss_predictor_staging.py'),
        Path('python/kernel_inference/models/qwen4_exp/model.py'),
        Path('python/kernel_inference/models/qwen4_exp/moe.py'),
        Path('python/kernel_inference/models/qwen4_exp/mtp.py'),
        Path('python/kernel_inference/engine/engine.py')]
    sources += sorted(Path('python/kernel_inference/kernel/triton').rglob('*.py'))
    sources += [Path(p) for p in ('python/kernel_inference/layers/moe.py',
        'python/kernel_inference/layers/quantization/linear/unquantized.py',
        'python/kernel_inference/models/qwen4_exp/hc.py', 'python/kernel_inference/moe/fused_nvfp4.py',
        'python/kernel_inference/moe/offload_cache.py')]
    provenance = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    if args.mode == 'shadow-aux':
        from kernel_inference.moe.qwen4_predictor import Qwen4Predictor
        # Shadow prediction on the auxiliary stream (set before graph capture) isolates overlap from transfer cost.
        original_init = Qwen4Predictor.__init__
        def aux_init(self, *a, **k):
            original_init(self, *a, **k)
            self.prediction_stream = torch.cuda.Stream()
        Qwen4Predictor.__init__ = aux_init
    model = LLM(args.model, **flags)
    runs = []
    try:
        predictor = model.engine.expert_predictor
        def sampling_for(input_ids):
            tokens = min(args.tokens, args.context_tokens - len(input_ids))
            if tokens < 2:
                raise ValueError('prompt leaves fewer than two completion tokens in the context budget')
            if args.sample:
                # the checkpoint's recommended sampling (generation_config.json)
                return SamplingParams(temperature=1.0, top_k=20, top_p=0.95, max_tokens=tokens, ignore_eos=True)
            return SamplingParams(temperature=0, max_tokens=tokens, ignore_eos=True)
        eos_ids = set(json.loads((Path(args.model) / 'generation_config.json').read_text())['eos_token_id'])
        warmup = model.generate([PROMPTS[0]], SamplingParams(temperature=0, max_tokens=16, ignore_eos=True))
        torch.cuda.synchronize()
        if predictor is not None:
            predictor.reset()
        def encode(prompt):
            rendered = model.tokenizer.apply_chat_template(
                [dict(role='user', content=prompt)], tokenize=False, add_generation_prompt=True)
            return model.tokenizer.encode(rendered)
        inputs = [encode(prompt) for prompt in PROMPTS]
        if args.mtp_profile:
            from torch.profiler import ProfilerActivity, profile
            shadow = model.engine._mtp_shadow
            input_ids = encode(LONG_PROMPTS[0])
            greedy = lambda n: SamplingParams(temperature=0, max_tokens=n, ignore_eos=True)
            model.generate([input_ids], greedy(96))  # warm the expert cache and every kernel
            args.mtp_profile.mkdir(parents=True, exist_ok=True)
            summary = {}
            for name, enabled in (('plain', False), ('spec', True)):
                shadow.enabled = enabled
                shadow.reset()
                torch.cuda.synchronize()
                # GPU activity only: CPU events overflow the guard's RAM cap next to the pinned banks
                with profile(activities=[ProfilerActivity.CUDA]) as prof:
                    model.generate([input_ids], greedy(32))
                    torch.cuda.synchronize()
                kernels = [(e.key, e.device_time_total, e.count) for e in prof.key_averages() if e.device_time_total > 0]
                summary[name] = dict(kernels=kernels, steps=dict(verify=getattr(shadow, 'verify_steps', 0),
                                     free=getattr(shadow, 'free_steps', 0), fallback=getattr(shadow, 'fallback_steps', 0)))
            Path(args.output).write_text(json.dumps(summary, indent=1))
            return
        if args.mtp_long:
            shadow = model.engine._mtp_shadow
            if shadow is None:
                raise SystemExit('--mtp-long needs --spec-type mtp or mtp-shadow')
            files = []
            for i, prompt in enumerate(PROMPTS if args.mtp_short else LONG_PROMPTS):
                input_ids = encode(prompt)
                budget = min(args.tokens, args.context_tokens - len(input_ids))
                modes = (('greedy', SamplingParams(temperature=0, max_tokens=budget, ignore_eos=True)),
                         ('sampled', SamplingParams(temperature=1.0, top_k=20, top_p=0.95, max_tokens=budget)))
                runs = [(mode, sampling, True) for mode, sampling in (modes[:1] if args.mtp_greedy_only else modes)]
                if args.mtp_plain_reference and hasattr(shadow, 'enabled'):
                    runs = [(mode + '-plain', sampling, False) for mode, sampling, _ in runs] + runs
                for mode, sampling, enabled in runs:
                    if hasattr(shadow, 'enabled'):
                        shadow.enabled = enabled
                    shadow.reset()
                    start = time.perf_counter()
                    out = model.generate([input_ids], sampling)[0]
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    summary = shadow.summary()
                    (drafts,) = shadow.drafts.values()
                    name = f'long-{i}-{mode}'
                    args.mtp_long.mkdir(parents=True, exist_ok=True)
                    torch.save(dict(prompt_ids=input_ids, output_ids=out['token_ids'], drafts=torch.stack(drafts).cpu(), mode=mode),
                               args.mtp_long / f'{name}.pt')
                    files.append(dict(name=name, prompt_tokens=len(input_ids), output_tokens=len(out['token_ids']),
                                      wall_s=elapsed, **summary))
                    print(json.dumps({k: v for k, v in files[-1].items() if k != 'acceptance_by_64'}), flush=True)
            Path(args.output).write_text(json.dumps(dict(mtp_long=str(args.mtp_long), files=files,
                flags={k: v for k, v in flags.items() if k != 'mm'}, source_sha256=provenance), indent=2))
            return
        if args.capture_long:
            # Decode reaches the final mixer through combine_then_mix (the folded combine), prefill through mix.
            mixer = model.engine.model.model.hyper_connection_mixer
            captured = []
            original_mix, original_combine = mixer.mix, mixer.combine_then_mix

            def mix(hidden):
                captured.append(hidden.to('cpu', copy=True))
                return original_mix(hidden)

            def combine_then_mix(prev, R, y, s):
                out = original_combine(prev, R, y, s)
                captured.append(out[0].to('cpu', copy=True))
                return out
            mixer.mix, mixer.combine_then_mix = mix, combine_then_mix
            files = []
            for i, prompt in enumerate(LONG_PROMPTS):
                input_ids = encode(prompt)
                budget = min(args.tokens, args.context_tokens - len(input_ids))
                modes = (('greedy', SamplingParams(temperature=0, max_tokens=budget, ignore_eos=True)),
                         ('sampled', SamplingParams(temperature=1.0, top_k=20, top_p=0.95, max_tokens=budget)))
                for mode, sampling in modes[:1] if args.mtp_greedy_only else modes:
                    captured.clear()
                    out = model.generate([input_ids], sampling)[0]
                    torch.cuda.synchronize()
                    args.capture_long.mkdir(parents=True, exist_ok=True)
                    name = f'long-{i}-{mode}'
                    torch.save(dict(prompt_ids=input_ids, output_ids=out['token_ids'], hidden=torch.cat(captured), mode=mode,
                                    sampling=dict(temperature=sampling.temperature, top_k=sampling.top_k, top_p=sampling.top_p)),
                               args.capture_long / f'{name}.pt')
                    files.append(dict(name=name, prompt_tokens=len(input_ids), output_tokens=len(out['token_ids'])))
                    print(json.dumps(files[-1]), flush=True)
            Path(args.output).write_text(json.dumps(dict(capture=str(args.capture_long), files=files,
                flags={k: v for k, v in flags.items() if k != 'mm'}, source_sha256=provenance), indent=2))
            return
        if args.trace:
            save = install_trace(model.engine, args.trace)
            traced = []
            names = [f'train-{i:02d}' for i in range(len(TRACE_PROMPTS))] + [f'eval-{i}' for i in range(len(PROMPTS))]
            prompts = TRACE_PROMPTS + PROMPTS
            if args.trace_extra:
                names, prompts = [f'train-1{i:02d}' for i in range(len(TRACE_PROMPTS_EXTRA))], TRACE_PROMPTS_EXTRA
            if args.trace_long:
                names, prompts = [f'long-{i}' for i in range(len(LONG_PROMPTS))], LONG_PROMPTS
            for name, prompt in zip(names, prompts):
                input_ids = encode(prompt)
                result = model.generate([input_ids], sampling_for(input_ids))
                torch.cuda.synchronize()
                traced.append(dict(name=name, tokens=save(name, prompt, result[0]['token_ids'])))
                print(json.dumps(traced[-1]), flush=True)
            Path(args.output).write_text(json.dumps(dict(trace=str(args.trace), files=traced,
                predictor=predictor.statistics()['aggregate_accuracy'], flags={k: v for k, v in flags.items() if k != 'mm'},
                checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                source_sha256=provenance), indent=2))
            return
        if not args.capture_logits and not args.no_settle:
            # Warming on other prompts measures a warm cache without replaying the measured sequences.
            settle = [encode(p) for p in TRACE_PROMPTS[:args.settle_unseen]] if args.settle_unseen else inputs
            for input_ids in settle:
                model.generate([input_ids], sampling_for(input_ids))
            torch.cuda.synchronize()
            if predictor is not None:
                predictor.reset()
        original_forward = model.engine.forward_batch
        decode_starts = []
        # Both clocks, so step boundaries line up with profiler timestamps in either domain.
        decode_clocks = []
        lru_stats = model.engine.moe_offload_cache.lru_stats if args.cache_stats else None
        # Bytes one demand miss moves: a cache row of every bank (weights and scales).
        expert_bytes = sum(cache[0].nbytes for _, cache in model.engine.moe_offload_cache.banks)
        stat_marks = []
        def timed_forward(batch, sample_args):
            if not batch.is_prefill:
                if lru_stats is not None and len(decode_starts) % WINDOW_STEPS == 0:
                    # Ordered on the engine stream, so each mark holds the counters before this step.
                    stat_marks.append(lru_stats.sum(0))
                decode_starts.append(time.perf_counter())
                decode_clocks.append((time.clock_gettime_ns(time.CLOCK_MONOTONIC), time.clock_gettime_ns(time.CLOCK_BOOTTIME)))
            return original_forward(batch, sample_args)
        model.engine.forward_batch = timed_forward
        for run_index in range(args.repetitions * len(PROMPTS)):
            prompt_index = run_index % len(PROMPTS)
            prompt, input_ids = PROMPTS[prompt_index], inputs[prompt_index]
            decode_starts.clear()
            decode_clocks.clear()
            stat_marks.clear()
            model.research_request_started = time.perf_counter()
            model.research_first_token_at = None
            output = model.generate([input_ids], sampling_for(input_ids))[0]
            torch.cuda.synchronize()
            finished = time.perf_counter()
            decode_clocks.append((time.clock_gettime_ns(time.CLOCK_MONOTONIC), time.clock_gettime_ns(time.CLOCK_BOOTTIME)))
            if lru_stats is not None:
                stat_marks.append(lru_stats.sum(0))
            ids = output['token_ids']
            if len(ids) != min(args.tokens, args.context_tokens - len(input_ids)):
                raise RuntimeError(f'Incomplete requested generation: got {len(ids)}, expected {min(args.tokens, args.context_tokens - len(input_ids))}')
            decode_seconds = finished - decode_starts[0]
            # Windowed rates show whether throughput is still climbing as the cache settles.
            marks = decode_starts[::WINDOW_STEPS] + [finished]
            windows = [(min(WINDOW_STEPS, len(decode_starts) - i * WINDOW_STEPS)) / (b - a)
                       for i, (a, b) in enumerate(zip(marks, marks[1:]))]
            # The first window is the per-request cache ramp; text past EOS repeats and inflates hit rates.
            eos = next((i for i, t in enumerate(ids) if t in eos_ids), len(ids))
            steady_end = eos // WINDOW_STEPS if eos < len(ids) else len(windows)
            steady = windows[1:steady_end]
            steady_sizes = [min(WINDOW_STEPS, len(decode_starts) - i * WINDOW_STEPS)
                            for i in range(1, steady_end)]
            steady_tokens = sum(steady_sizes)
            steady_seconds = sum(n / rate for n, rate in zip(steady_sizes, steady))
            cache_windows = None
            if lru_stats is not None:
                # Counter columns are flashlib Stat: ACTIVE, MISS, CALLS (one call per layer and step).
                marks_cpu = [mark.tolist() for mark in stat_marks]
                cache_windows = [dict(active=b[0] - a[0], missing=b[1] - a[1], layer_calls=b[2] - a[2])
                                 for a, b in zip(marks_cpu, marks_cpu[1:])]
                layers = len(model.engine.model.model.layers.op_list)
                for window in cache_windows:
                    steps = window['layer_calls'] / layers
                    window.update(misses_per_token=window['missing'] / steps if steps else None,
                                  hit_rate=1 - window['missing'] / window['active'] if window['active'] else None)
                tail = cache_windows[1:steady_end]
                totals = {key: sum(w[key] for w in tail) for key in ('active', 'missing', 'layer_calls')}
                steady_steps = totals['layer_calls'] / layers
                cache_steady = dict(**totals, misses_per_token=totals['missing'] / steady_steps if steady_steps else None,
                                    hit_rate=1 - totals['missing'] / totals['active'] if totals['active'] else None,
                                    h2d_bytes_per_token=totals['missing'] * expert_bytes / steady_steps if steady_steps else None)
            runs.append(dict(prompt=prompt, prompt_index=prompt_index, window_steps=WINDOW_STEPS,
                             window_tokens_s=windows, first_eos=eos if eos < len(ids) else None,
                             steady_tokens_s=sum(steady) / len(steady) if steady else None,
                             steady_tokens=steady_tokens, steady_seconds=steady_seconds,
                             steady_window_tokens_s=steady,
                             steady_effective_tokens_s=steady_tokens / steady_seconds if steady_seconds else None,
                             repetition=run_index // len(PROMPTS), input_ids=input_ids, output_ids=ids,
                             output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                             request_seconds=finished - model.research_request_started,
                             ttft_seconds=model.research_first_token_at - model.research_request_started,
                             decode_seconds=decode_seconds, decode_steps=len(decode_starts),
                             decode_tokens_s=(len(ids) - 1) / decode_seconds,
                             decode_ms_per_token=1000 * decode_seconds / (len(ids) - 1),
                             decode_clock_ns=list(decode_clocks),
                             **(dict(cache_windows=cache_windows, cache_steady=cache_steady) if cache_windows else {})))
            print(json.dumps(dict(completed_prompts=len(runs),
                                  accuracy=predictor.statistics()['aggregate_accuracy'] if predictor else None)), flush=True)
        report = predictor.statistics() if predictor else None
        expected_rows = sum(len(run['output_ids']) - 1 for run in runs) * len(model.engine.model.model.layers.op_list)
        if report is not None and report['samples'] != expected_rows:
            raise RuntimeError(f'Expected {expected_rows} token/layer observations, got {report["samples"]}')
        result = dict(mode=args.mode, capture_logits=args.capture_logits, predictor=report, runs=runs, warmup_excluded=True,
            resolved_total_cache_slots=predictor.stager.total_slots if predictor and predictor.stager
                else model.engine.moe_offload_cache.cache_size,
            warmup_output_ids=warmup[0]['token_ids'], flags={k: v for k, v in flags.items() if k != 'mm'},
            text_model_only=True, seed=0, timings_valid=not args.capture_logits, settled=not args.no_settle, settle_unseen=args.settle_unseen,
            checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
            model_config_sha256=hashlib.sha256((Path(args.model) / 'config.json').read_bytes()).hexdigest(),
            source_sha256=provenance, commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            benchmark_tokens=args.tokens, context_tokens=args.context_tokens,
            environment={key: os.environ.get(key) for key in ('GPU_MAX_HW_QUEUES', 'FREETOKEN_FUSED_COPY',
                'HIP_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'QWEN_PREDICTOR_RAM_FLOOR_GIB')},
            torch_version=torch.__version__, hip_version=torch.version.hip, kernel_inference_file=__import__('kernel_inference').__file__,
            expert_bytes=sum(cache[0].nbytes for _, cache in model.engine.moe_offload_cache.banks),
            gpu=torch.cuda.get_device_name(0), resource_plan=json.loads(os.environ['FREETOKEN_RESOURCE_PLAN']))
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2))
        if report is not None:
            print(json.dumps(report['aggregate_accuracy']), flush=True)
    finally:
        model.engine.shutdown()
        if restore is not None:
            restore()
        if args.cache_auto:
            Engine._resolve_auto_moe_cache_size = original_auto


if __name__ == '__main__':
    main()
