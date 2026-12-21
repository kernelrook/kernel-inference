# GPT-OSS predictive GPU staging

The predictor is a stateless, per-layer FP32 linear map with router bias. Its
input is the SAME token/layer's `GptOssDecoderLayer.forward` `input_layernorm`
output, immediately before `self_attn`. Targets are observed before cache-slot
remapping. The norm-aware initializer folds post-attention/input norm weights
into real router weights. `results/gpt-oss-predictor/initializer.pt` is untrained.
GPT-OSS 20B selects four of 32 experts; metadata supplies these dimensions.

## Configuration

`--moe-cache-policy predictive` selects the experimental staging path through
Kernel-inference's existing policy registry. `--moe-predictor-base-policy lru|exp-score`
independently chooses persistent eviction. This selector introduces no new
victim-selection algorithm: real demand still uses the base policy.

```bash
uv run --no-sync ki serve --model /path/to/models/gpt-oss-20b \
  --attention-backend triton --disable-moe-prefill-overlap \
  --max-running-requests 1 --graph 1 --num-tokens 4096 \
  --moe-strategy offload --moe-cache-size 68 --moe-cache-policy predictive \
  --moe-prefetch-scheduler none \
  --moe-predictor-base-policy lru \
  --moe-predictor-checkpoint results/gpt-oss-predictor/initializer.pt \
  --moe-predictor-k 12 --moe-predictor-staging-slots 1 \
  --moe-predictor-staging-budget 1 --moe-predictor-staging-candidates 2 \
  --moe-predictor-report results/gpt-oss-predictor/runtime-report.json
```

The tight budget is an experiment, not a claimed throughput improvement. Retain
other host/port/memory settings. Original safetensors weights are used; no
conversion is required. There is no NVMe expert tier in this implementation.

Alternatively keep `--moe-cache-policy lru` or `exp-score` and explicitly set
`--moe-predictor-transfer-mode staging`. A checkpoint with transfer mode `none`
runs shadow prediction. Ordinary LRU/exp-score without a checkpoint incurs no
predictor allocations, kernels, streams, counters or transfers.

Staging requires GPT-OSS, TP=1, GPU offload, batch size one, mapped pinned RAM,
and `--moe-prefetch-scheduler none`. Hybrid/CPU execution supports shadow
prediction. Restart to change staging/cache capacity.

## Execution and ownership

```text
same-layer pre-attention RMSNorm output
  +-> auxiliary stream: scores -> ranking/missing filter -> RAM->GPU staging
  +-> main stream: attention -> residual/norm -> authoritative router
        -> wait for staging -> base placement -> demand copy -> expert compute
```

The predictor owns scores, not slots. LRU/exp-score selects persistent victims.
`GptOssStaging` owns bounded transfer plans and reserved slots. The GPU's existing
allocation is partitioned into persistent capacity plus staging: total VRAM
does not increase. Prediction K, candidate cutoff and transfer budget are
separate. Already-resident candidates are removed before transfers.

Incorrect predictions remain in staging and never displace persistent experts.
Confirmed candidates use the shared demand copy from GPU staging to the chosen
persistent slot; missed predictions use RAM. One mixed-source kernel copies all
banks for either source. Actual router IDs/weights alone determine execution.
Staging slots become reusable after the joined demand path. Graph replay stays
enabled. Ranking, coverage and copy plans stay on GPU, without per-layer CPU
reads or host event waits.

Shutdown drains the engine stream and any outstanding auxiliary prediction or
staging before graph resources are released and the final report is written.
These waits execute only at shutdown when a predictor is enabled.

Expert banks remain pinned in RAM after startup. Engine startup releases unused
Torch pinned buffers once before loading banks. The GPT serial loader completes
one layer at a time, including pieces spread across shards. Neither changes
weights, quantization, or decode math.

## Metrics

Reports are cumulative decode-only, globally and per layer, excluding padded
rows. Prefill does not run the predictor; there is no recurrent request state.

- Recall@K: actual experts in predicted K / actual top-k.
- full_hit@K: fraction of token/layer rows containing every real expert.
- mean_missed@K: actual top-k minus mean intersection size.
- precision@K: mean intersection size / K.
- persistent_gpu_hit_rate: experts already persistently resident at demand.
- gpu_coverage_after_staging_wait: persistent plus staged real experts / demand.
- consumed_speculative_bytes: staged bytes subsequently selected by the router.
- wasted_speculative_bytes: staged bytes not selected before staging reuse.

Consumed bytes and coverage after waiting do not prove deadline-qualified hits.
`deadline_qualified_prediction_hit_rate` is currently null. Correct predictions
can still require a wait. Do not call raw recall GPU cache hit rate. Reports
are written after completed requests and shutdown, not per layer.

## Repeated benchmark

`benchmarks/bench_gpt_oss_predictor.py` uses the real engine/scheduler via `LLM`,
not HTTP/SSE. It fixes prompt, greedy sampling, seed, graph, cache capacity and
memory settings. A full generation warms the engine, followed by five measured
528-completion-token requests (527 decode steps; prefill produces token one).
It reports decode wall/GPU time, output hashes, cache/prediction counters,
bytes, environment and source provenance. Async durations are not summed into
wall time. No decode reads are attributed to NVMe.

Modes are `none` (LRU/exp-score), `shadow` (compute only), `staging` (live),
`record` (save forecasts, scores and true routing), `replay` (recorded forecasts)
and `oracle` (perfect recorded routing). Replay and oracle use contiguous GPU
arrays without neural prediction, through the SAME staging/admission path at
the normal same-layer prediction tap. IDs never enter model computation.
Each real token/layer is checked against recorded routing, with mismatches
rejected. Record first with identical prompt, token count and model, and
compare output hashes across modes.

The benchmark's compute-only mode uses the same auxiliary-stream fork/join and
hidden snapshot as live prediction, without staging or placement changes.
Ordinary server shadow prediction remains on the main stream. Earlier
`shadow-fused-final.json` measurements used serialized computation and are not
the canonical compute-only comparison.

```bash
uv run --no-sync python benchmarks/bench_gpt_oss_predictor.py \
  --mode none --policy lru --slots 256 --tokens 528 --repetitions 5 \
  --output results/gpt-oss-528/lru.json
```

Microbenchmarks diagnose predictor/copy cost; repeated end-to-end timings decide
whether staging is useful. High recall or coverage after waiting alone does not
justify recommending predictive transfers.
