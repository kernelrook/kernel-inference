# Qwen3.8-Flash-Next expert predictor

The initial predictor copies each real router's weights. It snapshots the residual
streams before attention/GDN and applies that layer's MLP hyper-connection mixer
to predict routing. Staging now runs the extra mixer on the auxiliary stream
alongside attention. Actual routing uses the mixer after
attention/GDN. This untrained approximation measured 78.36% aggregate top-10
accuracy on three prompts, across all 48 layers, excluding warmup and prefill.
The GPT-OSS norm-ratio initializer does not apply to this architecture.

Build a checkpoint without loading the expert weights or using the GPU:

```bash
uv run --no-sync python scripts/build_qwen4_predictor.py \
  --model /path/to/models/Qwen3.8-Flash-Next-NVFP4 \
  --output results/qwen3.8-predictor/initializer.pt
```

Run shadow prediction:

```bash
uv run --no-sync ft serve --model /path/to/models/Qwen3.8-Flash-Next-NVFP4 \
  --moe-strategy offload --moe-cache-auto \
  --moe-predictor-checkpoint results/qwen3.8-predictor/initializer.pt \
  --moe-predictor-transfer-mode none \
  --moe-predictor-k 10 \
  --moe-predictor-report results/qwen3.8-predictor/runtime-report.json
```

TP=1 supports shadow measurement and GPU staging. Forecasts never replace
authoritative router decisions. Decode graphs
collect on-device counters, excluding padded rows. Prefill is excluded.
The shared expert is always executed and is excluded from prediction accuracy.

`aggregate_accuracy.accuracy_pct` reports the percentage of correct
selected-expert predictions. Its numerator and denominator are retained:
correct selected-expert predictions divided by
actual expert selections over all measured decode tokens and all layers, using
10 predictions for the checkpoint's actual top-10 routing. It includes warmups
unless counters are explicitly reset. Per-layer metrics and wider forecast
recalls are retained separately. This is not token-output accuracy or the
fraction of tokens with perfect predictions across every layer.

Plain LRU stays the default because no predictor transfer mode is faster
on a realistic warm cache; see
[Fitted predictor and admission](#fitted-predictor-and-admission). Enable
four-expert staging explicitly:

```bash
uv run --no-sync ft serve --model /path/to/models/Qwen3.8-Flash-Next-NVFP4 \
  --moe-strategy offload --moe-cache-auto \
  --moe-predictor-checkpoint results/qwen3.8-predictor/initializer.pt \
  --moe-predictor-transfer-mode staging
```

This uses four staging slots, a transfer budget of four, and candidate cutoff
four. Only missing experts among the four highest-ranked
forecasts are copied from mapped pinned RAM while attention/GDN executes.
Four slots are reserved from the existing GPU cache, leaving the rest for LRU.
At demand, the main stream joins staging; useful staged experts are copied to
their persistent slots and other misses load normally from RAM. Unused
predictions never evict persistent experts. `--moe-prefetch-scheduler none`
prevents competing prefetch paths. GPU offload and batch size one are required.

Use `--moe-predictor-transfer-mode none` to return to shadow mode. The report
includes staged/consumed transfers and wasted bytes. Coverage after joining
staging does not establish that copies completed before demand.

Ten-expert staging is also supported:

```bash
uv run --no-sync ft serve --model /path/to/models/Qwen3.8-Flash-Next-NVFP4 \
  --moe-strategy offload --moe-cache-auto \
  --moe-predictor-checkpoint results/qwen3.8-predictor/initializer.pt \
  --moe-predictor-transfer-mode staging \
  --moe-predictor-staging-slots 10 \
  --moe-predictor-staging-budget 10 \
  --moe-predictor-staging-candidates 10
```

The local R9700 comparison used 1792 total cache slots, three prompts, 128
completion tokens and five measured repetitions per prompt after warmup:

| Mode | Decode tokens/s | Change versus LRU |
| --- | ---: | ---: |
| Plain LRU, predictor disabled | 19.33 | - |
| Four staging slots/budget/candidates | 15.61 | -19.24% |
| Ten staging slots/budget/candidates | 14.76 | -23.66% |

Both staging settings matched control logits exactly over 112 captured token
rows, and all uninstrumented 128-token outputs matched LRU. All 42 GPU
component cases passed. Ten-expert staging reached 89.30% coverage after
waiting, but 34.60% of its staged transfers were unused; the four-expert case
reached 71.60% coverage with 13.97% unused transfers. Neither improved throughput.
These are sequential direct-engine measurements, not HTTP serving rates or
independent process-paired confidence intervals. Automatic cache sizing (`--moe-cache-auto`)
differs from the fixed allocation used here.

For ordinary LRU without predictor overhead:

```bash
uv run --no-sync ft serve --model /path/to/models/Qwen3.8-Flash-Next-NVFP4 \
  --moe-strategy offload --moe-cache-auto \
  --moe-predictor-transfer-mode none \
  --moe-predictor-checkpoint ''
```

Further local measurements moved the forecast mixer onto the auxiliary stream:
four-expert staging rose to 16.11 tokens/s, with unchanged predictions and exact
control logits. It still trailed plain LRU.

Increasing LRU capacity through automatic cache sizing helped more:

| LRU configuration | Total expert slots | Decode tokens/s |
| --- | ---: | ---: |
| Fixed cache | 1792 | 19.33 |
| Automatic cache, memory ratio 0.85 | 6614 | 21.55 |
| Automatic cache, memory ratio 0.88 | 6982 | 21.64 |

Each run used the same three prompts and five measured repetitions. All 15
outputs matched the fixed-cache control; each automatic configuration also
matched all 112 captured control logit rows exactly. The 0.4% difference between
the automatic configurations does not establish a repeatable gain. The launcher
uses 0.85 for more GPU headroom, with the predictor disabled. These measurements
compare local engine configurations, not a pristine-main baseline or HTTP rates.

At the fixed cache size, ten-expert staging covered 73.74% of persistent-cache
misses, while four-expert staging covered 30.21%. Thus the 78.36% predictor recall
does identify useful misses. Its latency and speculative transfer costs still
outweighed that benefit in these runs. Counters measure coverage after waiting;
they do not measure whether predictions met the demand deadline.

Qwen prediction now ranks with a deterministic sorting network and prefix scan,
replacing quadratic expert comparisons. Isolated graph measurements at 512
experts reduced ranking plus staging selection from 406.86 to 9.23 microseconds
per layer; linear scoring took 15.94 microseconds. All 53 component cases passed,
including exact ranking/transfer-plan comparisons with ties and padded expert
counts. These kernel measurements exclude the forecast mixer, transfers and
model contention. Full-model throughput with this sorter is not yet measured;
the earlier staging rates above use the quadratic implementation.

## Fitted predictor and admission

The initializer misses the attention/GDN contribution to each router input.
`scripts/fit_qwen4_predictor.py` fits, per layer, a ridge regression from the
forecast input to the router-logit residual and folds it into the predictor
weight and bias, so scoring cost is unchanged. Capture eager decode traces, then
fit:

```bash
uv run --no-sync python benchmarks/bench_qwen4_predictor.py \
  --model /path/to/models/Qwen3.8-Flash-Next-NVFP4 --tokens 160 \
  --trace results/qwen3.8-predictor/trace-001 --output results/qwen3.8-predictor/trace-001.json
uv run --no-sync python benchmarks/bench_qwen4_predictor.py \
  --model /path/to/models/Qwen3.8-Flash-Next-NVFP4 --tokens 256 --trace-extra \
  --trace results/qwen3.8-predictor/trace-002 --output results/qwen3.8-predictor/trace-002.json
uv run --no-sync python scripts/fit_qwen4_predictor.py \
  --trace results/qwen3.8-predictor/trace-001 --trace results/qwen3.8-predictor/trace-002 \
  --output results/qwen3.8-predictor/fitted-002.pt
```

The fit used 56 training prompts (12,744 decode tokens). The three benchmark
prompts are held out, and ridge strength is chosen on held-back training
prompts. Held-out top-10 accuracy rose from 78.57% to 87.33% offline. In the
engine with decode graphs, the setup that measured 78.36% now measures 87.30%.
The largest gains are at the first layer (5% to 71%) and the last (50% to 85%).
Qwen predictor weights are stored in bf16 on the GPU, which changed held-out
accuracy by less than 0.01 points. The scoring kernel processes two to four experts per
program; isolated per-layer scoring fell from 17.0 to 11.7 microseconds with
fp32 weights and from 15.7 to 7.8 microseconds with bf16.

The Qwen forecast mixer replaces hipBLASLt's skinny down-projection GEMM with
the same GEMV kernel (53 to 13 microseconds per layer), skipping the unused
inject rows. Only forecasts read it, so model numerics are unchanged; with layer
weights cold in cache the whole forecast mix fell from 77 to 39 microseconds.

`--moe-predictor-transfer-mode admission` replaces reserved staging slots. While
attention/GDN runs, the top `--moe-predictor-staging-candidates` forecasts are
admitted directly into the persistent LRU cache on the auxiliary stream, through
the same LRU kernel and fused copy as demand misses. Resident candidates are only
touched. The demand path then finds admitted experts resident, so there is no
second staging-to-persistent copy and no capacity is reserved. A wrong forecast
costs one LRU eviction and one transfer. Admission requires GPU offload, the LRU
policy, mapped pinned banks, `--moe-prefetch-scheduler none` and batch size one.

Admission looks fast only when the measured prompts were already used to warm
the cache. The default benchmark settles on the same three prompts it then
replays five times. Under that replay, automatic cache sizing (memory ratio 0.85)
and 128 tokens gave:

| Mode (replayed prompts) | Predictor | Decode tokens/s | Change versus LRU | GPU coverage | Unused admissions |
| --- | --- | ---: | ---: | ---: | ---: |
| Plain LRU (three runs) | - | 21.57-21.63 | - | 82.5% | - |
| Shadow, main stream | fitted | 18.82 | -12.8% | 82.5% | - |
| Admission, 4 candidates | fitted | 24.92 | +15.5% | 87.2% | 3.0% |
| Admission, 6 candidates (three runs) | fitted | 24.96-25.10 | +15.4 to +16.3% | 90.5% | 5.9% |
| Admission, 10 candidates (four runs) | fitted | 20.48-25.21 | -5.3 to +16.8% | 97.0% | 20.3% |
| Admission, 10 candidates | initializer | 24.82 | +15.0% | 95.2% | 32.1% |

Ten-candidate admission was bimodal across processes, about 25.2 or 20.5
tokens/s, for reasons not established. A warm cache of different requests is the
realistic serving case. Warming on three unseen training prompts and measuring
each benchmark prompt once for 64 tokens (`--settle-unseen 3 --repetitions 1
--tokens 64`):

| Mode (unseen warm cache) | Decode tokens/s | Change versus LRU |
| --- | ---: | ---: |
| Plain LRU | 20.82 | - |
| Shadow on the auxiliary stream, no transfers | 19.62 | -5.8% |
| Admission, 6 candidates | 19.86 | -4.6% |

Those 64-token runs only cover each request's cache ramp. With 1024 tokens per
prompt from a cold start, throughput settles after the first 64 tokens and then
stays flat. The benchmark's `steady_tokens_s` excludes that first window and any
text after the first EOS:

| Mode (1024 tokens, cold start) | First 64 tokens | Steady tokens/s | Change versus LRU |
| --- | ---: | ---: | ---: |
| Plain LRU | 20.75 | 22.09 | - |
| Admission, 6 candidates | 19.93 | 20.68 | -6.4% |

Admission raised GPU coverage to 92% but stayed slower, and all outputs matched.

The forecast chain itself costs about as much as admission saves: same-layer
attention/GDN is too short to hide the mixer, scoring, ranking and LRU update,
so even shadow prediction on the auxiliary stream slows decode. Halving the
mixer moved a cold-cache admission run only from 19.62 to 19.80 tokens/s.
Admission therefore stays experimental and the launcher keeps plain LRU. All
outputs matched plain LRU in every mode.

A longer horizon is the likely way forward. Offline, fitting the same ridge
correction from layer L's forecast input to layer L+1's router logits gives
67.7% held-out top-10 accuracy (58% with layer L+1's raw router), with about one
full layer of time to hide the forecast and transfers.

These are sequential direct-engine measurements, not HTTP serving rates.
