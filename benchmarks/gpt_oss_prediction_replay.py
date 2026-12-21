"""Benchmark-only future routing replay; never supplies IDs to model computation."""
from pathlib import Path

import torch
import triton
import triton.language as tl

from kernel_inference.moe.gpt_oss_predictor import GptOssPredictor
from kernel_inference.moe.gpt_oss_predictor_kernels import rank_and_stage


@triton.jit
def record_router(Actual, Trace, Step, Enabled, LAYER: tl.constexpr, LAYERS: tl.constexpr,
                  TOP_K: tl.constexpr, STEPS: tl.constexpr, BLOCK_T: tl.constexpr):
    t = tl.arange(0, BLOCK_T)
    step = tl.load(Step)
    enabled = tl.load(Enabled) != 0
    ids = tl.load(Actual + t, t < TOP_K, 0)
    tl.store(Trace + (step * LAYERS + LAYER) * TOP_K + t, ids,
             enabled & (step < STEPS) & (t < TOP_K))
    if LAYER == LAYERS - 1:
        tl.store(Step, step + enabled.to(tl.int32))


@triton.jit
def oracle_scores(Trace, Step, Scores, LAYER: tl.constexpr, LAYERS: tl.constexpr,
                  TOP_K: tl.constexpr, E: tl.constexpr, STEPS: tl.constexpr,
                  BLOCK_E: tl.constexpr, BLOCK_T: tl.constexpr):
    e, t = tl.arange(0, BLOCK_E), tl.arange(0, BLOCK_T)
    step = tl.minimum(tl.load(Step), STEPS - 1)
    ids = tl.load(Trace + (step * LAYERS + LAYER) * TOP_K + t, t < TOP_K, -1)
    scores = tl.max(tl.where(e[:, None] == ids[None, :], TOP_K - t[None, :], -10000), 1).to(tl.float32)
    tl.store(Scores + e, scores, e < E)


@triton.jit
def verify_oracle(Actual, Trace, Step, Mismatches, LAYER: tl.constexpr, LAYERS: tl.constexpr,
                   TOP_K: tl.constexpr, STEPS: tl.constexpr, BLOCK_T: tl.constexpr):
    t = tl.arange(0, BLOCK_T)
    step = tl.load(Step)
    expected = tl.load(Trace + (tl.minimum(step, STEPS - 1) * LAYERS + LAYER) * TOP_K + t, t < TOP_K, -1)
    actual = tl.load(Actual + t, t < TOP_K, -2)
    found = tl.sum((actual[:, None] == expected[None, :]).to(tl.int32), 1) > 0
    tl.atomic_add(Mismatches, tl.sum(((~found) & (t < TOP_K)).to(tl.int64), 0), sem='relaxed')
    if LAYER == LAYERS - 1:
        tl.store(Step, step + 1)


@triton.jit
def record_forecast(Ids, Scores, SavedIds, SavedScores, Step, Enabled,
                    LAYER: tl.constexpr, LAYERS: tl.constexpr, E: tl.constexpr,
                    STEPS: tl.constexpr, BLOCK_E: tl.constexpr):
    e = tl.arange(0, BLOCK_E)
    step = tl.load(Step)
    valid = (tl.load(Enabled) != 0) & (step < STEPS) & (e < E)
    ids = tl.load(Ids + e, e < E, 0)
    scores = tl.load(Scores + ids, e < E, 0)
    base = (step * LAYERS + LAYER) * E
    tl.store(SavedIds + base + e, ids, valid)
    tl.store(SavedScores + base + e, scores, valid)


@triton.jit
def replay_scores(Ids, Values, Step, Scores, LAYER: tl.constexpr, LAYERS: tl.constexpr,
                  E: tl.constexpr, STEPS: tl.constexpr, BLOCK_E: tl.constexpr):
    e = tl.arange(0, BLOCK_E)
    step = tl.minimum(tl.load(Step), STEPS-1)
    base = (step * LAYERS + LAYER) * E
    ids = tl.load(Ids + base + e, e < E, 0)
    scores = tl.load(Values + base + e, e < E, 0)
    tl.store(Scores + ids, scores, e < E)


class RouterRecorder:
    def __init__(self, steps, layers, top_k, device):
        self.shape, self.device = (steps, layers, top_k), device
        self.trace = None

    def target(self, layer, actual):
        if self.trace is None:
            self.trace = torch.full(self.shape, -1, dtype=torch.int32, device=self.device)
            self.step = torch.zeros((), dtype=torch.int32, device=self.device)
            self.enabled = torch.zeros((), dtype=torch.int32, device=self.device)
        steps, layers, top_k = self.trace.shape
        record_router[(1,)](actual, self.trace, self.step, self.enabled, LAYER=layer,
            LAYERS=layers, TOP_K=top_k, STEPS=steps, BLOCK_T=triton.next_power_of_2(top_k))


class ComputeOnlyPredictor(GptOssPredictor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Match live predictor overlap without reserving slots or moving experts.
        self.prediction_stream = torch.cuda.Stream(device=self.weight.device)


class OraclePredictor(GptOssPredictor):
    trace_path = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        record = torch.load(self.trace_path, weights_only=True, map_location='cpu')
        if record['metadata'] != self.metadata:
            raise ValueError('Oracle router trace belongs to a different model')
        self.trace = record['actual_expert_ids'].to(self.weight.device)
        if self.trace.shape[1:] != (self.weight.shape[0], self.actual_k) or (self.trace < 0).any():
            raise ValueError('Oracle trace is incomplete or incompatible')
        self.step = torch.zeros((), device=self.weight.device, dtype=torch.int32)
        self.mismatches = torch.zeros((), device=self.weight.device, dtype=torch.int64)
        self.expected_hash = record.get('output_sha256')
        self.expected_prompt = record.get('prompt')

    def replay(self, layer_id, scores):
        oracle_scores[(1,)](self.trace, self.step, scores, LAYER=layer_id,
            LAYERS=self.trace.shape[1], TOP_K=self.actual_k, E=self.weight.shape[1], STEPS=self.trace.shape[0],
            BLOCK_E=triton.next_power_of_2(self.weight.shape[1]), BLOCK_T=triton.next_power_of_2(self.actual_k))

    def begin(self, layer_id, hidden):
        if self.stager is None or hidden.shape[0] != 1:
            raise ValueError('Oracle replay requires batch-1 GPU staging')
        if layer_id in self.predictions:
            raise ValueError('Duplicate oracle prediction')
        experts = self.weight.shape[1]
        if 1 not in self.buffers:
            self.buffers[1] = (torch.empty(1, experts, device=hidden.device),
                               torch.empty(1, experts, device=hidden.device, dtype=torch.int32))
        scores, predicted = self.buffers[1]
        self.stager.stream.wait_stream(torch.cuda.current_stream(hidden.device))
        with torch.cuda.stream(self.stager.stream):
            self.replay(layer_id, scores)
            rank_and_stage[(1,)](scores, predicted, self.cache.slot_for_id,
                self.stager.stage_map, self.stager.stage_src, self.stager.stage_dst, self.stager.stage_count,
                LAYER=layer_id, E=experts, K=self.stager.candidates or self.actual_k,
                PERSISTENT=self.cache.cache_size, BUDGET=self.stager.budget,
                STAGING=True, BLOCK_E=triton.next_power_of_2(experts))
            self.stager.copy_predictions(layer_id)
        self.predictions[layer_id] = predicted
        return predicted[:, :self.k]

    def target(self, layer_id, actual):
        super().target(layer_id, actual)
        verify_oracle[(1,)](actual, self.trace, self.step, self.mismatches, LAYER=layer_id,
            LAYERS=self.trace.shape[1], TOP_K=self.actual_k, STEPS=self.trace.shape[0],
            BLOCK_T=triton.next_power_of_2(self.actual_k))

    def reset(self):
        super().reset()
        self.step.zero_()
        self.mismatches.zero_()

    def statistics(self):
        result = super().statistics()
        result['mode'] = 'oracle_benchmark_only'
        result['router_mismatches'] = int(self.mismatches.item())
        return result


class ReplayPredictor(OraclePredictor):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        record = torch.load(self.trace_path, weights_only=True, map_location='cpu')
        ids, scores = record['predicted_expert_ids'], record['prediction_scores']
        shape = (*self.trace.shape[:2], self.weight.shape[1])
        if ids.shape != shape or scores.shape != shape:
            raise ValueError('Incomplete prediction replay trace')
        if not torch.equal(ids.sort(-1).values, torch.arange(shape[-1]).expand(shape)) or not torch.isfinite(scores).all():
            raise ValueError('Invalid replay expert IDs or scores')
        self.saved_ids, self.saved_scores = ids.to(self.weight.device), scores.to(self.weight.device)

    def replay(self, layer_id, scores):
        replay_scores[(1,)](self.saved_ids, self.saved_scores, self.step, scores, LAYER=layer_id,
            LAYERS=self.trace.shape[1], E=self.weight.shape[1], STEPS=self.trace.shape[0],
            BLOCK_E=triton.next_power_of_2(self.weight.shape[1]))

    def statistics(self):
        result = super().statistics()
        result['mode'] = 'replay_benchmark_only'
        return result


class RecordingPredictor(GptOssPredictor):
    recorder = None

    def begin(self, layer_id, hidden):
        ids = super().begin(layer_id, hidden)
        r = self.recorder
        if r.trace is None:
            r.target(layer_id, torch.zeros((1,self.actual_k),device=hidden.device,dtype=torch.int32))
        if not hasattr(r, 'predicted_ids'):
            shape = (*r.trace.shape[:2], self.weight.shape[1])
            r.predicted_ids = torch.full(shape,-1,device=hidden.device,dtype=torch.int32)
            r.predicted_scores = torch.empty(shape,device=hidden.device)
        scores, ranked = self.buffers[1]
        record_forecast[(1,)](ranked,scores,r.predicted_ids,r.predicted_scores,r.step,r.enabled,
            LAYER=layer_id,LAYERS=self.weight.shape[0],E=self.weight.shape[1],STEPS=r.trace.shape[0],
            BLOCK_E=triton.next_power_of_2(self.weight.shape[1]))
        return ids
