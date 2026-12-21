"""Graph-compatible same-layer GPT-OSS prediction, independent of placement."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

CAPTURE_LOCATION = 'GptOssDecoderLayer.forward: input_layernorm output before self_attn'
log = logging.getLogger(__name__)


class GptOssPredictor:
    """Per-layer linear prediction; placement and authoritative routing stay separate."""

    capture_location = CAPTURE_LOCATION
    rank_with_sort = False
    weight_dtype = torch.float32

    def __init__(self, checkpoint, layers, device, *, model_path, k=12, report=None):
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if state.get('format_version') != 1 or state.get('architecture') != 'warm-router-linear':
            raise ValueError('GPT-OSS predictor requires a warm-router-linear checkpoint')
        config, metadata = state['config'], state['trace_metadata']
        if config.get('correction', False) or config.get('routing_history', False):
            raise ValueError('GPT-OSS same-layer predictor does not support history correction')
        if metadata['capture_location'] != self.capture_location:
            raise ValueError('Predictor must use the matching same-layer pre-attention tap')
        if Path(metadata['model']).resolve() != Path(model_path).resolve():
            raise ValueError('Predictor checkpoint belongs to a different model')
        hidden, experts, count = config['hidden_size'], config['num_experts'], config['num_layers']
        if len(layers) != count or not layers:
            raise ValueError('Predictor layer count disagrees with the model')
        for layer in layers:
            router = layer.mlp.experts
            if (router.hidden_size, router.num_experts, router.top_k) != (hidden, experts, metadata['top_k']):
                raise ValueError('Predictor dimensions disagree with the router')
        if not metadata['top_k'] <= k <= experts:
            raise ValueError('Prediction K must cover actual top-k and fit the expert count')
        weight, bias = state['state_dict']['router_weight'], state['state_dict']['router_bias']
        if weight.shape != (count, experts, hidden) or bias.shape != (count, experts):
            raise ValueError('Invalid predictor parameter shapes')
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError('Nonfinite predictor parameters')
        self.weight = weight.float().to(device)
        if self.weight.is_cuda:
            self.weight = self.weight.to(self.weight_dtype)
        self.bias = bias.float().to(device)
        self.k, self.actual_k = k, metadata['top_k']
        self.ks = sorted({v for v in (self.actual_k, 8, 10, 12, 16, 24, k) if self.actual_k <= v <= experts})
        self.predictions = {}
        self.counts = torch.zeros(count, len(self.ks), 3, device=device, dtype=torch.int64)
        self.active_rows = torch.ones((), device=device, dtype=torch.int64)
        self.report = Path(report) if report else None
        self.metadata = metadata
        self.training = state.get('training', {})
        self.ks_gpu = torch.tensor(self.ks, device=device, dtype=torch.int32)
        self.runtime = torch.zeros(count, 6, device=device, dtype=torch.int64)
        self.buffers = {}
        self.stager = None
        self.admission = None
        self.cache = None
        self.prediction_stream = None
        if self.weight.is_cuda:
            from .gpt_oss_predictor_kernels import rank_and_stage
            if self.rank_with_sort:
                from .predictor_rank import rank_and_stage_sorted as rank_and_stage
            self.rank_kernel = rank_and_stage

    def batch(self, batch):
        # Graph rows beyond batch.size are padding and must never enter metrics.
        self.active_rows.fill_(batch.size)

    @torch.no_grad()
    def begin(self, layer_id, hidden):
        if layer_id in self.predictions:
            raise ValueError("Duplicate prediction before same-layer router target")
        if not hidden.is_cuda:
            scores = torch.nn.functional.linear(hidden.float(), self.weight[layer_id], self.bias[layer_id])
            self.predictions[layer_id] = scores.topk(max(self.ks), dim=-1).indices
            return self.predictions[layer_id][:, :self.k]
        import triton
        from .gpt_oss_predictor_kernels import launch_linear_scores
        rows = hidden.shape[0]
        experts = self.weight.shape[1]
        if self.mover is not None and rows != 1:
            raise ValueError('GPU staging and admission currently support batch size one')
        if rows not in self.buffers:
            self.buffers[rows] = (torch.empty(rows, experts, device=hidden.device),
                                  torch.empty(rows, experts, device=hidden.device, dtype=torch.int32))
        scores, predicted = self.buffers[rows]
        main = torch.cuda.current_stream(hidden.device)
        asynchronous = self.mover.stream if self.mover else self.prediction_stream
        stream = asynchronous if asynchronous is not None else main
        fork = asynchronous is not None and asynchronous != main
        snapshot = hidden.clone() if fork else hidden
        if fork:
            stream.wait_stream(main)
            snapshot.record_stream(stream)
        with torch.cuda.stream(stream):
            launch_linear_scores(snapshot, self.weight[layer_id], self.bias[layer_id], scores)
            stager = self.stager
            self.rank_kernel[(rows,)](scores, predicted,
                self.cache.slot_for_id[layer_id] if stager else self.runtime,
                stager.stage_map if stager else self.runtime,
                stager.stage_src if stager else self.runtime,
                stager.stage_dst if stager else self.runtime,
                stager.stage_count if stager else self.runtime,
                # Pass the layer's slot row directly to reuse ranking code across layers.
                LAYER=0, E=experts, K=(stager.candidates or self.actual_k) if stager else self.k,
                PERSISTENT=self.cache.cache_size if self.cache else 0,
                BUDGET=stager.budget if stager else 0, STAGING=stager is not None,
                BLOCK_E=triton.next_power_of_2(experts))
            if stager:
                stager.copy_predictions(layer_id)
            elif self.admission:
                self.admission.admit(layer_id, predicted)
        self.predictions[layer_id] = predicted
        return predicted[:, :self.k]

    @torch.no_grad()
    def target(self, layer_id, actual_ids):
        predicted = self.predictions.pop(layer_id)
        if actual_ids.shape != (predicted.shape[0], self.actual_k):
            raise ValueError("Prediction/target token rows or router top-k disagree")
        if actual_ids.is_cuda:
            import triton
            from .gpt_oss_predictor_kernels import coverage
            stager = self.mover
            stream = stager.stream if stager else self.prediction_stream
            if stream is not None:
                torch.cuda.current_stream(actual_ids.device).wait_stream(stream)
            coverage[(actual_ids.shape[0],)](predicted, actual_ids, self.counts, self.runtime,
                self.ks_gpu, self.active_rows, self.cache.slot_for_id if self.cache else self.runtime,
                stager.stage_map if stager else self.runtime, stager.stage_count if stager else self.runtime,
                LAYER=layer_id, E=self.weight.shape[1], TOP_K=self.actual_k, N_KS=len(self.ks),
                K=self.k, CACHE=self.cache is not None, STAGING=stager is not None,
                BLOCK_E=triton.next_power_of_2(self.weight.shape[1]),
                BLOCK_T=triton.next_power_of_2(self.actual_k), BLOCK_KS=triton.next_power_of_2(len(self.ks)))
            return
        matches = predicted.unsqueeze(-1).eq(actual_ids.unsqueeze(-2))
        # This tensor stays on-device throughout graph replay and normal decode.
        valid = torch.arange(actual_ids.shape[0], device=actual_ids.device) < self.active_rows
        for index, k in enumerate(self.ks):
            hits = matches[:, :k].any(dim=-2).sum(dim=-1)
            self.counts[layer_id, index, 0].add_(valid.sum())
            self.counts[layer_id, index, 1].add_((hits * valid).sum())
            self.counts[layer_id, index, 2].add_(((hits == self.actual_k) & valid).sum())

    def reset(self):
        self.predictions.clear()
        self.counts.zero_()
        self.runtime.zero_()

    @property
    def mover(self):
        return self.stager or self.admission

    def close(self):
        stream = self.mover.stream if self.mover else self.prediction_stream
        if stream is not None:
            stream.synchronize()
        self.predictions.clear()
        self.write_report()

    def statistics(self):
        counts = self.counts.cpu().tolist()
        def summarize(rows):
            result = {}
            for index, k in enumerate(self.ks):
                samples, hits, full = (sum(row[index][column] for row in rows) for column in range(3))
                result[f'recall@{k}'] = hits / (samples * self.actual_k) if samples else None
                result[f'full_hit@{k}'] = full / samples if samples else None
                result[f'mean_missed@{k}'] = self.actual_k - hits / samples if samples else None
                result[f'precision@{k}'] = hits / (samples * k) if samples else None
            return result
        runtime = self.runtime.sum(dim=0).cpu().tolist()
        actual, persistent, staged, predicted, transfers, consumed = runtime
        expert_bytes = self.mover.expert_bytes if self.mover else 0
        if self.admission:
            # Admitted experts are already resident when the coverage kernel checks the cache.
            persistent -= staged
        metrics = summarize(counts)
        accuracy = metrics[f'recall@{self.actual_k}']
        movement = dict(actual_experts=actual, persistent_gpu_hits=persistent, staged_gpu_hits=staged,
            persistent_gpu_hit_rate=persistent/actual if actual and self.cache else None,
            gpu_coverage_after_staging_wait=(persistent+staged)/actual if actual and self.cache else None,
            staged_experts=transfers, consumed_staged_experts=consumed,
            speculative_bytes=transfers*expert_bytes, consumed_speculative_bytes=consumed*expert_bytes,
            wasted_speculative_bytes=(transfers-consumed)*expert_bytes,
            deadline_qualified_prediction_hit_rate=None)
        mode = 'staging' if self.stager else 'admission' if self.admission else 'shadow'
        return dict(mode=mode, runtime=movement, prediction_horizon='same_layer', prediction_k=self.k,
                    architecture='warm-router-linear', parameters=self.weight.numel()+self.bias.numel(),
                    parameter_bytes=self.weight.nbytes+self.bias.nbytes,
                    capture_location=self.capture_location, training=self.training,
                    aggregate_accuracy=dict(
                        predicted_experts=self.actual_k,
                        correct_expert_selections=sum(layer[0][1] for layer in counts),
                        actual_expert_selections=sum(layer[0][0] for layer in counts) * self.actual_k,
                        accuracy=accuracy,
                        accuracy_pct=100 * accuracy if accuracy is not None else None,
                        scope='all measured decode tokens and layers; selected routed experts'),
                    samples=sum(layer[0][0] for layer in counts), metrics=metrics,
                    per_layer={str(i): summarize([layer]) for i, layer in enumerate(counts)})

    def write_report(self):
        if self.report is None:
            return
        try:
            self.report.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.report.with_suffix(self.report.suffix + '.tmp')
            temporary.write_text(json.dumps(self.statistics(), indent=2))
            temporary.replace(self.report)
        except Exception:
            log.exception('Could not write GPT-OSS prediction report')
