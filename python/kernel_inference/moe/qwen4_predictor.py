"""Routing prediction from Qwen's pre-attention residual streams."""

import torch

from .gpt_oss_predictor import GptOssPredictor


class Qwen4Predictor(GptOssPredictor):
    capture_location = 'Qwen4ExpDecoderLayer.forward: mlp_hyper_connection.mix before attention'
    rank_with_sort = True
    # The router itself is bf16; halving the score weight bytes leaves recall unchanged on held-out traces.
    weight_dtype = torch.bfloat16

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mix_buffers = {}

    @torch.no_grad()
    def begin_from_residual(self, layer_id, hidden, mixer):
        stream = self.mover.stream if self.mover else self.prediction_stream
        if not hidden.is_cuda or stream is None:
            return self.begin(layer_id, self.forecast_mix(mixer, hidden))
        main = torch.cuda.current_stream(hidden.device)
        # Attention can update the residual while the auxiliary mixer still reads it.
        snapshot = hidden.clone()
        stream.wait_stream(main)
        snapshot.record_stream(stream)
        with torch.cuda.stream(stream):
            return self.begin(layer_id, self.forecast_mix(mixer, snapshot))

    def forecast_mix(self, mixer, hidden):
        down = getattr(getattr(mixer, 'input_mix_weight_down_block_inject', None), 'weight', None)
        if not hidden.is_cuda or down is None or down.dtype != torch.bfloat16:
            return mixer.mix(hidden)[0]
        from kernel_inference.kernel.triton.hc import grouped_gemma_rmsnorm, hc_gate_mix, hc_silu
        from .gpt_oss_predictor_kernels import launch_linear_scores
        # Only a forecast reads this mix, so a GEMV replaces hipBLASLt's skinny GEMM (53 -> 13 us per layer)
        # without touching model numerics; the inject rows are skipped.
        rn = grouped_gemma_rmsnorm(hidden, mixer.hc_norm.weight, mixer.hc_norm.eps, mixer.hc_count)
        key = (hidden.shape[0], mixer.lowrank)
        if key not in self.mix_buffers:
            self.mix_buffers[key] = (torch.zeros(mixer.lowrank, device=hidden.device),
                                     torch.empty(key, device=hidden.device))
        zero, lora = self.mix_buffers[key]
        launch_linear_scores(rn, down[:mixer.lowrank], zero, lora, tiles=(1, 1024, 2))
        gate = mixer.input_mix_weight_up.forward(hc_silu(lora, mixer.hc_count).to(rn.dtype))
        return hc_gate_mix(rn, gate, mixer.hc_count)
