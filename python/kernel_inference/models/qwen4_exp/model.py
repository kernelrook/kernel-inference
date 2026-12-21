"""Qwen3.8-Flash-Next decoder stack (text-only).

The residual state is ``R [T, hc_count*hidden]`` end to end: the embedding is repeated over the
``hc_count`` streams, every layer mixes them down to one ``[T, hidden]`` block input and injects
its output back, and the top-level mixer collapses them once before ``lm_head``. There is no
input/post layernorm and no final ``model.norm`` -- the hyper-connection norms are the only ones.

Layer contract (frozen): ``forward(R [T, hc*hidden], batch) -> R' [T, hc*hidden]`` with an
immediate combine::

    R  = R + ple(R, batch)                 # zero-based layer 1 only
    x, s = attn_hc.mix(R); y = (GDN | QSA)(x); R = attn_hc.combine(R, y, s)
    x, s = mlp_hc.mix(R);  y = MoE(x);        R = mlp_hc.combine(R, y, s)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List

import torch
from kernel_inference.core import get_global_ctx
from kernel_inference.layers import BaseOP, OPList, ParallelLMHead, VocabParallelEmbedding
from kernel_inference.models.blocks import BaseLLMModel
from kernel_inference.utils import nvtx_annotate

from .attention import Qwen4ExpAttention
from .config import PLE_NGRAM_STATE
from .hc import GatedResidual
from .moe import Qwen4ExpMoE
from .ple import PLELayer
from kernel_inference.models.blocks import embed_input_ids
from kernel_inference.models.qwen3_vl.vision import Qwen3VLVisionModel, QwenVLVisionMixin

if TYPE_CHECKING:
    from kernel_inference.core import Batch
    from kernel_inference.models.config import ModelConfig


def build_linear_mixer(config: ModelConfig, layer_id: int, prefix: str) -> BaseOP:
    """GDN mixer of a linear_attention layer (Qwen3.5's GDN with a configurable output gate)."""
    from kernel_inference.layers.linear_attn import GatedDeltaNet

    g = config.linear_attention_group()
    return GatedDeltaNet(
        hidden_size=config.hidden_size,
        num_k_heads=g.num_key_heads,
        num_v_heads=g.num_value_heads,
        head_k_dim=g.key_head_dim,
        head_v_dim=g.value_head_dim,
        conv_kernel_size=g.conv_kernel_dim,
        rms_norm_eps=config.rms_norm_eps,
        layer_id=layer_id,
        output_gate=g.output_gate,
        quant_config=config.quant,
        prefix=prefix,
        out_heads_tiled=config.qwen4_args.gdn_out_heads_tiled,
    )


class Qwen4ExpDecoderLayer(BaseOP):
    """One decoder layer over the hyper-connection streams (see the module docstring for the flow)."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = "") -> None:
        self._layer_id = layer_id
        self.expert_predictor = None
        self._is_linear = config.is_linear_layer(layer_id)
        if self._is_linear:
            self.linear_attn = build_linear_mixer(config, layer_id, f"{prefix}.linear_attn")
        else:
            self.self_attn = Qwen4ExpAttention(config, layer_id, prefix=f"{prefix}.self_attn")
        self.mlp = Qwen4ExpMoE(config, layer_id, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = GatedResidual(config, prefix=f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection = GatedResidual(config, prefix=f"{prefix}.mlp_hyper_connection")
        self.ple = (
            PLELayer(config, layer_id, prefix=f"{prefix}.ple") if layer_id in config.qwen4_args.ple_layer_ids else None
        )
        # hipBLASLt reads these small decode GEMMs at 140-410 GB/s; a GEMV reaches 360-490 GB/s on the R9700.
        skinny = [self.mlp.gate, self.mlp.shared_expert.gate_up_proj, self.mlp.shared_expert.down_proj,
                  self.attn_hyper_connection.input_mix_weight_up, self.mlp_hyper_connection.input_mix_weight_up]
        if not self._is_linear:
            skinny.append(self.self_attn.indexer.index_qk_proj)
        # The large projections already run near HBM bandwidth; the GEMV still saves 2-8 us per call.
        if self._is_linear:
            names = ("in_proj", "in_proj_qkvz", "in_proj_ba", "out_proj")
            skinny += [getattr(self.linear_attn, name) for name in names if hasattr(self.linear_attn, name)]
        else:
            skinny += [self.self_attn.qkv_proj, self.self_attn.o_proj]
        for linear in skinny:
            linear.decode_gemv = True

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, hidden: torch.Tensor, batch: Batch) -> torch.Tensor:
        if self.ple is not None:
            hidden = hidden + self.ple.forward(hidden, batch)
        if self.expert_predictor is not None and not batch.is_prefill:
            self.expert_predictor.begin_from_residual(self._layer_id, hidden, self.mlp_hyper_connection)
        block_input, inject = self.attn_hyper_connection.mix(hidden)
        if self._is_linear:
            block_output = self.linear_attn.forward(block_input)
        else:
            block_output = self.self_attn.forward(block_input, batch)
        hidden = self.attn_hyper_connection.combine(hidden, block_output, inject)
        block_input, inject = self.mlp_hyper_connection.mix(hidden)
        return self.mlp_hyper_connection.combine(hidden, self.mlp.forward(block_input), inject)

    def forward_deferred(self, hidden: torch.Tensor | None, pending: tuple | None, batch: Batch) -> tuple:
        """Decode ``forward`` that applies the previous layer's MLP combine (``pending``) inside this layer's
        first mixer and hands its own MLP combine back as ``(hc, R, y, inject)``; the math is unchanged."""
        if pending is not None and self.ple is None:
            hidden, (block_input, inject) = self.attn_hyper_connection.combine_then_mix(*pending)
        else:
            if pending is not None:
                prev, R, y, s = pending
                hidden = prev.combine(R, y, s)
            if self.ple is not None:
                hidden = hidden + self.ple.forward(hidden, batch)
            block_input, inject = self.attn_hyper_connection.mix(hidden)
        if self._is_linear:
            block_output = self.linear_attn.forward(block_input)
        else:
            block_output = self.self_attn.forward(block_input, batch)
        hidden, (block_input, mlp_inject) = self.mlp_hyper_connection.combine_then_mix(
            self.attn_hyper_connection, hidden, block_output, inject)
        defer = getattr(self.mlp, "supports_deferred_epilogue", False)
        y = self.mlp.forward(block_input, defer_epilogue=True) if defer else self.mlp.forward(block_input)
        return self.mlp_hyper_connection, hidden, y, mlp_inject


class Qwen4ExpModel(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model") -> None:
        self.hc_count = config.qwen4_args.hc_count
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            quant_config=config.quant,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = OPList(
            [
                Qwen4ExpDecoderLayer(config, layer_id, prefix=f"{prefix}.layers.{layer_id}")
                for layer_id in range(config.num_layers)
            ]
        )
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False, prefix=f"{prefix}.hyper_connection_mixer")
        self.hyper_connection_mixer.input_mix_weight_up.decode_gemv = True
        # plain tuple (not an OP child), so it never shows up in the state dict
        self._ple = tuple(layer.ple for layer in self.layers.op_list if layer.ple is not None)
        # the MTP head reads the final streams R (before the top-level mixer) after sampling
        self._keep_streams = config.qwen4_args.mtp_layer_id is not None
        self._prefill_streams: torch.Tensor | None = None
        self._decode_streams: torch.Tensor | None = None
        self._verify_streams: torch.Tensor | None = None

    def _stash_streams(self, R: torch.Tensor, batch: Batch) -> None:
        if batch.is_prefill:
            self._prefill_streams = R
            return
        # decode copies into one static buffer, so a replayed graph refreshes it in place
        buf = self._decode_streams
        if buf is None or buf.shape[0] < R.shape[0]:
            assert not torch.cuda.is_current_stream_capturing(), "decode stream buffer must exist before capture"
            buf = self._decode_streams = torch.empty_like(R)
        buf[: R.shape[0]].copy_(R)

    def mtp_streams(self, batch: Batch) -> torch.Tensor | None:
        """The final streams of the forward ``batch`` just ran (prefill rows, verify rows or the padded decode rows)."""
        if getattr(batch, "spec_verify", None) is not None:
            return self._verify_streams
        return self._prefill_streams if batch.is_prefill else self._decode_streams

    def forward_verify(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        """MTP verify: ``input_ids`` are consecutive tokens of one request at ``batch.positions``. Every row computes
        what a decode step at its position computes, bit for bit: multi-row GEMVs read each weight once, attention,
        PLE and the GDN recurrence step through the rows in order (``batch.spec_verify`` carries their metadata)."""
        spec = batch.spec_verify
        hidden = embed_input_ids(self.embed_tokens, input_ids, batch).repeat(1, self.hc_count)
        for ple in self._ple:
            ple.start_prefetch(batch, spec.ple_meta)
        # the decode loop itself (folded combines), so each row takes decode's fused kernels with a row axis
        pending = None
        for layer in self.layers.op_list:
            pending = layer.forward_deferred(hidden, pending, batch)
        hidden, (final, _) = self.hyper_connection_mixer.combine_then_mix(*pending)
        if self._ple:
            from .ple import commit_ngram_context

            commit_ngram_context(spec.ple_meta, None)
        self._verify_streams = hidden
        return final

    @property
    def ple_layers(self) -> List[PLELayer]:
        """The PLE layers in decoder order -- the seam the loader attaches table backends to."""
        return list(self._ple)

    def forward(self, input_ids: torch.Tensor, batch: Batch) -> torch.Tensor:
        hidden = embed_input_ids(self.embed_tokens, input_ids, batch)
        hidden = hidden.repeat(1, self.hc_count)
        meta = None
        if self._ple:
            from .ple import build_ple_metadata, commit_ngram_context

            meta = build_ple_metadata(batch, self._ple[0].args, input_ids.device)
            for ple in self._ple:  # gather the pinned-host PLE rows while the early layers run
                ple.start_prefetch(batch, meta)
        layers = self.layers.op_list
        if not batch.is_prefill and hidden.is_cuda and all(layer.expert_predictor is None for layer in layers):
            # Each combine is folded into the next mixer's rmsnorm, saving one launch per combine.
            pending = None
            for layer in layers:
                pending = layer.forward_deferred(hidden, pending, batch)
            hidden, (final, _) = self.hyper_connection_mixer.combine_then_mix(*pending)
        else:
            for layer in layers:
                hidden = layer.forward(hidden, batch)
            final = None
        if self._keep_streams:
            self._stash_streams(hidden, batch)
        if meta is not None and meta.is_verify:
            # the commit rolls the context by the accepted rows only
            get_global_ctx().linear_state_pool.verify_handler(PLE_NGRAM_STATE).stash(meta)
        elif meta is not None:
            # single writer: the layers only read the context, so a second PLE layer's
            # prefetch sees the un-rolled window
            commit_ngram_context(meta, getattr(batch, "fla_metadata", None))
        if (features := getattr(batch, "features", None)) is not None:
            # a draft reads the residual streams before the final mix
            features.final_hidden(hidden)
        return final if final is not None else self.hyper_connection_mixer.mix(hidden)[0]


class Qwen4ExpForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig) -> None:
        self._config = config
        self.model = Qwen4ExpModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=self.model.embed_tokens if config.tie_word_embeddings else None,
            quant_config=config.quant,
            prefix="lm_head",
        )
        if config.qwen4_args.mtp_layer_id is not None:
            from .mtp import Qwen4ExpMTP

            self.mtp = Qwen4ExpMTP(config)
        super().__init__()

    def load_extra_device_weights(self, engine_config) -> None:
        """The MTP head's resident fp8 expert banks (no-op without --spec-type mtp); counted as weights, so the
        offload cache sizes itself from what is left."""
        if getattr(self, "mtp", None) is not None:
            self.mtp.load_experts(engine_config.model_path, self.lm_head.weight.device,
                                  dummy=getattr(engine_config, "use_dummy_weight", False))
            self.mtp.build_draft_head(self.lm_head.weight, engine_config.draft_vocab, engine_config.draft_vocab_size)

    def load_host_tables(self, engine_config) -> int:
        """Attach the PLE n-gram table (pinned checkpoint bank, or zeros for dummy weights); returns the pinned host bytes the engine reserves from its pin budget."""
        ple_layers = self.model.ple_layers
        if not ple_layers:
            return 0
        from .ple import PinnedUVATable, ZeroTable, derive_ngram_hash_constants

        if getattr(engine_config, "use_dummy_weight", False):
            # Dummy fill leaves the int64 hash buffers garbage (a zero vocab size divides by
            # zero in the hash), so re-derive the real constants and read a zero table.
            for ple in ple_layers:
                args = ple.args
                mult, sizes, offsets = derive_ngram_hash_constants(
                    vocab_size=self._config.vocab_size,
                    ngram_size=args.ngram_size,
                    num_ngram_heads=args.num_ngram_heads,
                    ngram_vocab_size_base=args.ngram_vocab_size_base,
                    ple_layer_index=ple.ple_index,
                )
                emb = ple.ple_embedding
                emb.layer_multipliers.copy_(torch.tensor(mult, dtype=torch.int64))
                emb.ngram_heads_vocab_sizes.copy_(torch.tensor(sizes, dtype=torch.int64))
                emb.ngram_heads_offsets.copy_(torch.tensor(offsets, dtype=torch.int64))
                emb.attach_table(ZeroTable(offsets[-1] + sizes[-1], args.ngram_head_dim))
            return 0

        if engine_config.ple_backend == "disk":
            from .ple_disk import DiskRowTable, resolve_row_source

            # one WAIT node per captured graph: the flag protocol supports a single consume
            assert len(ple_layers) == 1, "disk PLE backend expects exactly one PLE layer"
            emb, args = ple_layers[0].ple_embedding, ple_layers[0].args
            # hash with the state-dict-loaded constants, the same source the pinned path reads
            constants = {
                "num_ngram_heads": args.num_ngram_heads,
                "layer_multipliers": emb.layer_multipliers.tolist(),
                "per_head_vocab_sizes": emb.ngram_heads_vocab_sizes.tolist(),
                "per_head_offsets": emb.ngram_heads_offsets.tolist(),
                "eos_token_id": args.ngram_boundary_token_id,
                "image_token_id": args.image_token_id,
            }
            rows = engine_config.decode_rows_per_req
            disk_table = DiskRowTable(
                resolve_row_source(engine_config.model_path),
                constants,
                # verify graphs stop at max_running_req requests, decode graphs at cuda_graph_max_bs
                max_graph_rows=engine_config.max_running_req * rows if rows > 1 else max(256, engine_config.cuda_graph_max_bs or 0),
                # an eager decode or verify step stages max_running_req * rows tokens, which can exceed a prefill chunk
                max_eager_tokens=max(engine_config.max_extend_tokens, engine_config.max_running_req * rows),
            )
            self._ple_table = disk_table
            for ple in ple_layers:
                ple.ple_embedding.attach_table(disk_table)
            # engine enters this around every dispatch; the graph itself never waits on the disk
            self.forward_host_ctx = disk_table.forward_host_ctx
            return 0

        from .weight import load_ple_table

        table = load_ple_table(engine_config.model_path, self._config.qwen4_args)
        self._ple_table = table  # owns the pinned HostBank; keep it alive
        for ple in ple_layers:
            ple.ple_embedding.attach_table(
                PinnedUVATable(table.bank.tensor, float(table.weight_scale))
            )
        return table.bank.nbytes

    def forward(self) -> torch.Tensor:
        batch = get_global_ctx().batch
        if getattr(batch, "spec_verify", None) is not None:
            from kernel_inference.kernel.triton.decode_gemv import gemv_rows_mode

            with gemv_rows_mode():
                return self.logits_rows(self.model.forward_verify(batch.input_ids, batch))
        # the model hands its pre-mix streams to batch.features itself
        return self.lm_head.forward(self.model.forward(batch.input_ids, batch), export_hidden=False)

    def logits_rows(self, hidden: torch.Tensor) -> torch.Tensor:
        """LM head over every row of ``hidden`` (``lm_head.forward`` keeps only the last row of a prefill)."""
        return self.lm_head.quant_method.apply(self.lm_head, hidden)


class Qwen4ExpForConditionalGeneration(QwenVLVisionMixin, Qwen4ExpForCausalLM):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__(config)
        if config.is_multimodal:
            assert not config.vision_config.deepstack_visual_indexes, "Qwen3.8 consumes no DeepStack features"
            self.visual = Qwen3VLVisionModel(config.vision_config, quant_config=config.quant, prefix="visual")


__all__ = [
    "Qwen4ExpDecoderLayer",
    "Qwen4ExpForCausalLM",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4ExpModel",
    "build_linear_mixer",
]
