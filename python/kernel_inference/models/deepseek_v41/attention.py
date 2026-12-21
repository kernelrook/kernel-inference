"""DSV41 attention layer (reference ``Attention``): latent MLA over a sliding window plus, on
compressing layers, ``index_topk`` compressed positions -- one paged sparse-attention call.

Per layer mode (``LayerRole``):

* Full     -- ``publish_*`` compresses its input into the kv source's main KV (fp4) and index keys
              (fp4), then its indexer selects fresh Top-K rows and publishes them on the forward's
              ``SharedSelection``; the decoder's first Full layer also builds the candidate pool.
* Reindex  -- selects fresh Top-K rows with its own indexer over the shared keys (inside the
              candidate pool in the decoder) and publishes them.
* Reuse    -- attends over the latest published Top-K rows.
* Window   -- the sliding window only.

All modes compute their own query and sliding-window KV (fp8 into the layer's window ring). The
attention output is rotated back (K == V share one rotated latent) and projected through the
grouped low-rank ``wo_a`` (block-diagonal over ``o_groups``; fp8 payload kept, W8A16 at decode) and ``wo_b``.

Prefill runs ragged over a flat token stream tiled by ``PrefillSegment``s; the compressor / indexer
state is per request, so those run per segment. Decode is batched (one token per row) and
CUDA-graph safe: every gather reads the backend's snapshot, never the live page table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from kernel_inference.attention.dsv41_sparse import PrefillSegment
from kernel_inference.core import get_global_ctx
from kernel_inference.kernel.triton.dsv4.fp8_linear import GEMV_MAX_M, ROWS_GEMV_M, dequant_block_fp8, grouped_w8a16_gemv
from kernel_inference.kernel.triton.dsv4.rows import in_row_pieces, rows_invariant_active
from kernel_inference.layers import BaseOP, LinearReplicated, RMSNorm
from kernel_inference.layers.quantization import QuantKind
from kernel_inference.layers.quantization.ggml_types import pad_rows, row_bytes
from kernel_inference.layers.quantization.scheme import fp8_block_size, gguf_types

from .args import DeepseekV41Args, LayerRole, Mode
from .compressor import Compressor
from .indexer import Indexer
from .rope import apply_rotary_emb, apply_rotary_emb_decode, get_freqs_cis

WO_A_GGML_MAX_TOKENS = 192
from kernel_inference.kernel.triton.gpu_stamps import stamp as _stamp


class DSV41Attention(BaseOP):
    def __init__(self, args: DeepseekV41Args, role: LayerRole, *, quant_config=None, prefix: str = ""):
        self.args = args
        self.role = role
        self.layer_id = role.layer_id
        self.n_heads = args.n_heads
        self.head_dim = args.head_dim
        self.rope_dim = args.rope_head_dim
        self.n_groups = args.o_groups
        self.o_lora_rank = args.o_lora_rank
        self.window = args.window_size
        self.softmax_scale = args.head_dim**-0.5

        self.wq_a = LinearReplicated(args.dim, args.q_lora_rank, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.wq_a")
        self.q_norm = RMSNorm(args.q_lora_rank, args.norm_eps)
        self.wq_b = LinearReplicated(args.q_lora_rank, args.n_heads * args.head_dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.wq_b")
        self.wkv = LinearReplicated(args.dim, args.head_dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.wkv")
        self.kv_norm = RMSNorm(args.head_dim, args.norm_eps)
        # Block-diagonal over groups. The reference dequantizes it to bf16 and runs a grouped einsum
        # (the activation stays bf16); a quantized checkpoint keeps the e4m3 payload + e8m0 scale
        # here and dequantizes in-kernel -- the same math, half the bytes per decode step, and no
        # bf16 copy in VRAM. An unquantized checkpoint ships it bf16.
        wo_a_scheme = quant_config.scheme_for(f"{prefix}.wo_a") if quant_config is not None else None
        self._wo_a_block = fp8_block_size(wo_a_scheme) if wo_a_scheme is not None and wo_a_scheme.kind is QuantKind.FP8_BLOCK else None
        self._wo_a_ggml = gguf_types(wo_a_scheme)[0] if wo_a_scheme is not None and wo_a_scheme.kind is QuantKind.GGUF else None
        rows, cols = args.o_groups * args.o_lora_rank, args.n_heads * args.head_dim // args.o_groups
        if self._wo_a_block is not None:
            self.wo_a = torch.empty(rows, cols, dtype=torch.float8_e4m3fn)
            self.wo_a_scale = torch.empty(rows // self._wo_a_block, cols // self._wo_a_block, dtype=torch.float8_e8m0fnu)
        elif self._wo_a_ggml is not None:
            self.wo_a = torch.empty(rows, row_bytes(self._wo_a_ggml, cols), dtype=torch.uint8)
        else:
            self.wo_a = torch.empty(rows, cols, dtype=torch.bfloat16)
        self.wo_b = LinearReplicated(args.o_groups * args.o_lora_rank, args.dim, has_bias=False, quant_config=quant_config, prefix=f"{prefix}.wo_b")
        self.attn_sink = torch.empty(args.n_heads, dtype=torch.float32)

        self.compressor = Compressor(args, self.layer_id, role.ratio, quant_config=quant_config, prefix=f"{prefix}.compressor") if role.mode is Mode.FULL else None
        self.indexer = Indexer(args, role, quant_config=quant_config, prefix=f"{prefix}.indexer") if role.has_indexer else None
        self._freqs_params = args.freqs_params(self.layer_id)
        self._freqs: torch.Tensor | None = None

    # addressing lives on the live backend, pool buffers on the live pool (both read per access)
    @property
    def attn(self):
        return get_global_ctx().attn_backend

    @property
    def freqs_key(self) -> tuple:
        """The RoPE table this layer rotates with (window layers: base theta; compressing layers: the
        compressed theta under YaRN). Layers with the same key share one table."""
        return self._freqs_params

    def bind(self, device: torch.device, tables: dict | None = None) -> None:
        """Attach the RoPE table; ``tables`` (key -> table) lets the model share one table per key
        instead of every layer holding its own ``[max_seq_len, rd // 2]`` copy."""
        if tables is not None and self.freqs_key in tables:
            self._freqs = tables[self.freqs_key]
            return
        rd, original_seq_len, theta, factor, beta_fast, beta_slow = self._freqs_params
        self._freqs = get_freqs_cis(rd, self.args.max_seq_len, original_seq_len, theta, factor, beta_fast, beta_slow, device)
        if tables is not None:
            tables[self.freqs_key] = self._freqs

    @property
    def freqs(self) -> torch.Tensor:
        assert self._freqs is not None, "attention layer is not bound (call bind first)"
        return self._freqs

    # ----- shared pieces -------------------------------------------------------------------
    def _q(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        qr = self.q_norm.forward(self.wq_a.forward(x))
        q = self.wq_b.forward(qr).unflatten(-1, (self.n_heads, self.head_dim))
        return qr, q

    def _kv(self, x: torch.Tensor) -> torch.Tensor:
        return self.kv_norm.forward(self.wkv.forward(x))

    def _wo(self, o: torch.Tensor, *, decode: bool = False) -> torch.Tensor:
        """Use the packed projection on decode when a matching FP8 or GGUF kernel is available."""
        t = o.shape[0]
        o = o.reshape(t, self.n_groups, -1)
        if self._wo_a_block is not None and (t <= GEMV_MAX_M or rows_invariant_active()):
            # the GEMV's per-row bits do not depend on the rows sharing a launch
            m = ROWS_GEMV_M if rows_invariant_active() else GEMV_MAX_M
            o = torch.cat([grouped_w8a16_gemv(o[i : i + m], self.wo_a, self.wo_a_scale, block=self._wo_a_block)
                           for i in range(0, t, m)])
            return self.wo_b.forward(o)
        wo_a = self.wo_a
        if self._wo_a_ggml is not None:
            from kernel_inference.kernel import ggml

            qtype = self._wo_a_ggml
            if decode and t <= WO_A_GGML_MAX_TOKENS and (ggml.uses_mmvq(qtype, t) or ggml.uses_mmq(qtype, t)):
                out = o.new_empty((t, self.n_groups, self.o_lora_rank))
                w = wo_a.view(self.n_groups, self.o_lora_rank, -1)
                ggml.mul_mat(w, qtype, o.transpose(0, 1), out=out.transpose(0, 1))
                return self.wo_b.forward(out.flatten(1))
            wo_a = ggml.dequantize(wo_a, qtype, o.shape[-1])
        elif self._wo_a_block is not None:
            wo_a = dequant_block_fp8(wo_a, self.wo_a_scale, block=self._wo_a_block)
        wo_a = wo_a.view(self.n_groups, self.o_lora_rank, -1)
        return self.wo_b.forward(in_row_pieces(lambda p: torch.einsum("tgd,grd->tgr", p, wo_a), o).flatten(1))

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False) -> None:
        key = f"{prefix}.wo_a" if prefix else "wo_a"
        scale_key = f"{key}_scale"
        if self._wo_a_block is None and scale_key in state_dict:
            # a bf16 layer (no fp8 scheme) fed a quantized checkpoint dequantizes wo_a on the way in
            from .weight import dequant_fp8_block

            state_dict[key] = dequant_fp8_block(state_dict[key], state_dict.pop(scale_key))
        elif self._wo_a_block is not None and scale_key not in state_dict:
            # an FTW conversion made before wo_a kept its fp8 payload carries a dequantized bf16
            # tensor and no scale: say so instead of failing on the missing key
            raise RuntimeError(
                f"{key}: the checkpoint has no {scale_key} for the fp8 wo_a layout; an FTW checkpoint "
                "converted by an earlier build stores wo_a dequantized -- reconvert it with `ki checkpoint`"
            )
        super().load_state_dict(state_dict, prefix=prefix, _internal=_internal)
        if self._wo_a_ggml is not None:
            pad = pad_rows(self._wo_a_ggml, self.n_heads * self.head_dim // self.n_groups)
            if pad:
                # MMQ can load beyond the last packed row into its padded K tile.
                rows, cols = self.wo_a.shape
                storage = self.wo_a.new_zeros(rows + pad, cols)
                storage[:rows].copy_(self.wo_a)
                self.wo_a = storage[:rows]

    # ----- prefill -----------------------------------------------------------------------------
    def publish_prefill(self, x: torch.Tensor, segments: List[PrefillSegment]) -> None:
        """Full mode: compress this layer's input for every segment into the source's main KV and
        index keys. Runs on EVERY new token (under bounded replay the decoder source publishes for
        the whole prompt even though its attention runs on the prompt's last window only)."""
        assert self.compressor is not None and self.indexer is not None
        attn, ratio, src = self.attn, self.role.ratio, self.layer_id
        for seg in segments:
            slots = attn.window_slots_of(seg.table_idx, seg.start_pos, seg.end)
            tail = None
            if self.compressor.needs_tail_carry(seg.start_pos):
                tail = int(attn.window_slots_of(seg.table_idx, seg.start_pos - 1, seg.start_pos).item())
            latent, starts = self.compressor.forward_prefill(x[seg.offset : seg.offset + seg.n], seg.start_pos, slots, tail)
            if not latent.shape[0]:
                continue
            rows = attn.compressed_rows_of(seg.table_idx, starts, ratio)
            freqs = self.freqs.index_select(0, starts)
            attn.store_index(self.indexer.index_keys(latent, freqs), src, rows)
            apply_rotary_emb(latent[..., -self.rope_dim :], freqs)
            attn.store_main(latent, src, rows)

    def forward_prefill(self, x: torch.Tensor, segments: List[PrefillSegment], positions: torch.Tensor) -> torch.Tensor:
        """Ragged prefill over ``x [T, dim]`` tiled by ``segments`` (``positions [T]`` absolute)."""
        from .model import _prof_mark

        attn, role = self.attn, self.role
        freqs = self.freqs.index_select(0, positions)
        qr, q = self._q(x)
        apply_rotary_emb(q[..., -self.rope_dim :], freqs)
        kv = self._kv(x)
        apply_rotary_emb(kv[..., -self.rope_dim :], freqs)
        _prof_mark("qkv")

        sel = attn.selection
        win_parts, cmp_parts, pools = [], [], []
        for seg in segments:
            lo, hi = seg.offset, seg.offset + seg.n
            attn.store_window(kv[lo:hi], self.layer_id, attn.layer_window_slots_of(self.layer_id, seg.table_idx, seg.start_pos, seg.end))
            win_parts.append(attn.window_topk_prefill(seg, self.layer_id))
            if not role.compresses:
                continue
            if role.has_indexer:
                locs = attn.locs_prefill(seg.table_idx, seg.end // role.ratio * role.ratio)
                cand = sel.candidates[:, lo:hi] if role.uses_candidates else None
                rows, pool = self.indexer.select_prefill(
                    x[lo:hi], qr[lo:hi], freqs[lo:hi], start_pos=seg.start_pos, ratio=role.ratio, locs=locs, candidates=cand,
                )
                cmp_parts.append(rows)
                if pool is not None:
                    pools.append(pool)
            else:
                assert sel.source == role.kv_source, "Reuse layer without a published selection for its source"
                cmp_parts.append(sel.topk_rows[:, lo:hi])
        if role.has_indexer:
            sel.source, sel.topk_rows = role.kv_source, torch.cat(cmp_parts, dim=1)
            if pools:
                sel.candidates = torch.cat(pools, dim=1)
        win = torch.cat(win_parts, dim=1)
        topk = torch.cat([win, torch.cat(cmp_parts, dim=1)], dim=-1) if role.compresses else win
        _prof_mark("index")

        o = attn.attend(q.unsqueeze(0), self.layer_id, topk.to(torch.int32), self.window, self.attn_sink, self.softmax_scale)[0]
        apply_rotary_emb(o[..., -self.rope_dim :], freqs, inverse=True)
        _prof_mark("attend")
        out = self._wo(o)
        _prof_mark("wo")
        return out

    # ----- decode ------------------------------------------------------------------------------
    def forward_decode(self, x: torch.Tensor, pos: torch.Tensor, rows: torch.Tensor, dctx: "DecodeStepContext", cmp_stage_cap: int) -> torch.Tensor:
        """Batched single-token attention. ``pos [B]`` device positions, ``rows [B]`` local rows into
        the decode snapshot, ``dctx`` the step's layer-invariant context (ring slots, window
        candidates, RoPE rows), ``cmp_stage_cap`` the static compressed staging bound (max position
        any row reaches; the capture width under a graph)."""
        attn, role = self.attn, self.role
        B = x.shape[0]
        freqs_t = dctx.freqs[self.freqs_key]
        qr, q = self._q(x)
        apply_rotary_emb_decode(q[..., -self.rope_dim :].unsqueeze(1), freqs_t)
        kv = self._kv(x)
        apply_rotary_emb_decode(kv[..., -self.rope_dim :].unsqueeze(1), freqs_t)
        _stamp(self.layer_id, 8)
        # the shared ring context feeds the compressor's carry ring on every layer; a request-private
        # window layer stores and reads its own KV through its ring context instead
        window_slots, prev_window_slots = dctx.window_slots, dctx.prev_window_slots
        private = dctx.private is not None and attn.pool.is_private_window(self.layer_id)
        tier = dctx.private if private else dctx.shared
        attn.store_window(kv, self.layer_id, tier.slots if private else window_slots)

        cmp_counts = None
        if role.compresses:
            ratio, src = role.ratio, role.kv_source
            n_stage = (cmp_stage_cap + 1) // ratio
            sel = attn.selection
            if role.mode is Mode.FULL:
                latent, completed = self.compressor.forward_decode(x, pos, prev_window_slots, window_slots, dctx.verify)
                dst = attn.decode_store_rows(rows, pos, ratio, src, completed)
                freqs_g = self.freqs.index_select(0, (pos + 1 - ratio).clamp_min(0))
                k = self.indexer.k_norm.forward(self.indexer.wk.forward(latent))
                apply_rotary_emb_decode(k[..., -self.rope_dim :].unsqueeze(1), freqs_g)
                attn.store_index(k, src, dst)
                apply_rotary_emb_decode(latent[..., -self.rope_dim :].unsqueeze(1), freqs_g)
                attn.store_main(latent, src, dst)
            _stamp(self.layer_id, 12)
            if role.has_indexer:
                cand = sel.candidates if role.uses_candidates else None
                cmp_rows, counts, pool = self.indexer.select_decode(x, qr, freqs_t, pos=pos, ratio=ratio, locs=attn.snapshot(), T=n_stage, candidates=cand)
                sel.source, sel.topk_rows, sel.cmp_counts = src, cmp_rows, counts
                _stamp(self.layer_id, 13)
                if pool is not None:
                    sel.candidates = pool
                # the step's [window | compressed] candidate buffer of this tier takes the new rows once;
                # the Reuse layers that follow read them in place (no per-layer cat / cast)
                tier.topk[..., self.window :].copy_(cmp_rows)
            else:
                assert sel.source == src, "Reuse layer without a published selection for its source"
                counts = sel.cmp_counts
            topk = tier.topk
            cmp_counts = counts
        else:
            topk = tier.window_topk

        _stamp(self.layer_id, 9)
        o = attn.attend(q.view(B, 1, self.n_heads, self.head_dim), self.layer_id, topk, self.window, self.attn_sink, self.softmax_scale, cmp_counts=cmp_counts)
        apply_rotary_emb_decode(o[..., -self.rope_dim :], freqs_t, inverse=True)
        _stamp(self.layer_id, 10)
        return self._wo(o.view(B, self.n_heads, self.head_dim), decode=True)


@dataclass
class TierCandidates:
    """One window tier's per-step decode candidates: the request's store slot and the int32
    ``[B, 1, win]`` window candidates, plus the ``[B, 1, win + topk]`` ``[window | compressed]``
    buffer whose compressed half the index layers of that tier fill as they publish."""

    slots: torch.Tensor
    window_topk: torch.Tensor
    topk: torch.Tensor


@dataclass
class VerifyRows:
    """A speculative verify: rows ``0 .. R-1`` of one request at positions ``p .. p + R - 1``, run as one decode step
    (each row must match the plain decode step at its position bit for bit, see ``rows_invariant``).

    Rows of one request see each other's KV the way consecutive decode steps would, except where a row's write would
    land on state an earlier row still reads or a rejected row could leave behind: a request-private window ring wraps
    every ``window`` positions, so the rows keep their KV in the scratch ring of page-table row ``scratch_row`` and
    read positions ``>= p`` from there; the compressor chains its carry block from row to row and keeps the blocks
    here. :meth:`commit` writes the accepted rows' share of both once the accepted count is known."""

    p: torch.Tensor  # 0-d int64
    table_row: torch.Tensor  # 0-d int64, the request's page-table row
    scratch_row: int
    rows: int
    blocks: dict = None  # compressor layer -> (carry block after each row [R, ratio, 2d], each row's window slot [R])

    def __post_init__(self) -> None:
        self.blocks = {}

    @property
    def positions(self) -> torch.Tensor:
        return self.p + torch.arange(self.rows, device=self.p.device)

    def private_ctx(self, pool, window_ar: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(store slots [R], window candidates [R, 1, win])`` for the private rings: the plain decode's candidate
        order (ring index ``j`` holds the latest position congruent to ``j``), positions ``>= p`` from scratch."""
        pos, win = self.positions, window_ar.shape[0]
        q = pos[:, None] - ((pos[:, None] - window_ar[None, :]) % win)
        ring = pool.ring_slots(self.table_row, q)
        scratch = self.scratch_row * pool.P + (q - self.p)
        candidates = torch.where(q >= self.p, scratch, ring).view(self.rows, 1, win)
        return self.scratch_row * pool.P + torch.arange(self.rows, device=pos.device), candidates

    def commit(self, accepted: torch.Tensor) -> None:
        """Keep rows ``0 .. accepted`` (``accepted`` a 0-d tensor, graph safe): their private-ring KV moves home and
        each window page's carry block becomes the one after its last kept row."""
        ctx = get_global_ctx()
        pool, attn = ctx.kv_cache, ctx.attn_backend
        r = torch.arange(self.rows, device=self.p.device)
        keep = r <= accepted
        home = pool.ring_slots(self.table_row, self.positions)
        scratch = self.scratch_row * pool.P + r
        src = torch.where(keep, scratch, home)
        for layer in pool.private_window_layer_ids:
            ring = pool.window_pool[layer]
            ring.index_copy_(0, home, ring.index_select(0, src))
        last = accepted.long().view(1)
        for layer, (blocks, slots) in self.blocks.items():
            final, final_slot = blocks.index_select(0, last), slots.index_select(0, last)
            for i in range(self.rows):  # in row order: a page ends on its last kept row's block
                attn.write_carry_blocks(layer, torch.where(keep[i], slots[i : i + 1], final_slot),
                                        torch.where(keep[i], blocks[i : i + 1], final))


@dataclass
class DecodeStepContext:
    """Everything a decode step resolves once for all layers (a capture records it once): the shared
    pool's ring slots (the compressor's carry ring keys on them), the shared / private tier
    candidates, and each RoPE table gathered at the step's positions. ``verify``: the step is a
    speculative verify (``VerifyRows``)."""

    window_slots: torch.Tensor
    prev_window_slots: torch.Tensor
    shared: TierCandidates
    private: TierCandidates | None
    freqs: dict
    verify: VerifyRows | None = None

    @classmethod
    def build(cls, layers, md, pos: torch.Tensor, rows: torch.Tensor, window: int, topk: int,
              verify: VerifyRows | None = None) -> "DecodeStepContext":
        B = pos.shape[0]

        def tier(slots, window_topk):
            win32 = window_topk.to(torch.int32)
            buf = torch.empty((B, 1, window + topk), dtype=torch.int32, device=pos.device)
            buf[..., :window].copy_(window_topk)
            return TierCandidates(slots, win32, buf)

        window_slots, prev_window_slots, window_topk = md.window_ctx(pos, rows)
        private = None
        pool = get_global_ctx().kv_cache
        if pool.private_window_layer_ids:
            private = tier(*(verify.private_ctx(pool, md.window_ar) if verify is not None else md.private_window_ctx(pos, rows)))
        tables: dict = {}
        for layer in layers:
            key = layer.freqs_key
            if key not in tables:
                tables[key] = layer.freqs.index_select(0, pos)
        return cls(window_slots, prev_window_slots, tier(window_slots, window_topk), private, tables, verify)


__all__ = ["DSV41Attention", "DecodeStepContext", "TierCandidates", "VerifyRows"]
