"""DeepSeek-V4.1-Flash model (engine-native port of ``inference/model.py``).

    embed -> hc_mult residual streams -> [Engram at 1, 14] -> 40 blocks (single-pass mHC around
    DSV41 attention and MoE) -> collapse with the last block's pre gates -> norm -> head

Single-pass mHC (``layers/mhc.py``): each sublayer boundary applies the PREVIOUS sublayer's post /
comb to the streams, predicts this sublayer's (pre, post, comb) from the updated streams, and mixes
the sublayer input with the pre gates the previous sublayer predicted. The chain state
``(y, residual, post, comb, pre)`` threads through the layer loop; layer 0's attention starts it
with a one-hot pre on stream 0 and no pending post.

Causal Encoder-Decoder: the decoder's kv source (layer 20) compresses ITS INPUT -- the final encoder
hidden state -- into the global KV every decoder layer reads. Under Decoder SWA Bounded Replay the
decoder layers run on each request's last ``window_size`` prompt tokens only (their sliding window
truncated at the start of that window, see the backend; a prefix hit stops before it, so those tokens
are always prefilled); layer 20 still publishes global KV for every prompt token.
``--swa-decoder-replay exact`` runs the decoder on every token (the reference numerics).

KV addressing is the attention backend's; pool buffers are read off the live pool per access, so a
runtime cache rebuild needs no unbind. Decode is batched and CUDA-graph safe (the DSV4 precedent).
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, List, NamedTuple

import torch
from kernel_inference.attention.dsv41_sparse import DSV41AttnMetadata, PrefillSegment, SharedSelection
from kernel_inference.core import get_global_ctx
from kernel_inference.utils import init_logger
from kernel_inference.kernel.triton.dsv4 import rows as _rows
from kernel_inference.kernel.triton.dsv4.rows import rows_invariant, rows_invariant_active
from kernel_inference.layers import BaseOP, OPList, ParallelLMHead, RMSNorm, VocabParallelEmbedding
from kernel_inference.layers.mhc import mhc_fused_post_pre_single_pass, mhc_mix_input, mhc_post
from kernel_inference.models.blocks import BaseLLMModel, embed_input_ids

from .args import DeepseekV41Args
from .attention import DSV41Attention, DecodeStepContext
from .engram import EngramLayer
from .moe import MoE

if TYPE_CHECKING:
    from kernel_inference.models.config import ModelConfig

POST_MULT = 2.0  # post gates are 2 * sigmoid (reference hc_split_sinkhorn)


class Streams(NamedTuple):
    """The single-pass mHC chain state between sublayers: the last sublayer output ``y`` with its
    not-yet-applied ``post`` / ``comb``, the residual streams ``[T, hc, dim]`` they apply to, and
    the ``pre`` gates ``[T, hc]`` the next sublayer mixes its input with."""

    y: torch.Tensor | None
    residual: torch.Tensor
    post: torch.Tensor | None
    comb: torch.Tensor | None
    pre: torch.Tensor

    def materialize(self) -> torch.Tensor:
        """The streams with the pending post applied."""
        if self.post is None:
            return self.residual
        return mhc_post(self.y, self.residual, self.post, self.comb)


def cut_segments(segments: List[PrefillSegment], a: int, b: int) -> List[PrefillSegment]:
    """The parts of ``segments`` inside stream rows ``[a, b)``, re-based to the piece (offsets from ``a``)."""
    out = []
    for seg in segments:
        lo, hi = max(a, seg.offset), min(b, seg.offset + seg.n)
        if lo < hi:
            out.append(PrefillSegment(lo - a, hi - lo, seg.table_idx, seg.start_pos + lo - seg.offset, seg.window_floor))
    return out


def _chunk_engram_rows(block, T: int):
    """``rows(a, b)``: rows ``[a, b)`` of a ``T``-row chunk's table rows for ``block``'s Engram, asked for in order
    (a disk table reads them piece by piece, so only one piece is on the device); None without an Engram table."""
    if block.engram is None or getattr(block.engram, "_table", None) is None:
        return None
    table = block.engram._table
    if hasattr(table, "lookup_rows"):
        return lambda a, b: table.lookup_rows(a, b, T)
    full = table.lookup(T)
    return lambda a, b: full[a:b]


def _rows_of(s: Streams, a: int, b: int) -> Streams:
    return Streams(*(None if t is None else t[a:b] for t in s))


logger = init_logger(__name__)

# research: FREETOKEN_PREFILL_PROFILE=1 times a layer-major prefill on the GPU (events, no syncs until the chunk ends)
_PROFILE = os.environ.get("FREETOKEN_PREFILL_PROFILE") == "1"
_prof_events: list | None = None


def _prof_mark(label: str) -> None:
    """The GPU time since the previous mark is charged to ``label`` (``"piece"`` starts a layer-major piece)."""
    if _prof_events is not None:
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        _prof_events.append((label, e))


from kernel_inference.kernel.triton.gpu_stamps import stamp as _stamp


class Block(BaseOP):
    # called with the streams entering the block (pending post applied, after Engram): the DSpark target layers
    capture = None

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str = ""):
        args: DeepseekV41Args = config.dsv41_args
        self.layer_id = layer_id
        self.role = args.roles[layer_id]
        self.norm_eps = args.norm_eps
        self.hc_eps = args.hc_eps
        self.sinkhorn = args.hc_sinkhorn_iters
        hc, dim = args.hc_mult, args.dim
        mix = (2 + hc) * hc
        self.attn = DSV41Attention(args, self.role, quant_config=config.quant, prefix=f"{prefix}.attn")
        self.ffn = MoE(config, layer_id, prefix=f"{prefix}.ffn")
        self.attn_norm = RMSNorm(dim, args.norm_eps)
        self.ffn_norm = RMSNorm(dim, args.norm_eps)
        self.engram = EngramLayer(args, layer_id, quant_config=config.quant, prefix=f"{prefix}.engram") if layer_id in args.engram_layer_ids else None
        self.hc_attn_fn = torch.empty(mix, hc * dim, dtype=torch.float32)
        self.hc_ffn_fn = torch.empty(mix, hc * dim, dtype=torch.float32)
        self.hc_attn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_ffn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_attn_scale = torch.empty(3, dtype=torch.float32)
        self.hc_ffn_scale = torch.empty(3, dtype=torch.float32)

    def _boundary(self, s: Streams, fn, scale, base):
        residual, post, comb, pre_next, x = mhc_fused_post_pre_single_pass(
            s.y if s.y is not None else s.residual[:, 0], s.residual, s.post, s.comb, s.pre, fn, scale, base,
            self.norm_eps, self.hc_eps, POST_MULT, self.sinkhorn,
        )
        return residual, post, comb, pre_next, x

    def attn_input(self, s: Streams, *, image_mask: torch.Tensor | None = None, engram_rows: torch.Tensor | None = None):
        """Apply the pending post, predict the attention gates, mix and norm the attention input.
        Returns ``(residual, post, comb, pre_next, x)``. ``engram_rows``: this slice's table rows (a layer-major
        prefill looks the chunk up once and hands each piece its part)."""
        if self.engram is not None:
            s = Streams(None, self.engram.forward(s.materialize(), engram_rows, image_mask=image_mask), None, None, s.pre)
        residual, post, comb, pre_next, x = self._boundary(s, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base)
        if self.capture is not None:
            self.capture(residual)
        return residual, post, comb, pre_next, self.attn_norm.forward(x)

    def ffn_step(self, y: torch.Tensor, residual, post, comb, pre, *, image_mask: torch.Tensor | None = None) -> Streams:
        """The FFN sublayer after the attention output ``y``: boundary, norm, MoE; returns the chain state."""
        residual, post, comb, pre_next, x = self._boundary(Streams(y, residual, post, comb, pre), self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base)
        x = self.ffn_norm.forward(x)
        _prof_mark("boundary")
        return Streams(self.ffn.forward(x, image_mask=image_mask), residual, post, comb, pre_next)

    def forward_prefill(self, s: Streams, segments: List[PrefillSegment], positions: torch.Tensor, image_mask: torch.Tensor | None = None,
                        engram_rows: torch.Tensor | None = None) -> Streams:
        return self.ffn_step(*self.attn_step(s, segments, positions, image_mask, engram_rows), image_mask=image_mask)

    def attn_step(self, s: Streams, segments: List[PrefillSegment], positions: torch.Tensor, image_mask: torch.Tensor | None = None,
                  engram_rows: torch.Tensor | None = None) -> tuple:
        """The attention sublayer of a prefill: ``(y, residual, post, comb, pre_next)`` for :meth:`ffn_step`."""
        _prof_mark("io")
        residual, post, comb, pre_next, x = self.attn_input(s, image_mask=image_mask, engram_rows=engram_rows)
        _prof_mark("input")
        if self.attn.compressor is not None:
            self.attn.publish_prefill(x, segments)
        _prof_mark("publish")
        return self.attn.forward_prefill(x, segments, positions), residual, post, comb, pre_next

    def forward_prefill_narrowed(
        self, s: Streams, segments: List[PrefillSegment], rows: torch.Tensor, query_segments: List[PrefillSegment],
        query_positions: torch.Tensor, image_mask: torch.Tensor | None = None, query_image_mask: torch.Tensor | None = None,
    ) -> Streams | None:
        """``forward_prefill`` with a row cut after the global KV is published: the attention input and
        ``publish_prefill`` cover every token of ``segments``, the attention and the FFN only ``rows``
        (tiled by ``query_segments``) -- the CED decoder's kv source under bounded replay. None when no
        query segment is left (every chunk in the batch ends before its prompt's last window)."""
        residual, post, comb, pre_next, x = self.attn_input(s, image_mask=image_mask)
        if self.attn.compressor is not None:
            self.attn.publish_prefill(x, segments)
        if not query_segments:
            return None
        y = self.attn.forward_prefill(x[rows], query_segments, query_positions)
        return self.ffn_step(y, residual[rows], post[rows], comb[rows], pre_next[rows], image_mask=query_image_mask)

    def forward_decode(self, s: Streams, pos: torch.Tensor, rows: torch.Tensor, dctx, cmp_stage_cap: int) -> Streams:
        _stamp(self.layer_id, 6)
        residual, post, comb, pre_next, x = self.attn_input(s)
        _stamp(self.layer_id, 7)
        y = self.attn.forward_decode(x, pos, rows, dctx, cmp_stage_cap)
        _stamp(self.layer_id, 11)
        return self.ffn_step(y, residual, post, comb, pre_next)


class Transformer(BaseOP):
    def __init__(self, config: ModelConfig, *, prefix: str = "model"):
        args: DeepseekV41Args = config.dsv41_args
        self.args = args
        self.embed = VocabParallelEmbedding(num_embeddings=args.vocab_size, embedding_dim=args.dim,
                                            quant_config=config.quant, prefix=f"{prefix}.embed")
        self.layers = OPList([Block(config, i, prefix=f"{prefix}.layers.{i}") for i in range(args.n_layers)])
        self.norm = RMSNorm(args.dim, args.norm_eps)

    def bind(self, device: torch.device) -> dict:
        tables: dict = {}  # one RoPE table per distinct parameter set, shared by the layers using it
        for block in self.layers.op_list:
            block.attn.bind(device, tables)
        return tables

    def capture_main_hidden(self, layer_ids, rows: int, device: torch.device) -> None:
        """Keep the target hidden state the DSpark head reads: the mean over the hc streams entering each of
        ``layer_ids``, concatenated. Decode writes rows ``[:B]`` of a static buffer (graph safe); a prefill keeps
        its decoder rows and their positions (:meth:`prefill_main_hidden`)."""
        dim = self.args.dim
        self._main_hidden = torch.zeros(rows, len(layer_ids) * dim, dtype=torch.bfloat16, device=device)
        self._prefill_main: list = [None] * len(layer_ids)
        self._prefill_main_pos = None

        def capture(col: int, residual: torch.Tensor) -> None:
            h = residual.mean(dim=1)
            if get_global_ctx().batch.is_prefill:
                if self._capture_parts is not None:  # a layer-major prefill hands the rows over piece by piece
                    parts = self._capture_parts.setdefault(col, [])
                    parts.append(h)
                    # the head seeds from the chunk's last window: keep at least one piece of tail rows
                    while len(parts) > 1 and sum(p.shape[0] for p in parts[1:]) >= _rows.PREFILL_PIECE_ROWS:
                        parts.pop(0)
                else:
                    self._prefill_main[col] = h
            else:
                self._main_hidden[: h.shape[0], col * dim : (col + 1) * dim].copy_(h)

        for col, layer_id in enumerate(layer_ids):
            self.layers.op_list[layer_id].capture = lambda residual, col=col: capture(col, residual)

    @property
    def main_hidden(self) -> torch.Tensor:
        """The last decode step's target rows ``[rows, |targets| * dim]``."""
        return self._main_hidden

    def prefill_main_hidden(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """The last prefill's target rows and their positions (the decoder rows; None when the chunk ran none). Under
        bounded replay an encoder-side target keeps every token and a decoder-side one the prompt's last window: for
        one request the window is the stream's tail, so the rows line up from the end."""
        if any(h is None for h in self._prefill_main):
            return None, None
        n = min(h.shape[0] for h in self._prefill_main)
        return torch.cat([h[h.shape[0] - n :] for h in self._prefill_main], dim=-1), self._prefill_main_pos[-n:]

    def _entry(self, input_ids: torch.Tensor) -> Streams:
        return self._entry_of(embed_input_ids(self.embed, input_ids, get_global_ctx().batch))

    def _entry_of(self, h: torch.Tensor) -> Streams:
        residual = h.unsqueeze(1).expand(-1, self.args.hc_mult, -1).contiguous()
        pre = torch.zeros(h.shape[0], self.args.hc_mult, dtype=torch.float32, device=h.device)
        pre[:, 0] = 1.0
        return Streams(None, residual, None, None, pre)

    def _exit(self, s: Streams) -> torch.Tensor:
        return self.norm.forward(mhc_mix_input(s.materialize(), s.pre))

    _capture_parts: dict | None = None

    def prefill(self, input_ids: torch.Tensor, positions: torch.Tensor, md: DSV41AttnMetadata) -> torch.Tensor:
        if not _PROFILE:
            return self._prefill(input_ids, positions, md)
        # research: the allocator's peak above what was live before the chunk (the VRAM a chunk this size needs)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        out = self._prefill(input_ids, positions, md)
        torch.cuda.synchronize()
        logger.info_rank0(f"prefill memory: {input_ids.shape[0]} rows, peak {(torch.cuda.max_memory_allocated() - base) / 2**20:.0f} MiB "
                          f"above the {base / 2**30:.2f} GiB live before")
        return out

    def _prefill(self, input_ids: torch.Tensor, positions: torch.Tensor, md: DSV41AttnMetadata) -> torch.Tensor:
        """Ragged prefill over the flat new-token stream; returns the hidden states the head reads (the
        decoder stream under bounded replay, where ``md.last_indices`` also point, plus the placeholder
        row ``md.decoder_pad`` asks for)."""
        image_mask = input_ids >= self.args.vocab_size if get_global_ctx().batch.mm_embeds is not None else None
        segments, dec_segments, rows = md.segments, md.decoder_segments, md.decoder_rows
        decoder_start = self.args.decoder_start_layer
        if rows is not None:
            dec_positions = positions[rows]
            dec_image_mask = None if image_mask is None else image_mask[rows]
        if hasattr(self, "_prefill_main"):
            self._prefill_main = [None] * len(self._prefill_main)
            self._prefill_main_pos = dec_positions if rows is not None else positions
        layer_major = input_ids.shape[0] > _rows.PREFILL_PIECE_ROWS
        if (stage := getattr(self, "_stage_tier", None)) is not None:
            # whole-layer staging only pays when the pass reads nearly every expert; a few hundred rows (a cached
            # system prompt's new turn) need about half, and staged reads queue ahead of the ones the GPU waits on
            stage[0].set_stage_ahead(layer_major, stage[1])
        if layer_major:
            return self._prefill_layer_major(input_ids, positions, md, image_mask)
        s = self._entry(input_ids)
        dtype = s.residual.dtype
        for block in self.layers.op_list:
            if rows is None or block.layer_id < decoder_start:
                s = block.forward_prefill(s, segments, positions, image_mask)
            elif block.layer_id == decoder_start:
                s = block.forward_prefill_narrowed(s, segments, rows, dec_segments, dec_positions, image_mask, dec_image_mask)
                if s is None:
                    break
            else:
                s = block.forward_prefill(s, dec_segments, dec_positions, dec_image_mask)
        pad = [torch.zeros(1, self.args.dim, dtype=dtype, device=input_ids.device)] if md.decoder_pad else []
        return torch.cat([self._exit(s)] + pad) if s is not None else pad[0]

    def _prefill_layer_major(self, input_ids: torch.Tensor, positions: torch.Tensor, md: DSV41AttnMetadata, image_mask) -> torch.Tensor:
        """A chunk above ``PREFILL_PIECE_ROWS`` rows: every layer runs the whole chunk before the next layer starts
        (its experts load once per chunk), in ``PREFILL_PIECE_ROWS``-row pieces taken in order. A piece only needs
        the KV of the rows before it, which the earlier pieces of the same layer stored, so each piece computes
        exactly what a piece-sized chunk at that offset computes: the bits, and the activation memory, of
        piece-sized chunks. The streams between layers wait in pinned host memory (:meth:`_host_streams`), so the
        chunk-wide VRAM is the embeddings, the Engram rows and the output rows."""
        P = _rows.PREFILL_PIECE_ROWS
        group = max(1, _rows.PREFILL_MOE_GROUP_ROWS // P)  # pieces per routed-expert launch
        T = input_ids.shape[0]
        batch = get_global_ctx().batch
        if batch.mm_embeds is None:
            # each piece embeds its own rows (a row-wise lookup): no chunk-wide embedding on the device
            h = None
            embed_rows = lambda a, b: self.embed.forward(input_ids[a:b])
        else:
            h = embed_input_ids(self.embed, input_ids, batch)
            embed_rows = lambda a, b: h[a:b]
        dtype, device = self.embed.forward(input_ids[:1]).dtype, input_ids.device
        spans = [(a, min(T, a + P)) for a in range(0, T, P)]
        segments, dec_segments, rows = md.segments, md.decoder_segments, md.decoder_rows
        pieces = [cut_segments(segments, a, b) for a, b in spans]
        mask = (lambda a, b: None) if image_mask is None else (lambda a, b: image_mask[a:b])
        decoder_start = self.args.decoder_start_layer
        self._capture_parts = {} if hasattr(self, "_prefill_main") else None
        # the picks an indexer layer hands to the reuse layers below it are per row: one selection per piece
        shared, selections = md.selection, [SharedSelection() for _ in spans]
        host: list | None = None  # the chunk's streams after the last finished layer

        def piece_in(a: int, b: int) -> Streams:
            if host is None:
                return self._entry_of(embed_rows(a, b))
            return Streams(*(None if t is None else t[a:b].to(device, non_blocking=True) for t in host))


        global _prof_events
        if _PROFILE:
            torch.cuda.synchronize()
            _prof_events, t_wall = [], time.perf_counter()
        n_loop = 0
        try:
            for block in self.layers.op_list:
                if rows is not None and block.layer_id >= decoder_start:
                    break
                table = _chunk_engram_rows(block, T)
                nxt = None
                for g in range(0, len(spans), group):
                    # the group's attention piece by piece (each needs only the KV of the rows before it), then one
                    # MoE over the group (Block.ffn_step -> MoE.forward: the routed experts in one launch)
                    ga, gb = spans[g][0], spans[min(g + group, len(spans)) - 1][1]
                    held = None
                    for (a, b), segs, sel in zip(spans[g : g + group], pieces[g : g + group], selections[g : g + group]):
                        md.selection = sel
                        _prof_mark("piece")
                        parts = block.attn_step(piece_in(a, b), segs, positions[a:b], mask(a, b),
                                                engram_rows=None if table is None else table(a, b))
                        if held is None:
                            held = [None if t is None else t.new_empty((gb - ga, *t.shape[1:])) for t in parts]
                        for keep, t in zip(held, parts):
                            if keep is not None:
                                keep[a - ga : b - ga].copy_(t)
                        del parts
                    out = block.ffn_step(*held, image_mask=mask(ga, gb))
                    del held
                    _prof_mark("ffn")
                    if nxt is None:
                        nxt = self._host_streams(out, T)
                    for buf, t in zip(nxt, out):
                        if buf is not None:
                            buf[ga:gb].copy_(t, non_blocking=True)
                    del out
                    _prof_mark("io")
                host = nxt
                n_loop = len(_prof_events) if _prof_events is not None else 0
            else:
                pad = [torch.zeros(1, self.args.dim, dtype=dtype, device=device)] if md.decoder_pad else []
                return torch.cat([self._exit(piece_in(a, b)) for a, b in spans] + pad)
            # bounded replay: the first decoder layer publishes for every row, its attention and FFN run on the
            # prompt's last window only (Block.forward_prefill_narrowed, piece by piece), the rest on those rows
            block = self.layers.op_list[decoder_start]
            dec_positions = positions[rows]
            dec_image_mask = None if image_mask is None else image_mask[rows]
            kept = [[] for _ in range(5)]
            md.selection = shared  # the decoder indexes its own kv source
            table = _chunk_engram_rows(block, T)
            for (a, b), segs in zip(spans, pieces):
                residual, post, comb, pre_next, x = block.attn_input(piece_in(a, b), image_mask=mask(a, b),
                                                                     engram_rows=None if table is None else table(a, b))
                if block.attn.compressor is not None:
                    block.attn.publish_prefill(x, segs)
                local = rows[(rows >= a) & (rows < b)] - a
                for keep, t in zip(kept, (residual, post, comb, pre_next, x)):
                    keep.append(t[local])
            pad = [torch.zeros(1, self.args.dim, dtype=dtype, device=device)] if md.decoder_pad else []
            if not dec_segments:
                return pad[0]
            residual, post, comb, pre_next, x = (torch.cat(k) for k in kept)
            y = block.attn.forward_prefill(x, dec_segments, dec_positions)
            s = block.ffn_step(y, residual, post, comb, pre_next, image_mask=dec_image_mask)
            for block in self.layers.op_list[decoder_start + 1 :]:
                s = block.forward_prefill(s, dec_segments, dec_positions, dec_image_mask)
            return torch.cat([self._exit(s)] + pad)
        finally:
            if _prof_events is not None:
                self._prof_report(_prof_events, n_loop, len(spans), time.perf_counter() - t_wall)
                _prof_events = None
            md.selection = shared
            parts, self._capture_parts = self._capture_parts, None
            if parts:
                for col, hs in parts.items():
                    self._prefill_main[col] = torch.cat(hs) if len(hs) > 1 else hs[0]

    @staticmethod
    @staticmethod
    def _prof_report(ev: list, n_loop: int, n_pieces: int, wall_s: float) -> None:
        """Sum the GPU time between marks by label, apart for each layer's first piece (its experts load there) and
        the other pieces; the bounded decoder's layers after the loop count as the tail."""
        torch.cuda.synchronize()
        first, rest, piece, wait = {}, {}, 0, {}
        for i in range(1, n_loop):
            label, e = ev[i]
            if label == "piece":
                piece += 1
                continue
            d = first if piece % n_pieces == 0 else rest
            ms = ev[i - 1][1].elapsed_time(e)
            d[label] = d.get(label, 0.0) + ms
            if label == "r.copy":  # the GPU waiting for missing experts, per layer of the loop
                wait[piece // n_pieces] = wait.get(piece // n_pieces, 0.0) + ms
        tail_wait = sum(ev[i - 1][1].elapsed_time(ev[i][1]) for i in range(max(n_loop, 1), len(ev)) if ev[i][0] == "r.copy")
        tail = ev[n_loop - 1][1].elapsed_time(ev[-1][1]) if len(ev) > n_loop else 0.0
        gpu = ev[0][1].elapsed_time(ev[-1][1])
        fmt = lambda d: " ".join(f"{k} {v / 1e3:.2f} s" for k, v in d.items())
        logger.info(f"prefill profile: {piece + 1} pieces ({n_pieces}/layer), wall {wall_s:.2f} s, gpu {gpu / 1e3:.2f} s; "
                    f"first piece of each layer: {fmt(first)}; other pieces: {fmt(rest)}; decoder tail {tail / 1e3:.2f} s "
                    f"(r.copy {tail_wait / 1e3:.2f} s); r.copy by layer (ms): "
                    + " ".join(f"{k}:{v:.0f}" for k, v in sorted(wait.items())))

    def _host_streams(self, like: Streams, T: int) -> list:
        """Pinned host buffers for a chunk's streams, shaped like the piece ``like`` but ``T`` rows long, kept for the
        next chunk. One set serves every layer: piece ``p`` reads its rows before it writes them, both copies queue
        on the compute stream in that order, and no other piece touches those rows."""
        from kernel_inference.kernel.pinned import alloc_pinned_tensor

        cur = getattr(self, "_pinned_streams", None)
        if cur is None or any((c is None) != (t is None) or (t is not None and (c.shape[0] < T or c.shape[1:] != t.shape[1:]
                                                                               or c.dtype != t.dtype)) for c, t in zip(cur, like)):
            # sized once for the longest chunk, exact-size: the caching host allocator never returned a smaller
            # prompt's buffers, so each new prompt length pinned another set (host RAM fell ~1-3 GB per length)
            rows = max(T, getattr(self, "_stream_rows", 0))
            self._pinned_streams = cur = None
            cur = [None if t is None else alloc_pinned_tensor(rows, *t.shape[1:], dtype=t.dtype) for t in like]
            self._pinned_streams = cur
        return [None if c is None else c[:T] for c in cur]

    def decode(self, input_ids: torch.Tensor, pos: torch.Tensor, md: DSV41AttnMetadata, cmp_stage_cap: int, verify=None) -> torch.Tensor:
        """``verify`` (``VerifyRows``): the rows are one request's consecutive positions (a speculative verify)."""
        B = input_ids.shape[0]
        rows = torch.arange(B, device=input_ids.device)
        s = self._entry(input_ids)
        # the layer-invariant step context, resolved once (a capture records it once): ring slots and
        # window candidates of the shared pool -- and of the private rings when bounded replay keeps
        # the decoder's window KV per request -- plus each RoPE table at the step's positions
        dctx = DecodeStepContext.build([b.attn for b in self.layers.op_list], md, pos, rows, self.args.window_size, self.args.index_topk, verify)
        for block in self.layers.op_list:
            s = block.forward_decode(s, pos, rows, dctx, cmp_stage_cap)
        return self._exit(s)


class DeepseekV41ForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self._config = config
        self._args: DeepseekV41Args = config.dsv41_args
        self.model = Transformer(config)
        self.head = ParallelLMHead(num_embeddings=self._args.vocab_size, embedding_dim=self._args.dim, quant_config=config.quant, prefix="head")
        self._bound = False
        if self._args.dspark:
            from .dspark import DSparkHead

            self.mtp = DSparkHead(config)
        if config.is_multimodal:
            from .vision import DeepseekV41Vision

            self.visual = DeepseekV41Vision(config.vision_config, config.hidden_size,
                                           num_layers=self._args.n_layers, num_experts=self._args.n_routed_experts)

    def encode(self, item):
        return self.visual.forward(item)

    def place_encoder_weights(self, mode: str) -> None:
        self.visual.place_weights(mode)

    def _ensure_bound(self) -> None:
        if not self._bound:
            tables = self.model.bind(get_global_ctx().kv_cache.device)
            if getattr(self, "mtp", None) is not None:
                self.mtp.bind(get_global_ctx().kv_cache.device, tables)
            if self._config.is_multimodal:
                for i, block in enumerate(self.model.layers.op_list):
                    block.ffn.gate._bias_vl = self.visual.routing_bias[i]
            self._bound = True

    def mark_for_rebind(self) -> None:
        """A runtime pool rebuild changes nothing the model caches (rope tables are pool-independent),
        but the engine asks; re-bind is cheap and keeps the contract with the DSV4 sibling."""
        self._bound = False

    def bind_expert_tier(self, tier) -> None:
        """The NVMe expert tier stages the next layers' experts in RAM during each layer-major prefill pass (exact: it
        changes only when experts are read). FREETOKEN_PREFILL_STAGE = how many layers ahead (default 1, 0 = off)."""
        depth = int(os.environ.get("FREETOKEN_PREFILL_STAGE", "1"))
        tier.set_stage_ahead(depth > 0, max(1, depth))
        if depth > 0 and os.environ.get("FREETOKEN_PREFILL_STAGE_SMALL") != "1":  # research: =1 restores staging every pass
            self.model._stage_tier = (tier, depth)
        # research: FREETOKEN_PREFILL_SWEEP_EVICT=1 evicts the finished layers' experts first during a prefill pass
        tier.set_sweep_evict(os.environ.get("FREETOKEN_PREFILL_SWEEP_EVICT") == "1")

    def enable_next_layer_prefetch(self, tier) -> None:
        """--moe-nvme-prefetch next-layer: every decode layer predicts the next layer's experts for the NVMe tier."""
        blocks = self.model.layers.op_list
        for block, nxt in zip(blocks, blocks[1:]):
            block.ffn.bind_next_router(nxt.ffn.gate, tier)

    def enable_eviction_hints(self, hints, slot_for_id: torch.Tensor) -> None:
        """--moe-nvme-ram-policy learned: every layer's router logits feed the tier's eviction hints."""
        for block in self.model.layers.op_list:
            block.ffn.bind_eviction_hints(hints, slot_for_id)

    def load_extra_device_weights(self, engine_config) -> None:
        """The DSpark head's resident experts and the target-row capture (no-op without --spec-type); counted as
        weights, so the offload cache sizes itself from what is left."""
        if getattr(self, "mtp", None) is None:
            return
        device = self.head.weight.device
        self.mtp.load_experts(engine_config.model_path, device, dummy=getattr(engine_config, "use_dummy_weight", False))
        self.model.capture_main_hidden(self._args.dspark_target_layer_ids, max(64, self._args.max_batch_size), device)

    def make_speculator(self, spec_type: str, spec):
        """The runner behind --spec-type (engine): ``mtp`` verifies DSpark's drafts, ``mtp-shadow`` only drafts
        beside normal decode and scores them; FREETOKEN_DSPARK_REPORT names a JSON report."""
        import os

        from .dspark import DSparkShadow, DSparkSpec

        report = os.environ.get("FREETOKEN_DSPARK_REPORT")
        if spec_type == "mtp-shadow":
            return DSparkShadow(self, report)
        runner = DSparkSpec(self, spec, report)
        runner.dummy_row = self._args.max_batch_size - 1  # the engine's dummy request (table row max_running_req)
        return runner

    def engram_layers(self) -> List[EngramLayer]:
        return [b.engram for b in self.model.layers.op_list if b.engram is not None]

    def load_host_tables(self, engine_config) -> int:
        """Attach the Engram tables (streamed from the checkpoint shards or GGUF; zeros for dummy weights)
        and take over ``forward_host_ctx`` so every dispatch stages its rows. Returns the pinned
        host bytes the engine reserves from its pin budget."""
        import os

        self.model._stream_rows = int(getattr(engine_config, "max_extend_tokens", 0) or 0)
        layers = self.engram_layers()
        if not layers:
            return 0
        device = torch.device("cuda", torch.cuda.current_device())
        if getattr(engine_config, "use_dummy_weight", False):
            from .engram import ZeroEngramTable

            for layer in layers:
                layer.attach_table(ZeroEngramTable(layer.width, device))
            return 0
        from kernel_inference.models.gguf.reader import gguf_config_source
        from .engram_table import EngramDiskTable, EngramHost, engram_row_source

        if (gguf_src := gguf_config_source(engine_config.model_path)) is not None:
            from .gguf import gguf_engram_tables

            hash, sources = gguf_engram_tables(gguf_src, self._args)
        else:
            from kernel_inference.utils import download_hf_weight
            from transformers import AutoTokenizer
            from .engram import EngramHash, build_compressed_token_map

            folder = download_hf_weight(engine_config.model_path)
            token_map, compressed_vocab = build_compressed_token_map(AutoTokenizer.from_pretrained(folder, trust_remote_code=True))
            hash = EngramHash(self._args, token_map, compressed_vocab)
            sources = [engram_row_source(folder, layer.layer_id) for layer in layers]
        graph_rows = max(engine_config.max_running_req, engine_config.cuda_graph_max_bs or 0, 1)
        if getattr(self, "mtp", None) is not None:  # a DSpark verify stages its rows: the token and the drafts
            graph_rows = max(graph_rows, self._args.dspark_block_size + 1)
        tables = [
            EngramDiskTable(
                source, hash.n_cols, device,
                max_graph_rows=graph_rows,
                max_extend_tokens=engine_config.max_extend_tokens,
                use_io_uring=os.getenv("FREETOKEN_ENGRAM_IO_URING", "1") != "0",
            )
            for source in sources
        ]
        for layer, table in zip(layers, tables):
            layer.attach_table(table)
        self._engram_host = EngramHost(hash, tables, device, sync_mode=os.getenv("FREETOKEN_ENGRAM_SYNC", "auto"))
        self.forward_host_ctx = self._engram_host.forward_host_ctx
        return sum(t._graph_pinned.numel() + sum(b.numel() for b in t._eager_pinned) for t in tables)

    @torch.inference_mode()
    def forward_verify(self, ids: torch.Tensor, verify, cmp_stage_cap: int | None = None) -> torch.Tensor:
        """Logits ``[R, vocab]`` of a speculative verify's rows ``ids [R]`` at ``verify.positions`` (``VerifyRows``):
        row ``r`` is bit-identical to the plain decode step at position ``p + r``. The global batch is the verify's, a
        decode batch whose metadata names the request's page-table row once per row; ``verify.commit`` follows."""
        self._ensure_bound()
        md = get_global_ctx().batch.attn_metadata
        pos = verify.positions
        if cmp_stage_cap is None:
            cmp_stage_cap = md.stage_width - 1 if torch.cuda.is_current_stream_capturing() else int(pos.max().item())
        with rows_invariant():
            hidden = self.model.decode(ids, pos, md, cmp_stage_cap, verify=verify)
            return torch.cat([self.head.forward(hidden[i : i + 1]) for i in range(ids.shape[0])])

    def forward(self) -> torch.Tensor:
        self._ensure_bound()
        batch = get_global_ctx().batch
        md = batch.attn_metadata
        assert isinstance(md, DSV41AttnMetadata)
        if batch.is_prefill:
            hidden = self.model.prefill(batch.input_ids, batch.positions.long(), md)
        else:
            input_ids = batch.input_ids
            B = batch.padded_size
            pos = batch.positions.long().view(-1)[:B]
            if torch.cuda.is_current_stream_capturing():
                cmp_stage_cap = md.stage_width - 1
            else:
                cmp_stage_cap = int(pos.max().item())
            hidden = self.model.decode(input_ids.view(B), pos, md, cmp_stage_cap)
            if rows_invariant_active() and B > 1:  # BLAS picks the head's reduction by the row count
                return torch.cat([self.head.forward(hidden[i : i + 1]) for i in range(B)])
        return self.head.forward(hidden)


__all__ = ["DeepseekV41ForCausalLM", "Transformer", "Block", "Streams"]
