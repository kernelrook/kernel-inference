"""Qwen3.8-Flash-Next MTP head (checkpoint ``mtp.*``), served with --spec-type mtp or mtp-shadow.

One extra QSA decoder layer (``mtp.layers.0``, block-fp8 experts kept resident) drafts the token after next.
At position ``p`` it reads the next token ``t[p+1]`` and the decoder's final streams ``R[p]`` (before the
top-level mixer)::

    x  = fc_embedding(norm_e(embed(t[p+1]))) + fc_hidden(norm_h(R[p]))   # fc_hidden per stream
    R' = layer(x);  draft = lm_head(mixer(R'))                           # predicts t[p+2]

Its KV and index slab live in the QSA pool under ``qwen4_args.mtp_layer_id``, at the same slots as the
decoder's position ``p``, so it runs on the decoder's own batch.

``mtp-shadow`` drafts beside normal decode without changing any output: each step scores the previous
draft against the token just sampled and writes the counts to FREETOKEN_QWEN_MTP_REPORT.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Sequence

import torch
from kernel_inference.core import get_global_ctx
from kernel_inference.kernel.triton.state_row_copy import copy_state_row
from kernel_inference.layers import BaseOP, GemmaPlusOneRMSNorm, LinearReplicated, OPList
from kernel_inference.layers.moe import MoELayer
from kernel_inference.models.qwen3_5_moe.moe import _SharedExpert

from .attention import Qwen4ExpAttention
from .hc import GatedResidual
from .model import Qwen4ExpDecoderLayer
from .moe import Qwen4ExpMoE

if TYPE_CHECKING:
    from kernel_inference.core import Batch
    from kernel_inference.engine.config import SpeculativeConfig
    from kernel_inference.models.config import ModelConfig


# Sampled verify keeps each distribution as its SPEC_TOPK largest entries; a request with a larger top_k decodes normally.
SPEC_TOPK = 64

# Token ids ranked by frequency in English text and code (results/qwen3.8-perf/vocab_freq_order.py); the draft head
# scores the first --draft-vocab-size of them unless --draft-vocab names another order.
_DRAFT_ORDER = Path(__file__).with_name("mtp_draft_vocab.json")


def draft_token_order(vocab_size: int, path: str | None = None) -> torch.Tensor:
    """Every token id once, most frequent first: the saved tensor at ``path``, or the shipped ranking followed by the
    unranked ids in id order."""
    if path:
        order = torch.load(path).to(torch.int64).flatten()
    else:
        shipped = json.loads(_DRAFT_ORDER.read_text())
        if shipped["vocab_size"] != vocab_size:
            raise ValueError(f"the shipped MTP draft order is for {shipped['vocab_size']} tokens, the LM head has "
                             f"{vocab_size}; pass --draft-vocab or --draft-vocab-size 0")
        ranked = torch.tensor(shipped["ranked"], dtype=torch.int64)
        unranked = torch.ones(vocab_size, dtype=torch.bool)
        unranked[ranked] = False
        order = torch.cat([ranked, unranked.nonzero().flatten()])
    if order.numel() == 0 or int(order.min()) < 0 or int(order.max()) >= vocab_size:
        raise ValueError(f"MTP draft order must hold token ids in [0, {vocab_size})")
    return order


def sparse_probs(logits: torch.Tensor, temperature: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor,
                 k: int = SPEC_TOPK) -> tuple[torch.Tensor, torch.Tensor]:
    """The sampler's distribution as its ``k`` largest entries: softmax of ``logits / temperature`` over the whole
    vocabulary, then top-k, then top-p on the renormalized mass (the smallest prefix reaching ``top_p``).
    Returns ``(probs [rows, k] fp32, ids [rows, k] int64)``; filtered entries hold 0."""
    z = logits.float() / temperature.view(-1, 1)
    vals, ids = torch.topk(z, k, dim=-1)
    probs = torch.exp(vals - torch.logsumexp(z, dim=-1, keepdim=True))
    rank = torch.arange(k, device=z.device)
    probs = torch.where(rank < top_k.view(-1, 1), probs, 0.0)
    probs = probs / probs.sum(-1, keepdim=True)
    probs = torch.where(probs.cumsum(-1) - probs < top_p.view(-1, 1), probs, 0.0)
    return probs / probs.sum(-1, keepdim=True), ids


def sample_sparse(probs: torch.Tensor, ids: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """One inverse-CDF draw per row from ``probs [rows, k]`` with uniforms ``u [rows]``: ``(id [rows], its probability [rows])``."""
    cdf = probs.cumsum(-1)
    idx = (cdf < u.view(-1, 1) * cdf[:, -1:]).sum(-1, keepdim=True).clamp(max=probs.shape[-1] - 1)
    return ids.gather(-1, idx).view(-1), probs.gather(-1, idx).view(-1)


def spec_mode(req) -> str | None:
    """How a request can speculate: "greedy", "sampled" (temperature with top_k <= SPEC_TOPK) or None."""
    sp = req.sampling_params
    if sp is None or sp.presence_penalty or sp.frequency_penalty:
        return None
    if sp.is_greedy:
        return "greedy"
    return "sampled" if 1 <= sp.top_k <= SPEC_TOPK else None


def drafts_to_verify(confidence: Sequence[float], p_min: float, draft_min: int) -> int:
    """llama.cpp's --draft-p-min / --draft-min rule: verify the leading drafts whose draft-head probability reaches
    ``p_min``; 0 (a plain decode step) when fewer than ``max(draft_min, 1)`` of them do."""
    n = 0
    for c in confidence:
        if c < p_min:
            break
        n += 1
    return n if n >= max(draft_min, 1) else 0


def _top_prob(logits: torch.Tensor) -> torch.Tensor:
    """The largest softmax probability per row (a greedy draft's confidence)."""
    z = logits.float()
    return (z.max(-1).values - torch.logsumexp(z, -1)).exp()


def _params(req, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sp = req.sampling_params
    return (torch.tensor([max(sp.temperature, 1e-6)], dtype=torch.float32, device=device),
            torch.tensor([sp.top_k], dtype=torch.int32, device=device),
            torch.tensor([min(max(sp.top_p, 1e-6), 1.0)], dtype=torch.float32, device=device))


class Qwen4ExpMTPMoE(Qwen4ExpMoE):
    """Qwen4ExpMoE with resident block-fp8 experts, whatever the decoder's MoE strategy.

    The experts sit in a dict so the engine's resident-expert loader (``iter_moe_layers``) never sees them;
    :meth:`Qwen4ExpMTP.load_experts` fills their banks."""

    def __init__(self, config: ModelConfig, *, prefix: str) -> None:
        self._box = {"experts": MoELayer(
            num_experts=config.num_experts,
            top_k=config.num_experts_per_tok,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            renormalize=config.norm_topk_prob,
            layer_id=0,
            quant_config=config.quant,
            prefix=f"{prefix}.experts",
        )}
        self.gate = LinearReplicated(config.hidden_size, config.num_experts, has_bias=False)
        self.shared_expert = _SharedExpert(
            config, config.hidden_size, config.shared_expert_intermediate_size, prefix=f"{prefix}.shared_expert",
        )
        self.shared_expert_gate = LinearReplicated(config.hidden_size, 1, has_bias=False)

    @property
    def experts(self) -> MoELayer:
        return self._box["experts"]


class Qwen4ExpMTPLayer(Qwen4ExpDecoderLayer):
    """A decoder QSA layer with the MTP's resident fp8 experts and no PLE."""

    def __init__(self, config: ModelConfig, layer_id: int, *, prefix: str) -> None:
        self._layer_id = layer_id
        self.expert_predictor = None
        self._is_linear = False
        self.self_attn = Qwen4ExpAttention(config, layer_id, prefix=f"{prefix}.self_attn")
        self.mlp = Qwen4ExpMTPMoE(config, prefix=f"{prefix}.mlp")
        self.attn_hyper_connection = GatedResidual(config, prefix=f"{prefix}.attn_hyper_connection")
        self.mlp_hyper_connection = GatedResidual(config, prefix=f"{prefix}.mlp_hyper_connection")
        self.ple = None
        for linear in (self.mlp.gate, self.mlp.shared_expert.gate_up_proj, self.mlp.shared_expert.down_proj,
                       self.attn_hyper_connection.input_mix_weight_up, self.mlp_hyper_connection.input_mix_weight_up,
                       self.self_attn.indexer.index_qk_proj, self.self_attn.qkv_proj, self.self_attn.o_proj):
            linear.decode_gemv = True


class Qwen4ExpMTP(BaseOP):
    """The checkpoint's ``mtp.*`` head (state-dict prefix ``mtp.``)."""

    def __init__(self, config: ModelConfig) -> None:
        args = config.qwen4_args
        assert args.mtp_layer_id is not None
        self.hc_count, self.hidden = args.hc_count, config.hidden_size
        H = config.hidden_size
        self.fc_embedding = LinearReplicated(H, H, has_bias=False)
        self.fc_hidden = LinearReplicated(H, H, has_bias=False)
        self.pre_fc_norm_embedding = GemmaPlusOneRMSNorm(H, eps=config.rms_norm_eps)
        # one norm over all hc_count streams, then fc_hidden per stream
        self.pre_fc_norm_hidden = GemmaPlusOneRMSNorm(self.hc_count * H, eps=config.rms_norm_eps)
        self.layers = OPList([Qwen4ExpMTPLayer(config, args.mtp_layer_id, prefix="mtp.layers.0")])
        self.hyper_connection_mixer = GatedResidual(config, use_combine=False, prefix="mtp.hyper_connection_mixer")
        for linear in (self.fc_embedding, self.fc_hidden, self.hyper_connection_mixer.input_mix_weight_up):
            linear.decode_gemv = True

    @property
    def experts(self) -> MoELayer:
        return self.layers.op_list[0].mlp.experts

    def build_draft_head(self, lm_weight: torch.Tensor, path: str | None, tokens: int) -> None:
        """Draft over the first ``tokens`` (--draft-vocab-size) ids of the draft order only, a contiguous copy of those
        LM-head rows; 0 drafts over the whole vocabulary. The draft only steers acceptance; the target model still
        verifies every token, so outputs are unchanged."""
        self._draft = None
        vocab = lm_weight.shape[0]
        if not 0 < tokens < vocab:
            return
        ids = draft_token_order(vocab, path)[:tokens].to(lm_weight.device)
        self._draft = (ids, lm_weight.index_select(0, ids).contiguous())

    def draft_logits(self, hidden: torch.Tensor, lm_head) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draft logits over the draft vocabulary and its token ids (None: the full vocabulary)."""
        draft = getattr(self, "_draft", None)
        if draft is None:
            return lm_head.quant_method.apply(lm_head, hidden), None
        ids, weight = draft
        return lm_head.quant_method.apply(SimpleNamespace(weight=weight, bias=None), hidden), ids

    def load_experts(self, model_path: str, device: torch.device, dummy: bool = False) -> int:
        """Pack the block-fp8 experts into device banks; returns their bytes."""
        from kernel_inference.moe.expert_banks import build_expert_banks

        from .weight import iter_mtp_expert_pieces

        layer = self.experts
        method = layer.quant_method
        pieces = () if dummy else iter_mtp_expert_pieces(model_path, layer.num_experts)
        banks = build_expert_banks(method, 1, pieces, device=device, dummy=dummy, resident=True)
        layer._expert_banks = {role: per_layer[0] for role, per_layer in banks.sources.items()}
        layer._expert_alphas = None
        return sum(t.numel() * t.element_size() for t in layer._expert_banks.values())

    def forward(self, embeds: torch.Tensor, streams: torch.Tensor, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """``embeds`` [T, H] (of ``t[p+1]``), ``streams`` [T, hc*H] (``R[p]``) -> (``R'`` [T, hc*H], mixed [T, H])."""
        T, hc, H = embeds.shape[0], self.hc_count, self.hidden
        e = self.fc_embedding.forward(self.pre_fc_norm_embedding.forward(embeds))
        h = self.fc_hidden.forward(self.pre_fc_norm_hidden.forward(streams).view(T * hc, H)).view(T, hc, H)
        R = self.layers.op_list[0].forward((h + e.unsqueeze(1)).view(T, hc * H), batch)
        return R, self.hyper_connection_mixer.mix(R)[0]


class MTPShadow:
    """Drafts one token per step beside normal decode and counts how often the next sampled token matches.

    Nothing it computes reaches the outputs: it only writes the MTP layer's own KV / index rows."""

    def __init__(self, model, spec: SpeculativeConfig, report: str | None) -> None:
        self.model = model
        self.report = report
        self.track_conf = False  # MTPSpec with --draft-p-min: keep each draft's probability for the next step
        self.reset()

    def reset(self) -> None:
        self.pending: dict[int, torch.Tensor] = {}  # req uid -> draft of its next sampled token (device scalar)
        self.pending_q: dict[int, tuple] = {}  # req uid -> the sampled draft's distribution (probs, ids, prob of the draft)
        self.pending_conf: dict[int, tuple] = {}  # req uid -> (its drafts' top probabilities on the host, ready event)
        self.hits: list[torch.Tensor] = []
        self.drafts: dict[int, list[torch.Tensor]] = {}  # req uid -> its drafts, one per forward, in position order
        self.steps = 0
        self.events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def _input_ids(self, batch: Batch, next_tokens: torch.Tensor) -> torch.Tensor:
        """``t[p+1]`` for every position the decoder just ran: the batch's ids shifted by one per request."""
        if not batch.is_prefill:
            ids = torch.zeros(batch.padded_size, dtype=torch.int32, device=next_tokens.device)
            ids[: batch.size] = next_tokens[: batch.size]
            return ids
        # runs after Req.complete_one, so the chunk bounds come from the metadata: cached_len is now the chunk end
        indptr = batch.attn_metadata.qo_indptr_cpu.tolist()
        parts, offset = [], 0
        for i, req in enumerate(batch.reqs):
            n = indptr[i + 1] - indptr[i]
            parts.append(batch.input_ids[offset + 1 : offset + n])
            end = req.cached_len
            if end < len(req.input_ids):  # a middle chunk: the next id is the prompt's
                parts.append(req.input_ids[end : end + 1].to(next_tokens.device, torch.int32))
            else:
                parts.append(next_tokens[i : i + 1].to(torch.int32))
            offset += n
        return torch.cat(parts)

    @torch.inference_mode()
    def step(self, batch: Batch, next_tokens: torch.Tensor) -> None:
        model = self.model
        streams = model.model.mtp_streams(batch)
        if streams is None:
            return
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        ids = self._input_ids(batch, next_tokens)
        embeds = model.model.embed_tokens.forward(ids)
        _, mixed = model.mtp.forward(embeds, streams[: ids.shape[0]], batch)
        if batch.is_prefill:  # one draft per request, from its last row
            mixed = mixed[batch.attn_metadata.get_last_indices(batch.size)]
        logits, vocab = model.mtp.draft_logits(mixed[: batch.size], model.lm_head)
        drafts = logits.argmax(-1)
        drafts = (drafts if vocab is None else vocab[drafts]).to(torch.int32)
        conf = _top_prob(logits) if self.track_conf else None
        for i, req in enumerate(batch.reqs):
            if spec_mode(req) == "sampled":
                # sampled verify needs the draft drawn from the MTP's own distribution, and that distribution
                q, qid = sparse_probs(logits[i : i + 1], *_params(req, logits.device))
                qid = qid if vocab is None else vocab[qid]
                draft, qd = sample_sparse(q, qid, torch.rand(1, device=logits.device))
                drafts[i] = draft[0].to(torch.int32)
                self.pending_q[req.uid] = (q[0], qid[0], qd[0])
                if conf is not None:
                    conf[i] = q[0, 0]
            else:
                self.pending_q.pop(req.uid, None)
        if conf is not None:
            conf_host = torch.empty(conf.shape, dtype=conf.dtype, pin_memory=True)
            conf_host.copy_(conf, non_blocking=True)
            ready = torch.cuda.Event()
            ready.record()
        end.record()
        if not batch.is_prefill:
            self.events.append((start, end))
        for i, req in enumerate(batch.reqs):
            previous = self.pending.pop(req.uid, None)
            if batch.is_prefill:
                # uids can repeat across requests: nothing drafted for an earlier request carries over
                previous = None
                self._forget(req.uid)
            if previous is not None:
                self.hits.append(previous.view(-1)[0] == next_tokens[i])
            self.pending[req.uid] = drafts[i]
            if conf is not None:
                self.pending_conf[req.uid] = (conf_host[i : i + 1], ready)
            self.drafts.setdefault(req.uid, []).append(drafts[i])
        self.steps += 1
        if self.report and self.steps % 64 == 0:
            self.write_report()

    def _forget(self, uid: int) -> None:
        """Drop per-request speculation state (a new request may reuse ``uid``)."""

    def summary(self) -> dict:
        torch.cuda.synchronize()
        hits = torch.stack(self.hits).float() if self.hits else torch.zeros(0)
        times = [s.elapsed_time(e) for s, e in self.events[8:]]
        data = dict(
            label="measured in-engine (shadow, depth 1)",
            drafts_scored=int(hits.numel()),
            acceptance=float(hits.mean()) if hits.numel() else None,
            acceptance_by_64=[float(c.mean()) for c in hits.split(64)] if hits.numel() else [],
            draft_ms_mean=sum(times) / len(times) if times else None,
            draft_ms_note="stream time from the shifted ids to the draft argmax, eager launches included",
            decode_steps_timed=len(times),
        )
        return data

    def write_report(self) -> None:
        if self.report:
            with open(self.report, "w", encoding="utf-8") as fh:
                json.dump(self.summary(), fh, indent=1)


class MTPSpec(MTPShadow):
    """MTP speculative decode with up to ``--draft-max`` drafts per step, one running request.

    One verify step runs the rows ``[t[p], d_1 .. d_n]`` at ``p .. p+n`` through the decode path
    (``Qwen4ExpModel.forward_verify``), so each row is bit-identical to a decode step at its position. Greedy accepts
    the longest prefix of drafts that equal the target's argmax; sampled accepts each draft with probability
    min(1, p(d) / q(d)) in order and draws the first rejected position from max(0, p - q) renormalized (or the bonus
    row from its own p), so emitted tokens equal plain greedy decode, or follow the target distribution exactly.
    The step emits its first token now and holds the other accepted ones for the next decode calls, which return them
    without a forward. States roll back to the last accepted row: the GDN recurrent state from its per-row copy, the
    window states (GDN conv, PLE conv, n-gram context) from a snapshot plus the rows' inputs; KV, index and MTP rows
    past it are rewritten by later forwards. The MTP then drafts the next step: draft 1 from the last accepted row,
    each further draft chained through the MTP's own output streams, ``--draft-max`` of them. The next step verifies
    the leading drafts whose draft probability reaches ``--draft-p-min`` (:func:`drafts_to_verify`). Each draft count
    is one CUDA graph per mode, captured on the dummy request. Ineligible steps (penalties, top_k above SPEC_TOPK,
    the last position of a KV page, too few confident drafts, no draft yet) run the normal decode and draft after it.
    """

    def __init__(self, model, spec: SpeculativeConfig, report: str | None) -> None:
        super().__init__(model, spec, report)
        self.enabled = True  # False: plain decode plus shadow drafts (a same-process reference)
        self.k = spec.draft_max  # drafts made per step
        self.p_min, self.draft_min = spec.draft_p_min, spec.draft_min
        self.track_conf = self.p_min > 0
        self.rows = self.k + 1
        self._gdn_states: torch.Tensor | None = None
        self._conv_inputs: torch.Tensor | None = None
        self.zero_index: torch.Tensor | None = None
        self.graphs: dict[tuple[bool, int], torch.cuda.CUDAGraph] = {}  # (sampled?, drafts verified) -> verify step
        self._static = None

    def reset(self) -> None:
        super().reset()
        self.inflight: dict[int, tuple] = {}  # req uid -> (accepted drafts on the host, event, emitted tokens, verify position)
        self.verify_steps = self.free_steps = self.fallback_steps = self.unconfident_steps = 0
        self.accepted: list[torch.Tensor] = []
        self.verified: list[int] = []  # drafts verified per verify step
        self.verify_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

    def _forget(self, uid: int) -> None:
        self.inflight.pop(uid, None)
        self.pending_conf.pop(uid, None)

    def _verify_buffers(self) -> None:
        if self._gdn_states is None:
            # sized for the most rows once: every captured graph keeps pointing at these buffers
            assert not torch.cuda.is_current_stream_capturing()
            pool = get_global_ctx().linear_state_pool
            rec, conv = pool.recurrent_states, pool.conv_states
            self._gdn_states = torch.empty((rec.shape[0], 1, self.rows, *rec.shape[2:]), dtype=rec.dtype, device=rec.device)
            self._conv_inputs = torch.empty((conv.shape[0], 1, conv.shape[2], self.rows), dtype=conv.dtype, device=conv.device)
            self.zero_index = torch.zeros(1, dtype=torch.int32, device=rec.device)

    def gdn_states(self, li: int, rows: int) -> torch.Tensor:
        """Per-row recurrent states of GDN layer ``li`` for this verify, ``[1, rows, HV, K, V]``."""
        assert rows <= self.rows
        self._verify_buffers()
        return self._gdn_states[li, :, :rows]

    def conv_inputs(self, li: int, rows: int) -> torch.Tensor:
        """GDN layer ``li``'s conv inputs of this verify's rows, ``[conv_dim, rows]``, for the conv window rollback."""
        assert rows <= self.rows
        self._verify_buffers()
        return self._conv_inputs[li, 0, :, :rows]

    @staticmethod
    def _mode(batch: Batch) -> str | None:
        if not batch.is_decode or batch.size != 1 or batch.mm_gather_plan:
            return None
        return spec_mode(batch.reqs[0])

    # ----- static step buffers ----------------------------------------------------------------------------------
    def _row_batch(self, req, ids, positions, out_loc, block_table, kvlen, table_idx):
        """A one-row decode batch whose attention addressing lives in the given static buffers."""
        from kernel_inference.core import Batch as _Batch

        st, ctx = self._static, get_global_ctx()
        proxy = copy.copy(req)
        proxy.cached_len, proxy.device_len = 0, 1
        row_batch = _Batch(reqs=[proxy], phase="decode")
        row_batch.padded_reqs = row_batch.reqs
        row_batch.input_ids, row_batch.positions, row_batch.out_loc = ids, positions, out_loc
        ctx.attn_backend.prepare_metadata(row_batch)
        md = row_batch.attn_metadata
        md.block_table, md.seq_lens, md.ring_slots = block_table, kvlen, table_idx
        md.token_to_req, md.cu_seqlens = st.token_to_req, st.row_cu
        return row_batch

    def _build(self, req, device: torch.device) -> None:
        """Static inputs, outputs and per-row metadata of one verify step, and the batches that read them."""
        from types import SimpleNamespace

        from kernel_inference.attention.linear import FLAMetadata
        from kernel_inference.core import Batch as _Batch

        ctx = get_global_ctx()
        rows, k = self.rows, self.k
        pages = -(-ctx.page_table.shape[1] // ctx.page_size)
        i32 = dict(dtype=torch.int32, device=device)
        f32 = dict(dtype=torch.float32, device=device)
        st = SimpleNamespace(
            ids=torch.zeros(rows, **i32), positions=torch.zeros(rows, **i32), out_loc=torch.zeros(rows, **i32),
            slot=torch.zeros(1, **i32), block_table=torch.zeros((rows, 1, pages), **i32),
            kvlen=torch.zeros((rows, 1), **i32), table_idx=torch.zeros((rows, 1), **i32),
            token_to_req=torch.zeros(1, **i32), row_cu=torch.tensor([0, 1], **i32),
            tokens=torch.zeros(rows, **i32), accepted=torch.zeros((), **i32), drafts=torch.zeros(k, **i32),
            conf=torch.ones(k, **f32),
            # host side of one H2D: positions, slot, per-row table_idx, per-row kv lengths
            host=torch.zeros(3 * rows + 1, dtype=torch.int32, pin_memory=True),
            # sampled verify: the request's sampling parameters and the drafts' distributions
            temp=torch.ones(1, **f32), top_k=torch.full((1,), 20, **i32), top_p=torch.ones(1, **f32),
            q_probs=torch.full((k, SPEC_TOPK), 1.0 / SPEC_TOPK, **f32),
            q_ids=torch.arange(SPEC_TOPK, dtype=torch.int64, device=device).repeat(k, 1),
            q_d=torch.full((k,), 1.0 / SPEC_TOPK, **f32),
            params_host=torch.zeros(3, dtype=torch.float32, pin_memory=True),
            # one chained draft step: its token, position, KV slot and kv length, set inside the graph
            chain_ids=torch.zeros(1, **i32), chain_pos=torch.zeros(1, **i32), chain_out_loc=torch.zeros(1, **i32),
            chain_kvlen=torch.zeros(1, **i32),
            # the request's KV slot per position; past its last allocated page, the dummy page (scratch KV for rows
            # that are never accepted and for chained drafts) -- and the drafts that may be accepted this step
            slot_row=torch.zeros(ctx.page_table.shape[1], **i32), max_accept=torch.zeros((), **i32),
            page_offsets=torch.arange(ctx.page_table.shape[1], **i32) % ctx.page_size,
        )
        st.host_dev = torch.zeros(3 * rows + 1, **i32)
        self._static = st
        self.all_row_batches = [
            self._row_batch(req, st.ids[r : r + 1], st.positions[r : r + 1], st.out_loc[r : r + 1], st.block_table[r],
                            st.kvlen[r], st.table_idx[r])
            for r in range(rows)
        ]
        st.chain = self._row_batch(req, st.chain_ids, st.chain_pos, st.chain_out_loc, st.block_table[0],
                                   st.chain_kvlen, st.table_idx[0])
        st.verify = {}  # drafts verified -> the verify batch over the first n + 1 rows
        for n in range(1, k + 1):
            verify = _Batch(reqs=[req], phase="decode")
            verify.padded_reqs = verify.reqs
            verify.input_ids, verify.positions, verify.out_loc = st.ids[: n + 1], st.positions[: n + 1], st.out_loc[: n + 1]
            verify.fla_metadata = FLAMetadata(cu_seqlens=torch.tensor([0, n + 1], **i32), cache_indices=st.slot,
                                              has_initial_state=torch.ones(1, dtype=torch.bool, device=device))
            verify.attn_metadata = self.all_row_batches[0].attn_metadata
            verify.spec_verify = self
            st.verify[n] = verify

    def _stage(self, token: torch.Tensor, drafts: torch.Tensor, req, p: int, slot: int, sampled: bool, n: int) -> None:
        """This step's inputs into the static buffers: ids, positions, KV slots, per-row attention addressing and,
        for a sampled request, its sampling parameters and the drafts' distributions. ``n`` drafts are verified."""
        ctx = get_global_ctx()
        st, rows = self._static, self.rows
        if sampled:
            sp = req.sampling_params
            st.params_host[0], st.params_host[1], st.params_host[2] = max(sp.temperature, 1e-6), sp.top_k, min(max(sp.top_p, 1e-6), 1.0)
            params = st.params_host.to(st.temp.device, non_blocking=True)
            st.temp.copy_(params[:1])
            st.top_k.copy_(params[1:2].to(torch.int32))
            st.top_p.copy_(params[2:3])
            q_probs, q_ids, q_d = self.pending_q[req.uid]
            st.q_probs.copy_(q_probs)
            st.q_ids.copy_(q_ids)
            st.q_d.copy_(q_d)
        st.ids[:1].copy_(token.view(1))
        st.ids[1:].copy_(drafts)
        host = st.host
        host[:rows] = torch.arange(p, p + rows, dtype=torch.int32)
        host[rows] = slot
        host[rows + 1 : 2 * rows + 1] = req.table_idx
        host[2 * rows + 1 :] = torch.arange(p + 1, p + rows + 1, dtype=torch.int32)
        st.host_dev.copy_(host, non_blocking=True)
        st.positions.copy_(st.host_dev[:rows])
        st.slot.copy_(st.host_dev[rows : rows + 1])
        st.table_idx.copy_(st.host_dev[rows + 1 : 2 * rows + 1].view(rows, 1))
        st.kvlen.copy_(st.host_dev[2 * rows + 1 :].view(rows, 1))
        page_end = (p // ctx.page_size + 1) * ctx.page_size  # pages from here on are not allocated yet
        st.slot_row.copy_(ctx.page_table[req.table_idx])
        st.slot_row[page_end:].copy_(st.page_offsets[page_end:] + self.dummy_base)
        st.max_accept.fill_(min(n, page_end - p - 1))
        st.out_loc.copy_(st.slot_row[p : p + rows])
        st.block_table.copy_((st.slot_row[:: ctx.page_size] // ctx.page_size).expand(rows, 1, -1))
        table = getattr(self.model, "_ple_table", None)
        if table is not None and hasattr(table, "fill"):
            # disk PLE rows stage from host tokens: the two context ids before p, then the verify rows
            ids = [int(token)] + [int(d) for d in drafts[:n].tolist()]
            table.fill([torch.tensor([*table._ple_context(req.input_ids, p), *ids], dtype=torch.int64)],
                       graph=bool(self.graphs))

    def _draft(self, mixed: torch.Tensor, sampled: bool, params) -> tuple[torch.Tensor, tuple | None, torch.Tensor]:
        """One draft from the MTP's mixed output row ``[1, H]``: the token, for sampled its distribution, and the
        draft distribution's top probability."""
        model = self.model
        logits, vocab = model.mtp.draft_logits(mixed, model.lm_head)
        if not sampled:
            draft = logits.argmax(-1)
            return (draft if vocab is None else vocab[draft]).to(torch.int32)[0], None, _top_prob(logits)[0]
        q, qid = sparse_probs(logits, *params)
        qid = qid if vocab is None else vocab[qid]
        drawn, qd = sample_sparse(q, qid, torch.rand(1, device=q.device))
        return drawn[0].to(torch.int32), (q[0], qid[0], qd[0]), q[0, 0]

    def _body(self, sampled: bool, n: int) -> None:
        """One verify step of ``n`` drafts on the static buffers: snapshot, verify, accept, commit, next drafts."""
        from kernel_inference.kernel.triton.decode_gemv import gemv_rows_mode

        from .ple import PLEMetadata

        ctx = get_global_ctx()
        st, model = self._static, self.model
        rows, verify = n + 1, st.verify[n]
        ids = st.ids[:rows]
        self.row_batches = self.all_row_batches[:rows]  # read by the attention layers while the step is traced
        pool = ctx.linear_state_pool
        slot = st.slot.long()
        windows = [pool.conv_states, *pool.slot_states.values()]
        inputs = [None] * len(windows)
        if rows > pool.conv_states.shape[-1]:
            self._verify_buffers()
            inputs[0] = self._conv_inputs[..., :rows]  # written by the GDN layers (gdn.py, spec_verify)
        if pool.has_slot_state("ple_ngram_ctx"):
            # the n-gram context window is shorter than the rows: its inputs are the verify tokens themselves
            inputs[1 + list(pool.slot_states).index("ple_ngram_ctx")] = ids
        saved = [w.index_select(1, slot) for w in windows]
        if pool.has_slot_state("ple_ngram_ctx"):
            # the n-gram windows hash every row at once (integer, order-free); the float math then runs per row
            self.ple_meta = PLEMetadata(input_ids=ids, cu_seqlens=verify.fla_metadata.cu_seqlens, seq_lens=(rows,),
                                        ngram_context=pool.slot_state("ple_ngram_ctx").index_select(0, slot).long(),
                                        state_slots=slot, fresh_slots=None, is_decode=False)
            self.ple_row_meta = [PLEMetadata(input_ids=ids[r : r + 1], cu_seqlens=None, seq_lens=(1,), ngram_context=None,
                                             state_slots=slot, fresh_slots=None, is_decode=True) for r in range(rows)]
        with ctx.forward_batch(verify):
            logits = model.forward()  # row r predicts t[p+r+1]
            drafts_in = ids[1:].long()
            params = None
            if not sampled:
                final = logits.argmax(-1)
                match = final[:n] == drafts_in
            else:
                params = (st.temp.expand(rows), st.top_k.expand(rows), st.top_p.expand(rows))
                p, pid = sparse_probs(logits, *params)
                u = torch.rand(2 * n + rows, device=logits.device)
                match = u[:n] * st.q_d[:n] < (p[:n] * (pid[:n] == drafts_in[:, None])).sum(1)
                q_on_p = ((pid[:n, :, None] == st.q_ids[:n, None, :]) * st.q_probs[:n, None, :]).sum(2)
                residual = (p[:n] - q_on_p).clamp_min(0.0)
                mass = residual.sum(1, keepdim=True)
                residual = torch.where(mass > 0, residual / mass.clamp_min(1e-30), p[:n])
                rejected, _ = sample_sparse(residual, pid[:n], u[n : 2 * n])
                plain, _ = sample_sparse(p, pid, u[2 * n :])
            natural = match.int().cumprod(0).sum().to(torch.int32)  # leading drafts accepted
            # rows past the last allocated KV page are never accepted (their KV went to the dummy page)
            accepted = torch.minimum(natural, st.max_accept)
            if sampled:
                # the emitting row draws its residual only when the check rejected its draft below the cap; where the
                # cap stops the check (or every draft passed: the bonus row) it draws from the target itself
                use_target = natural >= st.max_accept
                final = torch.where(use_target, plain, torch.cat([rejected, plain[n:]]))
            consumed = accepted + 1
            row_index = torch.arange(rows, device=logits.device)
            # rows before the last accepted one emit their drafts; the last emits the target's (or the residual) token
            tokens = torch.where(row_index < accepted, torch.cat([drafts_in, drafts_in[:1]]),
                                 final.index_select(0, accepted.long().view(1))).to(torch.int32)
            # keep the states after the first ``consumed`` rows
            # one pass over the ~113 MB of fp32 GDN state, not a gather to a temporary and a scatter back
            copy_state_row(pool.recurrent_states, st.slot, self._gdn_states[:, 0, :rows], consumed)
            for window, old, given in zip(windows, saved, inputs):
                # window states hold their last L inputs: after c rows they are [old | the rows' inputs][c : c + L]
                length = old.shape[-1]
                if given is None:
                    assert length >= rows, "a window state shorter than the verify rows needs its inputs"
                    given = window.index_select(1, slot)[..., length - rows :]
                else:
                    given = given.view(*old.shape[:-1], rows).to(old.dtype)
                full = torch.cat([old, given], dim=-1)
                window.index_copy_(1, slot, full.index_select(-1, consumed.long().view(1) + torch.arange(length, device=full.device)))
            # the MTP drafts from the last accepted row (t[p+c], R[p+c-1]), then chains through its own output streams
            with gemv_rows_mode():
                streams, mixed = model.mtp.forward(model.model.embed_tokens.forward(tokens),
                                                   model.model.mtp_streams(verify), verify)
            pick = accepted.long().view(1)
            streams, mixed = streams.index_select(0, pick), mixed.index_select(0, pick)
            draft_params = None if params is None else tuple(t[:1] for t in params)
            for j in range(self.k):
                if j:
                    position = st.positions[0] + accepted + j  # the chained draft's MTP position
                    st.chain_ids.copy_(draft.view(1))
                    st.chain_pos.copy_(position.view(1))
                    st.chain_kvlen.copy_((position + 1).view(1))
                    st.chain_out_loc.copy_(st.slot_row.index_select(0, position.long()))
                    streams, mixed = model.mtp.forward(model.model.embed_tokens.forward(st.chain_ids), streams, st.chain)
                draft, q, conf = self._draft(mixed, sampled, draft_params)
                st.drafts[j : j + 1].copy_(draft.view(1))
                st.conf[j : j + 1].copy_(conf.view(1))
                if q is not None:
                    st.q_probs[j].copy_(q[0])
                    st.q_ids[j].copy_(q[1])
                    st.q_d[j].copy_(q[2])
        st.tokens[:rows].copy_(tokens)
        st.accepted.copy_(accepted)

    def _counts(self) -> range:
        """Draft counts a step may verify: all of them, or (with --draft-p-min) any from 1 up."""
        return range(self.k, 0, -1) if self.p_min > 0 else range(self.k, self.k - 1, -1)

    def capture(self, engine) -> None:
        """Capture the greedy and the sampled verify step of every draft count as CUDA graphs on the dummy request
        (engine init, after the decode graphs)."""
        dummy = engine.dummy_req
        self.dummy_base = int(get_global_ctx().page_table[dummy.table_idx, 0])  # first slot of the reserved dummy page
        if os.environ.get("FREETOKEN_QWEN_MTP_GRAPH", "1") == "0" or engine.graph_runner.max_graph_bs == 0:
            return
        slot = dummy.linear_slot_idx if dummy.linear_slot_idx is not None else dummy.table_idx
        self._build(dummy, engine.device)
        pool = None
        with torch.cuda.stream(engine.stream):
            for sampled in (False, True):
                for n in self._counts():
                    self._stage_dummy(dummy, slot)
                    self._body(sampled, n)  # warm up: allocates the static intermediates outside the capture
                    torch.cuda.synchronize(engine.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool, stream=engine.stream):
                        self._body(sampled, n)
                    pool = graph.pool()
                    self.graphs[sampled, n] = graph
        torch.cuda.synchronize(engine.device)
        if engine.moe_offload_cache is not None:
            engine.moe_offload_cache.reset()

    def _stage_dummy(self, dummy, slot: int) -> None:
        st, rows = self._static, self.rows
        ctx = get_global_ctx()
        st.ids.zero_()
        st.positions.copy_(torch.arange(rows, dtype=torch.int32))
        st.slot.fill_(slot)
        st.table_idx.fill_(dummy.table_idx)
        st.kvlen.copy_(torch.arange(1, rows + 1, dtype=torch.int32).view(rows, 1))
        st.out_loc.copy_(ctx.page_table[dummy.table_idx, :rows])
        st.block_table.copy_((ctx.page_table[dummy.table_idx, :: ctx.page_size] // ctx.page_size).expand(rows, 1, -1))
        st.max_accept.fill_(self.k)

    def _pad(self, uid: int, sampled: bool) -> torch.Tensor:
        """The request's ``k`` drafts; a shadow step drafts one, so the rest repeat it with a one-hot q (exact
        speculative sampling with a deterministic draft) and are mostly rejected."""
        drafts = self.pending[uid].view(-1).to(torch.int32)
        short = self.k - drafts.numel()
        if short <= 0:
            return drafts
        filler = drafts[-1:].expand(short)
        if sampled:
            q_probs, q_ids, q_d = self.pending_q[uid]
            one_hot = torch.zeros((short, SPEC_TOPK), dtype=q_probs.dtype, device=q_probs.device)
            one_hot[:, 0] = 1.0
            ids = torch.zeros((short, SPEC_TOPK), dtype=q_ids.dtype, device=q_ids.device)
            ids[:, 0] = filler.long()
            self.pending_q[uid] = (torch.cat([q_probs.view(-1, SPEC_TOPK), one_hot]), torch.cat([q_ids.view(-1, SPEC_TOPK), ids]),
                                   torch.cat([q_d.view(-1), torch.ones(short, dtype=q_d.dtype, device=q_d.device)]))
        return torch.cat([drafts, filler])

    def _verify_count(self, uid: int) -> int:
        """How many of the request's drafts to verify this step (0: decode plainly)."""
        if not self.track_conf:
            return self.k
        conf, ready = self.pending_conf.get(uid, (None, None))
        if conf is None:
            return 0
        ready.synchronize()  # already done: the step that drafted them has been read back
        return drafts_to_verify(conf.tolist(), self.p_min, self.draft_min)

    @torch.inference_mode()
    def try_step(self, batch: Batch) -> torch.Tensor | None:
        """This decode step's token ``[1]`` (and the request advanced), or None to run the normal decode."""
        mode = self._mode(batch) if self.enabled else None
        if mode is None:
            return None
        sampled = mode == "sampled"
        req = batch.reqs[0]
        p = req.device_len - 1
        held = self.inflight.get(req.uid)
        if held is not None:
            accepted, event, tokens, verified_at = held
            event.synchronize()
            # held tokens belong to the steps right after their verify, and only to that request's run
            offset, count = p - verified_at, int(accepted)
            if offset >= count:
                self.inflight.pop(req.uid)
            if 1 <= offset <= count:
                req.complete_one()
                self.free_steps += 1
                return tokens[offset : offset + 1]
        ctx = get_global_ctx()
        # the last position of a page leaves no draft to accept (a plain decode step is cheaper there); chained drafts
        # must stay inside the page table
        if (req.uid not in self.pending or (sampled and req.uid not in self.pending_q)
                or p % ctx.page_size == ctx.page_size - 1 or p + 2 * self.k > ctx.page_table.shape[1]):
            self.fallback_steps += 1
            return None
        n = self._verify_count(req.uid)
        if n == 0:
            self.unconfident_steps += 1
            return None
        drafts = self._pad(req.uid, sampled)
        if self._static is None:
            self._build(req, drafts.device)
        slot = req.linear_slot_idx if req.linear_slot_idx is not None else req.table_idx
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        self._stage(batch.input_ids[:1], drafts, req, p, slot, sampled, n)
        graph = self.graphs.get((sampled, n))
        if graph is not None:
            graph.replay()
            table = getattr(self.model, "_ple_table", None)
            if table is not None and hasattr(table, "_graph_consumed"):
                table._graph_consumed.record(torch.cuda.current_stream())
        else:
            self._body(sampled, n)
        end.record()
        st = self._static
        tokens, accepted = st.tokens.clone(), st.accepted.clone()
        self.pending[req.uid] = st.drafts.clone()
        if sampled:
            self.pending_q[req.uid] = (st.q_probs.clone(), st.q_ids.clone(), st.q_d.clone())
        accepted_host = torch.empty((), dtype=torch.int32, pin_memory=True)
        accepted_host.copy_(accepted, non_blocking=True)
        if self.track_conf:
            conf_host = torch.empty(self.k, dtype=torch.float32, pin_memory=True)
            conf_host.copy_(st.conf, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        if self.track_conf:
            self.pending_conf[req.uid] = (conf_host, event)
        self.inflight[req.uid] = (accepted_host, event, tokens, p)
        self.accepted.append(accepted)
        self.verified.append(n)
        self.verify_events.append((start, end))
        self.verify_steps += 1
        req.complete_one()
        if self.report and self.verify_steps % 64 == 0:
            self.write_report()
        return tokens[:1]

    def summary(self) -> dict:
        data = super().summary()
        acc = torch.stack(self.accepted).float() if self.accepted else torch.zeros(0)
        times = [s.elapsed_time(e) for s, e in self.verify_events[4:]]
        data.update(
            label=f"measured in-engine (spec, up to {self.k} draft(s), p_min {self.p_min}, draft_min {self.draft_min})",
            verify_steps=self.verify_steps, free_steps=self.free_steps, fallback_steps=self.fallback_steps,
            unconfident_steps=self.unconfident_steps,
            verify_steps_by_drafts={n: self.verified.count(n) for n in range(1, self.k + 1)},
            spec_acceptance=float(acc.sum()) / sum(self.verified) if acc.numel() else None,
            tokens_per_verify=1 + float(acc.mean()) if acc.numel() else None,
            verify_ms_mean=sum(times) / len(times) if times else None,
            verify_ms_note="stream time of one verify step (staging, verify, rollback, MTP drafts)",
            verify_graph=bool(self.graphs),
        )
        return data


__all__ = ["MTPShadow", "MTPSpec", "Qwen4ExpMTP", "Qwen4ExpMTPLayer", "Qwen4ExpMTPMoE", "draft_token_order", "drafts_to_verify"]
