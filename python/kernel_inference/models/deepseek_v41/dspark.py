"""DeepSeek-V4.1 DSpark draft head (checkpoint ``mtp.*``; reference ``DSparkBlock`` / ``Transformer.forward_spec``).

The stages draft a block of ``dspark_block_size`` tokens at once::

    main_x = main_norm(main_proj(cat_l mean_hc(h_l)))        # l in dspark_target_layer_ids, h_l the streams entering
                                                             # layer l (the target's hidden state, one row per position)
    block  = [t, noise, noise, ...] at positions p+1 ..     # t the target's token at p+1
    each stage: a DSV4.1 block (single-pass mHC, MoE of dspark_n_routed_experts) whose window-only attention reads
                KV computed from main_x (a ring of window_size target positions) and the whole block's own KV
    logits = head(norm(hc_pre(streams)));  draft i = argmax(logits[i] + markov(draft i-1))   # draft 0 chains from t
    confidence[i] = proj([hc_pre(streams)[i] | markov_embed(draft i-1)])

Every stage's attention holds its window and block KV in one packed fp8 pool (the reference's fp8 round trip), so the
backbone's paged sparse-attention kernel serves it. The draft only proposes tokens: the target verifies each one, so
nothing here has to match the target bit for bit.
"""

from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING, Iterator

import torch
import torch.nn.functional as F
from kernel_inference.kernel.triton.dsv41.pack import pack_rows
from kernel_inference.kernel.triton.dsv41.sparse_attn import BLOCK_T, sparse_attn_packed
from kernel_inference.kvcache.dsv4.v41_cost_model import WIN_FMT
from kernel_inference.layers import BaseOP, LinearReplicated, OPList, RMSNorm
from kernel_inference.layers.mhc import mhc_mix_input
from kernel_inference.layers.moe import MoELayer

from .args import DeepseekV41Args, LayerRole, Mode
from .attention import DSV41Attention
from .model import Block, Streams
from .moe import Router, SharedExpert
from .rope import apply_rotary_emb

if TYPE_CHECKING:
    from kernel_inference.models.config import ModelConfig


class _Weight(BaseOP):
    """A bare ``weight`` holder, so checkpoint names such as ``markov_head.embed.weight`` map one to one."""

    def __init__(self, *shape: int, dtype: torch.dtype) -> None:
        self.weight = torch.empty(*shape, dtype=dtype)


class _MarkovHead(BaseOP):
    """Low-rank bigram bias: ``head(embed(previous token))`` over the vocabulary (fp32 head, as the reference)."""

    def __init__(self, args: DeepseekV41Args) -> None:
        self.embed = _Weight(args.vocab_size, args.dspark_markov_rank, dtype=torch.bfloat16)
        self.head = _Weight(args.vocab_size, args.dspark_markov_rank, dtype=torch.float32)


class _ConfidenceHead(BaseOP):
    def __init__(self, args: DeepseekV41Args) -> None:
        self.proj = _Weight(1, args.dim + args.dspark_markov_rank, dtype=torch.float32)


class DSparkAttention(DSV41Attention):
    """Window-only latent attention over KV from the target's ``main_x`` plus the draft block's own KV.

    Request ``r`` owns pool rows ``r * (window + block) ..``: a ring of ``window`` target positions (position ``q`` at
    ``q % window``) followed by the block's rows. Every block query reads the ring's filled rows and the whole block,
    like the reference's ``get_dspark_topk_idxs``."""

    def __init__(self, args: DeepseekV41Args, layer_id: int, *, quant_config=None, prefix: str = "") -> None:
        assert args.compress_ratios[layer_id] == 0, f"DSpark stage {layer_id} must be window-only"
        super().__init__(args, LayerRole(layer_id, 0, Mode.WINDOW, None, False, False), quant_config=quant_config, prefix=prefix)
        self.block = args.dspark_block_size
        self._rows = args.max_batch_size
        self._pool: torch.Tensor | None = None

    @property
    def rows_per_request(self) -> int:
        return self.window + self.block

    def bind(self, device: torch.device, tables: dict | None = None) -> None:
        super().bind(device, tables)
        if self._pool is None:
            self._pool = torch.zeros(self._rows * self.rows_per_request, WIN_FMT.row_bytes(self.head_dim), dtype=torch.uint8, device=device)

    def store_main(self, main_x: torch.Tensor, positions: torch.Tensor, table_idx) -> None:
        """The ring rows of the target positions ``positions [s]`` (int64) from ``main_x [s, dim]``; ``table_idx`` an int
        or a tensor (per row)."""
        kv = self._kv(main_x)
        apply_rotary_emb(kv[..., -self.rope_dim :], self.freqs.index_select(0, positions))
        pack_rows(kv, WIN_FMT, pool=self._pool, row_ids=table_idx * self.rows_per_request + positions % self.window)

    def forward_block(self, x: torch.Tensor, last: torch.Tensor, table_idx) -> torch.Tensor:
        """``x [block, dim]`` at positions ``last + 1 ..`` (``last`` a 0-d int64, the newest ring position)."""
        n, device = x.shape[0], x.device
        freqs = self.freqs.index_select(0, last + 1 + torch.arange(n, device=device))
        qr, q = self._q(x)
        apply_rotary_emb(q[..., -self.rope_dim :], freqs)
        kv = self._kv(x)
        apply_rotary_emb(kv[..., -self.rope_dim :], freqs)
        base = table_idx * self.rows_per_request
        block_rows = base + self.window + torch.arange(n, device=device)
        pack_rows(kv, WIN_FMT, pool=self._pool, row_ids=block_rows)
        ring = torch.arange(self.window, device=device)
        ring = torch.where(ring <= last, base + ring, -1)  # ring index j is filled once position j exists
        k = self.window + n
        pad = torch.full((-k % BLOCK_T,), -1, dtype=torch.int64, device=device)
        idx = torch.cat([ring, block_rows, pad]).to(torch.int32)
        topk = idx.view(1, 1, -1).expand(1, n, -1).contiguous()
        o = sparse_attn_packed(q.unsqueeze(0), self._pool, WIN_FMT, self._pool, WIN_FMT, self.attn_sink, topk, topk.shape[-1], self.softmax_scale)[0]
        apply_rotary_emb(o[..., -self.rope_dim :], freqs, inverse=True)
        return self._wo(o)


class DSparkMoE(BaseOP):
    """The stage's MoE: its own router (``dspark_n_routed_experts``, top ``dspark_n_activated_experts``), the shared
    expert, and resident ds_fp4 routed experts (boxed so the engine's MoE walk never treats them as backbone layers)."""

    def __init__(self, config: ModelConfig, *, prefix: str) -> None:
        args: DeepseekV41Args = config.dsv41_args
        n = args.dspark_n_routed_experts or args.n_routed_experts
        k = args.dspark_n_activated_experts or args.n_activated_experts
        self.gate = Router(args, num_experts=n, topk=k)
        self.shared_experts = SharedExpert(args, quant_config=config.quant, prefix=f"{prefix}.shared_experts")
        self._box = {"experts": MoELayer(
            num_experts=n, top_k=k, hidden_size=args.dim, intermediate_size=args.moe_inter_dim, renormalize=args.norm_topk_prob,
            activation="swiglu_clamp", limit=args.swiglu_limit, layer_id=0, quant_config=config.quant, prefix=f"{prefix}.experts",
        )}

    @property
    def experts(self) -> MoELayer:
        return self._box["experts"]

    def forward(self, x: torch.Tensor, *, image_mask: torch.Tensor | None = None) -> torch.Tensor:
        weights, indices = self.gate.forward(x)  # drafts are text: no image routing bias
        shared = self.shared_experts.forward(x)  # before the routed experts, which may overwrite x
        experts = self.experts
        method = experts.quant_method
        # a draft block is a handful of rows: the decode kernel, whatever phase the engine's batch is in
        return method.apply(x, weights, indices, method.resident_view(experts), layer=experts, is_prefill=False) + shared


class DSparkStage(Block):
    """One DSpark stage: a DSV4.1 block with DSpark attention and MoE. Stage 0 also owns ``main_proj`` /
    ``main_norm``; the last stage the final norm and the Markov and confidence heads."""

    def __init__(self, config: ModelConfig, stage: int, *, prefix: str) -> None:
        args: DeepseekV41Args = config.dsv41_args
        hc, dim = args.hc_mult, args.dim
        mix = (2 + hc) * hc
        self.layer_id = args.n_layers + stage
        self.norm_eps, self.hc_eps, self.sinkhorn = args.norm_eps, args.hc_eps, args.hc_sinkhorn_iters
        self.attn = DSparkAttention(args, self.layer_id, quant_config=config.quant, prefix=f"{prefix}.attn")
        self.ffn = DSparkMoE(config, prefix=f"{prefix}.ffn")
        self.attn_norm = RMSNorm(dim, args.norm_eps)
        self.ffn_norm = RMSNorm(dim, args.norm_eps)
        self.engram = None
        self.hc_attn_fn = torch.empty(mix, hc * dim, dtype=torch.float32)
        self.hc_ffn_fn = torch.empty(mix, hc * dim, dtype=torch.float32)
        self.hc_attn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_ffn_base = torch.empty(mix, dtype=torch.float32)
        self.hc_attn_scale = torch.empty(3, dtype=torch.float32)
        self.hc_ffn_scale = torch.empty(3, dtype=torch.float32)
        if stage == 0:
            self.main_proj = LinearReplicated(dim * len(args.dspark_target_layer_ids), dim, has_bias=False,
                                              quant_config=config.quant, prefix=f"{prefix}.main_proj")
            self.main_norm = RMSNorm(dim, args.norm_eps)
        if stage == args.n_mtp_layers - 1:
            self.norm = RMSNorm(dim, args.norm_eps)
            self.markov_head = _MarkovHead(args)
            self.confidence_head = _ConfidenceHead(args)

    def forward(self, s: Streams, last: torch.Tensor, table_idx) -> Streams:
        residual, post, comb, pre_next, x = self.attn_input(s)
        return self.ffn_step(self.attn.forward_block(x, last, table_idx), residual, post, comb, pre_next)


class DSparkHead(OPList):
    """The ``mtp.*`` stages (state-dict names ``mtp.{stage}.*``, as in the checkpoint)."""

    def __init__(self, config: ModelConfig) -> None:
        args: DeepseekV41Args = config.dsv41_args
        super().__init__([DSparkStage(config, s, prefix=f"mtp.{s}") for s in range(args.n_mtp_layers)])
        self.block_size = args.dspark_block_size
        self.noise_token_id = args.dspark_noise_token_id
        self.hc_mult = args.hc_mult
        self.window = args.window_size

    def bind(self, device: torch.device, tables: dict | None = None) -> None:
        for stage in self.op_list:
            stage.attn.bind(device, tables)

    def load_experts(self, model_path: str, device: torch.device, dummy: bool = False) -> int:
        """Pack every stage's ds_fp4 experts into device banks; returns their bytes."""
        from kernel_inference.moe.expert_banks import build_expert_banks

        total = 0
        for s, stage in enumerate(self.op_list):
            layer = stage.ffn.experts
            pieces = () if dummy else iter_dspark_expert_pieces(model_path, s, layer.num_experts)
            banks = build_expert_banks(layer.quant_method, 1, pieces, device=device, dummy=dummy, resident=True)
            layer._expert_banks = {role: per_layer[0] for role, per_layer in banks.sources.items()}
            layer._expert_alphas = None
            layer.finalize()
            total += sum(t.numel() * t.element_size() for t in layer._expert_banks.values())
        return total

    def main_x(self, main_hidden: torch.Tensor) -> torch.Tensor:
        first = self.op_list[0]
        return first.main_norm.forward(first.main_proj.forward(main_hidden))

    @torch.inference_mode()
    def seed(self, main_hidden: torch.Tensor, positions: torch.Tensor, table_idx) -> None:
        """Fill the stages' rings from the target rows ``main_hidden [s, |targets| * dim]`` at ``positions [s]`` (int64);
        ``table_idx`` an int or a per-row tensor (a row aimed at a scratch row is dropped)."""
        main_x = self.main_x(main_hidden)
        for stage in self.op_list:
            stage.attn.store_main(main_x, positions, table_idx)

    @torch.inference_mode()
    def draft(self, token: torch.Tensor, main_hidden: torch.Tensor, positions: torch.Tensor, table_idx, embed,
              head) -> tuple[torch.Tensor, torch.Tensor]:
        """Draft the tokens after ``token`` (the target's token at ``positions[-1] + 1``), given the target rows new since
        the last draft (``main_hidden [s, ...]`` at ``positions [s]``). Returns ``(drafts [block] int64, confidence
        [block] fp32)``: draft ``i`` is the token at ``positions[-1] + 2 + i``."""
        self.seed(main_hidden, positions, table_idx)
        return self.block(token, positions[-1], table_idx, embed, head)

    @torch.inference_mode()
    def block(self, token: torch.Tensor, last: torch.Tensor, table_idx, embed, head) -> tuple[torch.Tensor, torch.Tensor]:
        """:meth:`draft` on rings already holding position ``last`` (0-d int64): the block after ``token`` (at
        ``last + 1``). Graph safe: no host reads."""
        device = token.device
        ids = torch.full((self.block_size,), self.noise_token_id, dtype=torch.int64, device=device)
        ids[:1] = token.view(1)
        h = embed.forward(ids)
        pre = torch.zeros(self.block_size, self.hc_mult, dtype=torch.float32, device=device)
        pre[:, 0] = 1.0
        s = Streams(None, h.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous(), None, None, pre)
        for stage in self.op_list:
            s = stage.forward(s, last, table_idx)
        tail = self.op_list[-1]
        x = mhc_mix_input(s.materialize(), s.pre)
        logits = head.quant_method.apply(head, tail.norm.forward(x)).float()
        markov = tail.markov_head
        prev = token.view(1).long()
        drafts, embeds = [], []
        for i in range(self.block_size):
            e = markov.embed.weight.index_select(0, prev)
            prev = (logits[i : i + 1] + F.linear(e.float(), markov.head.weight)).argmax(-1)
            drafts.append(prev)
            embeds.append(e)
        conf = F.linear(torch.cat([x, torch.cat(embeds)], dim=-1).float(), tail.confidence_head.proj.weight).view(-1)
        return torch.cat(drafts), conf


class DSparkShadow:
    """--spec-type mtp-shadow: drafts a DSpark block after every decode step beside normal decode (one running
    request) and scores each block against the tokens that follow; FREETOKEN_DSPARK_REPORT names the JSON report.
    Nothing it computes reaches the outputs: it writes only the DSpark rings."""

    def __init__(self, model, report: str | None) -> None:
        self.model = model
        self.report = report
        self.block = model.mtp.block_size
        self.reset()

    def reset(self) -> None:
        # one run per request: its decode steps' sampled tokens (device) and its blocks (token index it follows,
        # drafts, confidence); uids can repeat, so a prefill after decode steps starts a new run
        self.runs: list[tuple[list[torch.Tensor], list[tuple[int, torch.Tensor, torch.Tensor]]]] = []
        self.active: dict[int, int] = {}
        self.events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self.steps = 0

    def _run(self, uid: int, fresh: bool):
        i = self.active.get(uid)
        if i is None or (fresh and self.runs[i][0]):
            self.runs.append(([], []))
            i = self.active[uid] = len(self.runs) - 1
        return self.runs[i]

    @torch.inference_mode()
    def step(self, batch, next_tokens: torch.Tensor) -> None:
        if batch.size != 1 or batch.mm_gather_plan:
            return
        model, req = self.model, batch.reqs[0]
        head, tf = model.mtp, model.model
        if batch.is_prefill:
            self._run(req.uid, fresh=True)
            self._seed_prefill(req)
            return
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        drafts, conf = head.draft(next_tokens[:1], tf.main_hidden[:1], batch.positions[:1].long(), req.table_idx,
                                  tf.embed, model.head)
        end.record()
        self.events.append((start, end))
        tokens, blocks = self._run(req.uid, fresh=False)
        tokens.append(next_tokens[0].clone())
        blocks.append((len(tokens) - 1, drafts, conf))
        self.steps += 1
        if self.report and self.steps % 64 == 0:
            self.write_report()

    def _seed_prefill(self, req) -> None:
        """A prefill chunk's target states join the request's DSpark rings."""
        head = self.model.mtp
        hidden, positions = self.model.model.prefill_main_hidden()
        if hidden is not None:
            # the ring keeps the last window of positions: a longer chunk writes only those
            head.seed(hidden[-head.window :], positions[-head.window :].long(), req.table_idx)

    def summary(self) -> dict:
        """Leading drafts each block got right (the tokens one verify of the whole block would accept), and the same
        when only the leading drafts with confidence >= t are verified."""
        torch.cuda.synchronize()
        accepted, confidence = [], []
        for tokens, blocks in self.runs:
            if not blocks:
                continue
            tokens = torch.stack(tokens).view(-1).long()
            for k, drafts, conf in blocks:
                if k + self.block >= tokens.numel():
                    continue  # the tokens it predicts are not all known yet
                match = (drafts == tokens[k + 1 : k + 1 + self.block]).int().cumprod(0)
                accepted.append(int(match.sum()))
                confidence.append(conf.float().cpu())
        n = len(accepted)
        data = dict(label=f"measured in-engine (DSpark shadow, block {self.block})", blocks_scored=n)
        if not n:
            return data
        acc = torch.tensor(accepted, dtype=torch.float32)
        conf = torch.stack(confidence)
        data.update(
            accepted_mean=float(acc.mean()),
            tokens_per_verify=1 + float(acc.mean()),
            accepted_histogram=[int((acc == i).sum()) for i in range(self.block + 1)],
            # P(draft i right | drafts before it right)
            draft_hit_rate=[float((acc > i).sum() / max(1, int((acc >= i).sum()))) for i in range(self.block)],
        )
        gated = []
        for q in (0.0, 0.25, 0.5, 0.75):
            t = float(conf.quantile(q)) if q else float("-inf")
            verified = (conf >= t).int().cumprod(1).sum(1).float()  # leading drafts confident enough to verify
            took = torch.minimum(acc, verified)
            gated.append(dict(threshold=t, drafts_verified=float(verified.mean()), tokens_per_verify=1 + float(took.mean()),
                              accept_rate=float(took.sum() / verified.sum().clamp_min(1))))
        data["confidence_gated"] = gated
        times = [s.elapsed_time(e) for s, e in self.events[8:]]
        if times:
            data["draft_ms_mean"] = sum(times) / len(times)
        return data

    def write_report(self) -> None:
        if self.report:
            import json

            with open(self.report, "w", encoding="utf-8") as fh:
                json.dump(self.summary(), fh, indent=1)


class _StepCosts:
    """The gate's online model of DSparkSpec's step wall times (ms, one decode call to the next): a step verifying
    ``n`` drafts costs ``a + b n`` -- a plain step, its draft included, is ``n = 0`` -- fitted by least squares with
    forgetting (``b`` pulled toward ``0.6 a`` until the steps span more than one ``n``); a held token costs ``held``,
    and ``per_token`` is the mean time per emitted token."""

    decay = 0.98  # per step: the fit follows the text (and the expert caches) over the last ~50 steps
    prior = 1.0  # weight, in steps, of b = 0.6 a

    def __init__(self) -> None:
        self.sums = [0.0] * 5  # forgetting sums of 1, n, n^2, t, n t
        self.held = 0.0
        self.per_token: float | None = None

    def add(self, n: int | None, ms: float) -> None:
        """One decode call: ``n`` drafts verified (0: a plain step), or None for a held token."""
        self.per_token = ms if self.per_token is None else self.per_token + (ms - self.per_token) / 64
        if n is None:
            self.held += (ms - self.held) / 16
        else:
            self.sums = [self.decay * s + x for s, x in zip(self.sums, (1.0, n, n * n, ms, n * ms))]

    def line(self) -> tuple[float, float] | None:
        """``(a, b)``, or None before the first plain or verify step."""
        s0, s1, s2, t1, t2 = self.sums
        if not s0:
            return None
        w, r = self.prior, 0.6
        # minimise sum_i w_i (t_i - a - b n_i)^2 + w (b - r a)^2
        m00, m01, m11 = s0 + w * r * r, s1 - w * r, s2 + w
        det = m00 * m11 - m01 * m01
        return (t1 * m11 - m01 * t2) / det, (m00 * t2 - m01 * t1) / det


class DSparkSpec(DSparkShadow):
    """--spec-type mtp: speculative decoding with the DSpark head (one running request; greedy requests only).

    After each step DSpark drafts the next block. The next step verifies its leading drafts -- as many as maximise the
    expected tokens net of the step's time at the current rate (``_StepCosts``; draft i is right with probability
    c_1 .. c_i, c the confidence's sigmoid), among those whose confidence reaches --draft-p-min, at most --draft-max,
    none past the request's current KV page, and none if that is fewer than --draft-min: the rows ``[t, d_1 .. d_n]``
    at ``p .. p + n`` run as one decode step (``forward_verify``,
    every row bit-identical to the plain decode step at its position), the longest prefix of drafts equal to the
    target's argmax is accepted plus the target's token after it, ``VerifyRows.commit`` keeps the accepted rows'
    state, and DSpark seeds those rows and drafts again -- one CUDA graph per draft count. The step emits its first
    token and holds the rest for the next decode calls, which return them without a forward. A step that verifies
    nothing runs the plain decode (DSpark drafts after it), so every emitted token is plain greedy decode's."""

    cost_gate = True  # False: verify every leading draft that reaches --draft-p-min

    def __init__(self, model, spec, report: str | None) -> None:
        super().__init__(model, report)
        self.k = max(1, min(spec.draft_max, self.block))
        self.p_min, self.draft_min = spec.draft_p_min, spec.draft_min
        self.graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._static = None
        self.dummy_row: int | None = None
        self.draft_graph: torch.cuda.CUDAGraph | None = None  # the draft after a plain step
        self._draft_static = None

    def reset(self) -> None:
        super().reset()
        self.pending: dict[int, tuple] = {}  # uid -> (drafts dev [block], host [1 + block] token|drafts, conf host, event)
        self.inflight: dict[int, tuple] = {}  # uid -> (accepted host, event, tokens dev [R], verify position)
        self.verify_steps = self.free_steps = self.plain_steps = 0
        self.accepted: torch.Tensor | None = None  # device: the drafts every verify step accepted, summed
        self.verified: dict[int, int] = {}  # drafts verified -> steps
        # FREETOKEN_DSPARK_TRACE: every step's (kind, position, drafts verified, accepted, tokens) in the report
        self.trace: list[tuple] | None = [] if os.environ.get("FREETOKEN_DSPARK_TRACE") else None
        self.marks: list[tuple] | None = [] if self.trace is not None else None  # (drafts verified, monotonic ns) per decode call
        # FREETOKEN_DSPARK_SAMPLE: verify a random draft count each step and keep (count, confidences, accepted): the
        # data a gating rule is fitted on. The report always carries the wall time from one decode call to the next,
        # by what the step was.
        self.sample = bool(os.environ.get("FREETOKEN_DSPARK_SAMPLE"))
        self.records: list[tuple] = []
        self.costs = _StepCosts()
        self.step_times: dict[str, list[float]] = {}  # kind -> [decode calls, ms]
        self._last: tuple[int | None, float] | None = None  # this decode call's drafts verified (None: held), start

    def _mark(self, n: int | None) -> None:
        """A decode call starts: the previous one's wall time goes to the costs."""
        now = time.perf_counter()
        if self._last is not None:
            last, start = self._last
            ms = 1000 * (now - start)
            self.costs.add(last, ms)
            kind = "held" if last is None else f"verify{last}" if last else "plain"
            stat = self.step_times.setdefault(kind, [0, 0.0])
            stat[0] += 1
            stat[1] += ms
        self._last = (n, now)
        if self.marks is not None:
            self.marks.append((n, time.monotonic_ns()))

    @staticmethod
    def _greedy(batch) -> bool:
        if not batch.is_decode or batch.size != 1 or batch.mm_gather_plan:
            return False
        sp = batch.reqs[0].sampling_params
        return sp is not None and sp.is_greedy and not sp.presence_penalty and not sp.frequency_penalty

    def _remember(self, uid: int, token: torch.Tensor, drafts: torch.Tensor, conf: torch.Tensor) -> None:
        host = torch.empty(1 + self.block, dtype=torch.int64, pin_memory=True)
        host[:1].copy_(token.view(1), non_blocking=True)
        host[1:].copy_(drafts, non_blocking=True)
        conf_host = torch.empty(self.block, dtype=torch.float32, pin_memory=True)
        conf_host.copy_(conf, non_blocking=True)
        event = torch.cuda.Event()
        event.record()
        self.pending[uid] = (drafts, host, conf_host, event)

    # ----- plain steps: draft after them -----------------------------------------------------------------------
    @torch.inference_mode()
    def step(self, batch, next_tokens: torch.Tensor) -> None:
        if batch.size != 1 or batch.mm_gather_plan:
            return
        req = batch.reqs[0]
        if batch.is_prefill:
            self.pending.pop(req.uid, None)
            self.inflight.pop(req.uid, None)
            self._last = None  # the time since the last decode call is not a step's
            self._seed_prefill(req)
            return
        if not self._greedy(batch):
            return
        if self.draft_graph is not None:
            d = self._draft_static
            d.token.copy_(next_tokens[:1])
            d.pos.copy_(batch.positions[:1])
            d.table.fill_(req.table_idx)
            self.draft_graph.replay()
            drafts, conf = d.drafts.clone(), d.conf.clone()
        else:
            model = self.model
            tf = model.model
            drafts, conf = model.mtp.draft(next_tokens[:1], tf.main_hidden[:1], batch.positions[:1].long(), req.table_idx,
                                           tf.embed, model.head)
        self._remember(req.uid, next_tokens[:1], drafts, conf)
        self.plain_steps += 1
        if self.trace is not None:
            self.trace.append(("plain", req.device_len - 2, 0, None, next_tokens[:1].clone()))

    # ----- verify steps ----------------------------------------------------------------------------------------
    def _drafts_to_verify(self, conf_host: torch.Tensor, room: int) -> int:
        c = []
        for x in torch.sigmoid(conf_host[: min(self.k, room)]).tolist():
            if x < self.p_min:
                break
            c.append(x)
        n, line = len(c), self.costs.line()
        if self.cost_gate and line is not None:
            # value(n) = E[tokens] - rate * E[time], the rate in tokens per ms: maximising it at the current rate
            # raises the rate (Dinkelbach); a plain step is n = 0
            (a, b), rate, held = line, 1 / self.costs.per_token, self.costs.held
            n, best, expect, right = 0, 1 - rate * a, 1.0, 1.0
            for i, x in enumerate(c, 1):
                right *= x  # P(drafts 1 .. i all right)
                expect += right
                value = expect - rate * (a + b * i + (expect - 1) * held)
                if i >= self.draft_min and value > best:
                    n, best = i, value
        return n if n >= max(self.draft_min, 1) else 0

    def _build(self, req, device: torch.device) -> None:
        from types import SimpleNamespace

        from kernel_inference.attention.dsv41_sparse import DSV41AttnMetadata
        from kernel_inference.core import Batch, get_global_ctx

        from .attention import VerifyRows

        ctx = get_global_ctx()
        R = self.k + 1
        i64 = dict(dtype=torch.int64, device=device)
        st = SimpleNamespace(
            ids=torch.zeros(R, dtype=torch.int32, device=device), p=torch.zeros((), **i64), table_row=torch.zeros((), **i64),
            full_snap=torch.full((R, ctx.kv_cache.full_loc_map.shape[1]), -1, **i64), table_rows=torch.zeros(R, **i64),
            tokens=torch.zeros(R, dtype=torch.int32, device=device), accepted=torch.zeros((), dtype=torch.int32, device=device),
            drafts=torch.zeros(self.block, **i64), conf=torch.zeros(self.block, dtype=torch.float32, device=device),
        )
        st.batches, st.verify = {}, {}
        for n in range(1, self.k + 1):
            batch = Batch(reqs=[req], phase="decode")
            batch.padded_reqs = batch.reqs
            batch.input_ids, batch.positions = st.ids[: n + 1], st.p + torch.arange(n + 1, device=device)
            batch.attn_metadata = DSV41AttnMetadata(
                last_indices=torch.arange(n + 1, dtype=torch.int32, device=device), full_snap=st.full_snap[: n + 1],
                table_rows=st.table_rows[: n + 1], window_ar=ctx.attn_backend._window_ar,
            )
            st.batches[n] = batch
            st.verify[n] = VerifyRows(p=st.p, table_row=st.table_row, scratch_row=self.dummy_row, rows=n + 1)
        self._static = st

    def _body(self, n: int) -> None:
        """One verify of ``n`` drafts on the static buffers: verify, accept, commit, seed and draft the next block."""
        st, model = self._static, self.model
        tf, head = model.model, model.mtp
        rows, verify = n + 1, st.verify[n]
        logits = model.forward_verify(st.ids[:rows], verify)
        final = logits.argmax(-1)  # row r: the target's token at p + r + 1
        drafts = st.ids[1:rows].long()
        accepted = (final[:n] == drafts).int().cumprod(0).sum().to(torch.int32)
        bonus = final.index_select(0, accepted.long().view(1))
        r = torch.arange(rows, device=final.device)
        tokens = torch.where(r < accepted, torch.cat([drafts, drafts[:1]]), bonus).to(torch.int32)
        verify.commit(accepted)
        # DSpark: the accepted rows' target states join the rings (the rejected ones go to the dummy row's), then the
        # block after the bonus token
        keep = r <= accepted
        head.seed(tf.main_hidden[:rows], verify.positions, torch.where(keep, st.table_row, self.dummy_row))
        new, conf = head.block(bonus, st.p + accepted, st.table_row, tf.embed, model.head)
        st.tokens[:rows].copy_(tokens)
        st.accepted.copy_(accepted)
        st.drafts.copy_(new)
        st.conf.copy_(conf)

    def _stage(self, req, token: int, drafts_host: torch.Tensor, drafts: torch.Tensor, p: int, n: int, graph: bool) -> None:
        from kernel_inference.core import get_global_ctx

        st = self._static
        st.ids[:1].fill_(token)
        st.ids[1 : n + 1].copy_(drafts[:n])
        st.p.fill_(p)
        st.table_row.fill_(req.table_idx)
        st.table_rows.fill_(req.table_idx)
        st.full_snap.copy_(get_global_ctx().kv_cache.full_loc_map[req.table_idx].expand(st.full_snap.shape[0], -1))
        host = getattr(self.model, "_engram_host", None)
        if host is not None:  # the run's n-gram rows, hashed against the ids before p
            host._await_pending()
            width = host.hash.max_ngram - 1
            run = torch.tensor([token, *drafts_host[:n].tolist()], dtype=torch.int64)
            host.fill([(req.input_ids[max(0, p - width) : p], run)], graph=graph)

    def _draft_body(self) -> None:
        """A plain step's draft on static buffers: seed the step's target row, draft the block after its token."""
        d, model = self._draft_static, self.model
        tf = model.model
        model.mtp.seed(tf.main_hidden[:1], d.pos, d.table)
        drafts, conf = model.mtp.block(d.token, d.pos[0], d.table, tf.embed, model.head)
        d.drafts.copy_(drafts)
        d.conf.copy_(conf)

    def capture(self, engine) -> None:
        """Capture the verify step of every draft count, and the plain step's draft, on the dummy request (engine init,
        after the decode graphs)."""
        from kernel_inference.core import get_global_ctx

        dummy = engine.dummy_req
        self.dummy_row = dummy.table_idx
        if os.environ.get("FREETOKEN_DSPARK_GRAPH", "1") == "0" or engine.graph_runner.max_graph_bs == 0:
            return
        self._build(dummy, engine.device)
        st, ctx = self._static, get_global_ctx()
        pool = None
        with torch.cuda.stream(engine.stream):
            for n in range(self.k, 0, -1):
                self._stage(dummy, 0, torch.zeros(self.block, dtype=torch.int64), st.drafts, 1, n, graph=False)
                with ctx.forward_batch(st.batches[n]):
                    self._body(n)  # warm up: allocates the static intermediates outside the capture
                torch.cuda.synchronize(engine.device)
                graph = torch.cuda.CUDAGraph()
                with ctx.forward_batch(st.batches[n]), torch.cuda.graph(graph, pool=pool, stream=engine.stream):
                    self._body(n)
                pool = graph.pool()
                self.graphs[n] = graph
            from types import SimpleNamespace

            dev = engine.device
            self._draft_static = d = SimpleNamespace(
                token=torch.zeros(1, dtype=torch.int64, device=dev), pos=torch.ones(1, dtype=torch.int64, device=dev),
                table=torch.full((), dummy.table_idx, dtype=torch.int64, device=dev),
                drafts=torch.zeros(self.block, dtype=torch.int64, device=dev), conf=torch.zeros(self.block, dtype=torch.float32, device=dev),
            )
            self._draft_body()  # warm up outside the capture
            torch.cuda.synchronize(engine.device)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=engine.stream):
                self._draft_body()
            self.draft_graph = graph
        torch.cuda.synchronize(engine.device)
        if engine.moe_offload_cache is not None:
            engine.moe_offload_cache.reset()

    @torch.inference_mode()
    def try_step(self, batch) -> torch.Tensor | None:
        """This decode step's token ``[1]`` (and the request advanced), or None to run the plain decode."""
        if not self._greedy(batch):
            self._last = None
            return None
        from kernel_inference.core import get_global_ctx

        req = batch.reqs[0]
        p = req.device_len - 1
        held = self.inflight.get(req.uid)
        if held is not None:
            accepted, event, tokens, verified_at = held
            event.synchronize()
            offset, count = p - verified_at, int(accepted)
            if offset >= count:
                self.inflight.pop(req.uid)
            if 1 <= offset <= count:
                req.complete_one()
                self.free_steps += 1
                self._mark(None)
                if self.trace is not None:
                    self.trace.append(("held", p, 0, None, tokens[offset : offset + 1]))
                return tokens[offset : offset + 1]
        pending = self.pending.pop(req.uid, None)
        if pending is None:
            self._mark(0)
            return None
        drafts, host, conf_host, event = pending
        event.synchronize()
        page = get_global_ctx().page_size
        room = page - 1 - p % page
        if self.sample:
            import random

            n = random.randint(1, min(self.k, room)) if room >= 1 else 0
        else:
            n = self._drafts_to_verify(conf_host, room)
        self._mark(n)
        if n == 0:
            return None
        if self.dummy_row is None:
            raise RuntimeError("DSparkSpec.capture never ran (the engine calls it after the decode graphs)")
        if self._static is None:
            self._build(req, drafts.device)
        graph = self.graphs.get(n)
        self._stage(req, int(host[0]), host[1:], drafts, p, n, graph=graph is not None)
        st, ctx = self._static, get_global_ctx()
        with ctx.forward_batch(st.batches[n]):
            if graph is not None:
                graph.replay()
                host_tables = getattr(self.model, "_engram_host", None)
                for t in host_tables.tables if host_tables is not None else ():
                    t.graph_consumed.record(torch.cuda.current_stream())
            else:
                self._body(n)
        tokens = st.tokens.clone()
        accepted_host = torch.empty((), dtype=torch.int32, pin_memory=True)
        accepted_host.copy_(st.accepted, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self.inflight[req.uid] = (accepted_host, done, tokens, p)
        bonus = tokens.index_select(0, st.accepted.long().view(1))
        self._remember(req.uid, bonus, st.drafts.clone(), st.conf.clone())
        self.accepted = st.accepted.long() if self.accepted is None else self.accepted.add_(st.accepted)
        self.verified[n] = self.verified.get(n, 0) + 1
        if self.sample:
            self.records.append((n, conf_host.tolist(), st.accepted.clone()))
        if self.trace is not None:
            self.trace.append(("verify", p, n, st.accepted.clone(), tokens))
        self.verify_steps += 1
        req.complete_one()
        if self.report and self.verify_steps % (16 if self.trace is not None else 64) == 0:
            self.write_report()
        return tokens[:1]

    def summary(self) -> dict:
        data = super().summary()
        accepted = int(self.accepted) if self.accepted is not None else 0
        data.update(
            label=f"measured in-engine (DSpark spec, up to {self.k} drafts, p_min {self.p_min}, draft_min {self.draft_min})",
            verify_steps=self.verify_steps, free_steps=self.free_steps, plain_steps=self.plain_steps,
            verify_steps_by_drafts={n: self.verified.get(n, 0) for n in range(1, self.k + 1)},
            spec_acceptance=accepted / max(1, sum(n * c for n, c in self.verified.items())),
            tokens_per_verify=1 + accepted / self.verify_steps if self.verify_steps else None, verify_graph=bool(self.graphs),
        )
        data["step_ms"] = {k: dict(n=c, mean=ms / c) for k, (c, ms) in sorted(self.step_times.items())}
        line = self.costs.line()
        if line is not None:
            data["step_cost_ms"] = dict(a=line[0], b=line[1], held=self.costs.held, per_token=self.costs.per_token)
        if self.records:
            data["records"] = [(n, conf, int(a)) for n, conf, a in self.records]
        if self.trace is not None:
            data["trace"] = [(kind, p, n, None if a is None else int(a), t.tolist()) for kind, p, n, a, t in self.trace]
            data["marks"] = self.marks
        return data


def iter_dspark_expert_pieces(model_path: str, stage: int, num_experts: int, batch: int = 16) -> Iterator[tuple[int, int, int, dict[str, torch.Tensor]]]:
    """Stage ``stage``'s ds_fp4 experts as ``build_expert_banks`` pieces ``(0, e0, e1, {gate, up, down, *_scale})``."""
    import safetensors

    from .weight import weight_map

    names = weight_map(model_path)
    roles = {"gate": "w1", "up": "w3", "down": "w2"}
    files: dict[str, object] = {}

    def get(name: str) -> torch.Tensor:
        shard = names[name]
        if shard not in files:
            files[shard] = safetensors.safe_open(os.path.join(model_path, shard), framework="pt", device="cpu")
        return files[shard].get_tensor(name)

    for e0 in range(0, num_experts, batch):
        e1 = min(e0 + batch, num_experts)
        piece = {}
        for role, proj in roles.items():
            for kind, suffix in (("weight", ""), ("scale", "_scale")):
                piece[role + suffix] = torch.stack([get(f"mtp.{stage}.ffn.experts.{e}.{proj}.{kind}") for e in range(e0, e1)])
        yield 0, e0, e1, piece


__all__ = ["DSparkAttention", "DSparkHead", "DSparkMoE", "DSparkShadow", "DSparkStage", "iter_dspark_expert_pieces"]
