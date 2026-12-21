"""DSpark speculative decoding (``DSparkSpec``) on the tiny quantized model, driven the way the engine drives it: the
emitted tokens equal plain greedy decode whatever the drafts are -- DSpark's own (random weights: mostly rejected)
or an oracle's (the true continuation: verify steps accept, the held tokens are returned without a forward)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from kernel_inference.core import Batch

from .common import DSPARK, requires_cuda, tiny_text_config, write_tiny_checkpoint
from .test_reference_parity import _engram_table_for, _tokens

pytestmark = requires_cuda


class Driver:
    """The engine's loop around a speculator: ``try_step`` first, else the plain decode and ``step`` after it."""

    def __init__(self, eng, runner) -> None:
        self.eng, self.runner = eng, runner

    def _plain(self, batch: Batch) -> torch.Tensor:
        eng = self.eng
        eng._bind()
        eng.backend.prepare_metadata(batch)
        with eng.ctx.forward_batch(batch), eng.model.forward_host_ctx(batch, False):
            logits = eng.model.forward()
        token = logits.argmax(-1).to(torch.int32)
        for req in batch.reqs:
            req.complete_one()
        with eng.ctx.forward_batch(batch):
            self.runner.step(batch, token)
        return token

    def prefill(self, req) -> int:
        batch = Batch(reqs=[req], phase="prefill")
        batch.padded_reqs = [req]
        batch.input_ids = req.input_ids[req.cached_len : req.device_len].to(self.eng.device)
        batch.positions = torch.arange(req.cached_len, req.device_len, device=self.eng.device)
        token = int(self._plain(batch)[0])
        req.append_host(torch.tensor([token], dtype=torch.int32))
        return token

    def decode(self, req, token: int) -> int:
        dev = self.eng.device
        batch = Batch(reqs=[req], phase="decode")
        batch.padded_reqs = [req]
        batch.input_ids = torch.tensor([token], dtype=torch.int32, device=dev)
        batch.positions = torch.tensor([req.device_len - 1], device=dev)
        batch.active_table_idx = torch.tensor([req.table_idx], device=dev)
        self.eng._bind()
        out = self.runner.try_step(batch)
        token = int((out if out is not None else self._plain(batch))[0])
        req.append_host(torch.tensor([token], dtype=torch.int32))
        return token


@pytest.mark.parametrize("mode", ["exact", "bounded"])
@pytest.mark.parametrize("drafts", ["dspark", "oracle"])
@pytest.mark.parametrize("graph", [False, True])
def test_spec_decode_matches_plain_greedy(tmp_path, mode, drafts, graph):
    from kernel_inference.models.deepseek_v41.dspark import DSparkHead, DSparkSpec

    from .harness import TinyEngine

    tensors = write_tiny_checkpoint(str(tmp_path), seed=11, quantized=True, **DSPARK)
    text = tiny_text_config(moe_intermediate_size=256, **DSPARK)
    prompt, steps = _tokens(300, 1).tolist(), 60

    def engine():
        eng = TinyEngine(str(tmp_path), swa_decoder_replay=mode, quantized=True, dspark=True)
        _engram_table_for(eng, tensors, text)
        eng.model._engram_host = eng.engram_host
        return eng

    ref = engine()
    req = ref.new_request(0, prompt, max_new=steps + 16)
    tokens = [int(ref.prefill([req])[0].argmax())]
    ref.finish_prefill([req])
    for _ in range(steps):
        tokens.append(int(ref.decode([req], [tokens[-1]])[0].argmax()))

    eng = engine()
    runner = DSparkSpec(eng.model, SimpleNamespace(draft_max=5, draft_min=0, draft_p_min=0.0), None)
    runner.cost_gate = False  # verify every draft: the tiny model's step times would gate them unpredictably
    runner.dummy_row = eng.max_running_req
    stream = torch.cuda.Stream()  # the engine's own stream: graphs are never captured on the default one
    stream.wait_stream(torch.cuda.current_stream())
    if graph:  # the verify steps replay CUDA graphs captured on the dummy request, as the engine does at init
        from kernel_inference.core import Req, SamplingParams

        dummy = Req(input_ids=torch.zeros(1, dtype=torch.int32), table_idx=eng.max_running_req, cached_len=0, output_len=1,
                    uid=-1, sampling_params=SamplingParams(), cache_handle=None)
        eng._bind()
        runner.capture(SimpleNamespace(dummy_req=dummy, device=eng.device, stream=stream, moe_offload_cache=eng.expert_cache,
                                       graph_runner=SimpleNamespace(max_graph_bs=1)))
        assert sorted(runner.graphs) == [1, 2, 3, 4, 5]
    if drafts == "oracle":  # the true continuation, except one wrong draft per block now and then
        block = DSparkHead.block

        def oracle(self, token, last, table_idx, embed, head):
            out, conf = block(self, token, last, table_idx, embed, head)
            first = int(last) + 2 - len(prompt)
            truth = torch.tensor((tokens + [0] * 8)[first : first + self.block_size], device=out.device)
            if first % 3 == 0:
                truth[first % self.block_size] += 1
            return truth, conf

        DSparkHead.block = oracle
    try:
        driver = Driver(eng, runner)
        req = eng.new_request(0, prompt, max_new=steps + 16)
        with torch.cuda.stream(stream):
            got = [driver.prefill(req)]
            while len(got) <= steps:
                got.append(driver.decode(req, got[-1]))
    finally:
        if drafts == "oracle":
            DSparkHead.block = block
    assert got[: steps + 1] == tokens[: steps + 1]
    assert runner.verify_steps > 0
    if drafts == "oracle":
        # accepted drafts came back as held tokens; a captured verify drafts with DSpark itself (its graph holds the
        # real head), so there only the verifies right after a plain step can accept
        assert runner.free_steps > (0 if graph else runner.verify_steps)


def test_cost_gate_verifies_the_drafts_worth_their_time():
    """The step-cost fit recovers ``a + b n`` from the steps' wall times, and the gate verifies the leading drafts
    that maximise expected tokens net of time: here draft i is worth it while c_1 .. c_i > rate * b / (1 - rate * held)
    = 0.887."""
    from kernel_inference.models.deepseek_v41.dspark import DSparkSpec, _StepCosts

    costs = _StepCosts()
    for _ in range(4):
        for n in range(6):
            costs.add(n, 200.0 + 110.0 * n)
    a, b = costs.line()
    assert abs(a - 200) < 4 and abs(b - 110) < 2, (a, b)
    plain_only = _StepCosts()
    plain_only.add(0, 150.0)
    assert plain_only.line() == pytest.approx((150.0, 90.0))  # b falls back to 0.6 a

    runner = DSparkSpec(SimpleNamespace(mtp=SimpleNamespace(block_size=5)),
                        SimpleNamespace(draft_max=5, draft_min=0, draft_p_min=0.0), None)
    runner.costs = SimpleNamespace(line=lambda: (200.0, 110.0), per_token=125.0, held=1.0)

    def gate(conf, room=127, **kw):
        for k, v in kw.items():
            setattr(runner, k, v)
        return runner._drafts_to_verify(torch.logit(torch.tensor(conf)), room)

    assert gate([0.98] * 5) == 5  # cumulative .98 .. .904: every draft clears it
    assert gate([0.97] * 5) == 3  # .97^4 = .885 does not
    assert gate([0.95, 0.9, 0.99, 0.99, 0.99]) == 1
    assert gate([0.8] * 5) == 0  # a plain step
    assert gate([0.98] * 5, room=2) == 2  # the KV page ends
    assert gate([0.98] * 5, p_min=0.99) == 0
    assert gate([0.98] * 5, p_min=0.0, draft_min=6) == 0
    runner.draft_min, runner.cost_gate = 0, False
    assert gate([0.8] * 5) == 5
