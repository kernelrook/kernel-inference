"""The DSpark draft head (``models/deepseek_v41/dspark.py``) against the vendored reference ``forward_spec`` on the tiny
quantized checkpoint: the target rows the head reads, the rings seeded from an exact-mode prefill, then one draft block
(tokens and confidences) after each decode step."""

from __future__ import annotations

import torch

from .common import DSPARK, requires_cuda, tiny_text_config, write_tiny_checkpoint
from .test_reference_parity import QUANT_TOL, Reference, _compare, _engram_table_for, _tokens

pytestmark = requires_cuda


def _close_rows(name, got, want):
    """Hidden rows several blocks deep: the fp4 experts' rounding (see QUANT_TOL) piles up element-wise, so bound each
    row's relative error (measured: mean 0.3-0.4%, a few rows 2.5%; capturing the wrong stream state is off by far more)."""
    got, want = got.float(), want.float()
    rel = (got - want).norm(dim=-1) / want.norm(dim=-1).clamp_min(1e-6)
    assert rel.mean() < 0.01 and rel.max() < 0.05, f"{name}: relative row error mean {rel.mean():.4f} max {rel.max():.4f}"


def test_dspark_drafts_match_reference(tmp_path):
    from .harness import TinyEngine

    tensors = write_tiny_checkpoint(str(tmp_path), seed=11, quantized=True, **DSPARK)
    text = tiny_text_config(moe_intermediate_size=256, **DSPARK)
    ref = Reference(tensors, text, max_seq_len=1024, max_batch_size=3, quantized=True, dspark=True)
    eng = TinyEngine(str(tmp_path), swa_decoder_replay="exact", quantized=True, dspark=True)
    _engram_table_for(eng, tensors, text)
    head, tf = eng.model.mtp, eng.model.model
    cuda = torch.device("cuda")

    ids = _tokens(300, 1)
    with cuda:
        out, want, ref_hidden = ref.model(ids.view(1, -1).cuda(), 0)
        ref.model.forward_spec(out, ref_hidden, 0)  # seeds the reference's windows
    req = eng.new_request(0, ids.tolist())
    got = eng.prefill([req])
    _compare("prefill", got, want.float(), tol=QUANT_TOL)
    eng.finish_prefill([req])
    hidden, positions = tf.prefill_main_hidden()
    assert positions.tolist() == list(range(300))
    _close_rows("prefill target rows", hidden, ref_hidden[0])
    head.seed(hidden[-head.window :], positions[-head.window :].long(), req.table_idx)

    token = int(got[0].argmax())
    seen: set[int] = set()
    for p in range(300, 304):
        with cuda:
            out, want, ref_hidden = ref.model(torch.tensor([[token]], device=cuda), p)
            ref_ids, _, ref_conf = ref.model.forward_spec(out, ref_hidden, p)
        logits = eng.decode([req], [token])
        _compare(f"decode {p}", logits, want.float(), tol=QUANT_TOL)
        token = int(logits[0].argmax())
        _close_rows(f"decode {p} target row", tf.main_hidden[:1], ref_hidden[0])
        drafts, conf = head.draft(torch.tensor([token], device=cuda), tf.main_hidden[:1], torch.tensor([p], device=cuda),
                                  req.table_idx, tf.embed, eng.model.head)
        assert drafts.tolist() == ref_ids[0, 1:].tolist(), p
        seen.update(drafts.tolist())
        torch.testing.assert_close(conf, ref_conf[0].float(), atol=QUANT_TOL, rtol=QUANT_TOL)
    assert len(seen) > 5, seen  # the blocks carry real, varied drafts


import pytest  # noqa: E402


@pytest.mark.parametrize("mode", ["exact", "bounded"])
def test_layer_major_prefill_captures_the_target_rows_of_piece_aligned_chunks(tmp_path, monkeypatch, mode):
    """A chunk above one piece runs layer-major, so each target layer's capture sees the chunk piece by piece: the
    rows the head seeds from (and their positions) must be bitwise those of piece-aligned chunks."""
    import kernel_inference.kernel.triton.dsv4.rows as rows_mod
    import kernel_inference.layers.quantization.linear.unquantized as unq
    import kernel_inference.models.deepseek_v41.engram as engram_mod
    import kernel_inference.models.deepseek_v41.moe as moe_mod

    from .harness import TinyEngine

    for mod in (rows_mod, unq, engram_mod, moe_mod):
        monkeypatch.setattr(mod, "PREFILL_PIECE_ROWS", 64)
    monkeypatch.setattr(rows_mod, "PREFILL_MOE_GROUP_ROWS", 128)
    tensors = write_tiny_checkpoint(str(tmp_path), seed=11, quantized=True, **DSPARK)
    text = tiny_text_config(moe_intermediate_size=256, **DSPARK)
    eng = TinyEngine(str(tmp_path), swa_decoder_replay=mode, quantized=True, dspark=True)
    _engram_table_for(eng, tensors, text)
    tf = eng.model.model
    ids = _tokens(300, 1).tolist()
    whole_logits = eng.prefill([eng.new_request(0, ids)])
    whole_hidden, whole_pos = (t.clone() for t in tf.prefill_main_hidden())
    req = eng.new_request(1, ids)
    hidden, pos = [], []
    for lo, hi in ((0, 64), (64, 128), (128, 192), (192, 256), (256, 300)):  # one-piece chunks: the plain path
        req.cached_len, req.device_len = lo, hi
        logits = eng.prefill([req])
        h, p = tf.prefill_main_hidden()
        if h is not None:
            hidden.append(h.clone())
            pos.append(p.clone())
    assert torch.equal(logits, whole_logits)
    # the head seeds from the prompt's tail: compare the rows both runs keep, aligned from the end
    got_h, got_p = torch.cat(hidden), torch.cat(pos)
    n = min(got_h.shape[0], whole_hidden.shape[0])
    assert torch.equal(got_p[-n:], whole_pos[-n:]) and torch.equal(got_h[-n:], whole_hidden[-n:])
