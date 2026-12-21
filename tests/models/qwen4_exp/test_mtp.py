"""qwen4_exp MTP speculative decode: the draft-count rule (--draft-p-min / --draft-min) and the draft vocabulary."""

from types import SimpleNamespace

import pytest
import torch

from kernel_inference.models.qwen4_exp.mtp import Qwen4ExpMTP, draft_token_order, drafts_to_verify

VOCAB = 248320


@pytest.mark.parametrize(
    "conf, p_min, draft_min, expect",
    [
        ([0.9, 0.8], 0.0, 0, 2),
        ([0.9, 0.2], 0.5, 0, 1),
        ([0.3, 0.9], 0.5, 0, 0),  # a leading draft below p_min ends the run
        ([0.9, 0.2], 0.5, 2, 0),  # fewer than draft_min pass
        ([0.9, 0.6], 0.5, 2, 2),
        ([0.5], 0.5, 1, 1),
        ([], 0.0, 0, 0),
    ],
)
def test_drafts_to_verify(conf, p_min, draft_min, expect):
    assert drafts_to_verify(conf, p_min, draft_min) == expect


def test_shipped_draft_order_ranks_every_token_once():
    order = draft_token_order(VOCAB)
    assert torch.equal(order.sort().values, torch.arange(VOCAB))
    ranked = 22267  # tokens seen in the ranking corpus; the rest follow in id order
    assert torch.equal(order[ranked:], order[ranked:].sort().values)
    with pytest.raises(ValueError, match="248320 tokens"):
        draft_token_order(1000)


@pytest.mark.parametrize("tokens, drafts", [(0, False), (8, True), (VOCAB, False)])
def test_draft_head_takes_the_most_frequent_rows(tokens, drafts):
    weight = torch.randn(VOCAB, 2)
    mtp = SimpleNamespace()
    Qwen4ExpMTP.build_draft_head(mtp, weight, None, tokens)
    if not drafts:
        assert mtp._draft is None  # the full LM head drafts
        return
    ids, rows = mtp._draft
    assert torch.equal(ids, draft_token_order(VOCAB)[:tokens])
    assert torch.equal(rows, weight[ids])


def test_draft_head_reads_a_custom_order(tmp_path):
    path = tmp_path / "order.pt"
    torch.save(torch.tensor([5, 1, 3, 0, 2, 4]), path)
    mtp = SimpleNamespace()
    Qwen4ExpMTP.build_draft_head(mtp, torch.randn(6, 2), str(path), 3)
    assert mtp._draft[0].tolist() == [5, 1, 3]
    torch.save(torch.tensor([9]), path)
    with pytest.raises(ValueError, match="token ids"):
        Qwen4ExpMTP.build_draft_head(mtp, torch.randn(6, 2), str(path), 3)
