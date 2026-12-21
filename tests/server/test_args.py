"""ki serve flag parsing: the speculative decoding and NVMe expert tier flags."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from kernel_inference.server.args import parse_args


def _parse(*argv: str):
    hf = SimpleNamespace(to_dict=lambda: {"architectures": ["Qwen3ForCausalLM"], "torch_dtype": "bfloat16"})
    with patch("kernel_inference.utils.cached_load_hf_config", lambda _path: hf):
        return parse_args(["--model", "/models/anon", *argv])[0]


def test_speculative_decoding_is_off_by_default():
    args = _parse()
    assert args.spec_type == "none" and args.draft_max == 2 and args.draft_p_min == 0.0


def test_speculative_flags_take_llama_cpp_spellings():
    args = _parse("--spec-type", "mtp", "--draft", "1", "--draft-n-min", "1", "--draft-p-min", "0.4",
                  "--draft-vocab", "/vocab.pt", "--draft-vocab-size", "16384")
    assert args.speculative == type(args.speculative)("mtp", 1, 1, 0.4, "/vocab.pt", 16384)


def test_draft_vocab_size_takes_mtp_vocab_and_zero():
    assert _parse("--mtp-vocab", "16384").draft_vocab_size == 16384
    assert _parse("--draft-vocab-size", "0").draft_vocab_size == 0
    with pytest.raises(SystemExit):
        _parse("--draft-vocab-size", "-1")


@pytest.mark.parametrize(
    "argv, match",
    [
        (("--draft-p-min", "1.5"), "draft_p_min"),
        (("--draft-max", "1", "--draft-min", "2"), "draft_min"),
    ],
)
def test_speculative_flags_are_validated(argv, match):
    with pytest.raises(ValueError, match=match):
        _parse(*argv)


def test_nvme_expert_tier_flags():
    args = _parse()
    assert (args.moe_expert_source, args.moe_ram_cache_gib, args.moe_nvme_prefetch, args.moe_nvme_readers,
            args.moe_nvme_ram_policy) == ("ram", 0.0, "none", 16, "lfu")
    args = _parse("--moe-expert-source", "nvme", "--moe-ram-cache-gib", "48.5", "--moe-nvme-prefetch", "none",
                  "--moe-nvme-readers", "8", "--moe-nvme-ram-policy", "lru")
    assert (args.moe_expert_source, args.moe_ram_cache_gib, args.moe_nvme_prefetch, args.moe_nvme_readers,
            args.moe_nvme_ram_policy) == ("nvme", 48.5, "none", 8, "lru")
    for argv in (("--moe-expert-source", "disk"), ("--moe-nvme-readers", "0"), ("--moe-nvme-prefetch", "same-layer"),
                 ("--moe-nvme-ram-policy", "fifo")):
        with pytest.raises(SystemExit):
            _parse(*argv)
    with pytest.raises(ValueError, match="moe_ram_cache_gib"):
        _parse("--moe-ram-cache-gib", "-1")
