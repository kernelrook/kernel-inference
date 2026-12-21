"""Skeleton tests: the frozen qwen4_exp interfaces and their torch references.

Everything runs on a scaled-down copy of the real geometry (4 layers, full attention on layer 3,
PLE on layer 1, hc_count 4, 3-gram hash) so the shapes and the layer split are the shipping ones.
The hyper-connection and PLE references transcribed here are HF ``modeling_qwen4_exp.py``
(``Qwen4ExpTextGatedResidual``:941, ``Qwen4ExpTextNGramEmbedding``:1018, ``Qwen4ExpTextPLELayer``
:1117), so the torch implementations are checked against the math, not against themselves.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from kernel_inference.layers import BaseOP, LinearReplicated, iter_moe_layers
from kernel_inference.models.config import ModelConfig
from kernel_inference.models.qwen4_exp.config import parse_config
from kernel_inference.models.qwen4_exp.hc import GatedResidual
from kernel_inference.models.qwen4_exp.ple import GpuResidentTable, PLELayer, PLEMetadata

from .common import EOS, hash_constants, requires_cuda, toy_hf_config


def _config(num_layers: int = 4) -> ModelConfig:
    return parse_config(toy_hf_config(num_layers))


def _fill(op, gen: torch.Generator, scale: float = 0.05) -> None:
    """Random floats / zeroed ints for every state-dict tensor of an op tree, and random expert banks for its resident MoE layers."""
    for tensor in op.state_dict().values():
        if tensor.is_floating_point():
            tensor.normal_(0.0, scale, generator=gen)
        else:
            tensor.zero_()
    for layer in iter_moe_layers(op):
        layer._expert_banks = {
            role: torch.randn((layer.num_experts, *spec.shape), generator=gen, device=gen.device, dtype=spec.dtype) * scale
            for role, spec in layer.quant_method.layout().items()
        }


def _group_norm(x, weight, eps, groups):
    xf = x.float().reshape(*x.shape[:-1], groups, -1)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf.flatten(-2) * (1.0 + weight.float())).type_as(x)


# --------------------------------------------------------------------------------------
# hyper-connections
# --------------------------------------------------------------------------------------


def _hf_gated_residual(hc, R, w_norm, w_down, w_up, w_inject, hidden, eps):
    xn = _group_norm(R, w_norm, eps, hc)
    mix = F.silu(F.linear(xn, w_down) / hc)
    mix = torch.sigmoid(F.linear(mix, w_up)).unflatten(-1, (hc, hidden))
    mixed = (mix * xn.unflatten(-1, (hc, hidden))).mean(-2)
    if w_inject is None:
        return mixed, None
    return mixed, 2 * torch.sigmoid(F.linear(xn, w_inject) / hc)


@pytest.mark.parametrize("tokens", [1, 7])
def test_hc_mix_and_combine_match_hf(tokens: int):
    torch.manual_seed(0)
    config = _config()
    args = config.qwen4_args
    hc = GatedResidual(config)
    _fill(hc, torch.Generator().manual_seed(1))

    R = torch.randn(tokens, args.ple_state_width)
    y = torch.randn(tokens, args.hidden_size)
    x, s = hc.mix(R)
    got = hc.combine(R, y, s)

    merged = hc.input_mix_weight_down_block_inject.weight
    ref_x, ref_inject = _hf_gated_residual(
        args.hc_count,
        R,
        hc.hc_norm.weight,
        merged[: args.hc_lowrank],
        hc.input_mix_weight_up.weight,
        merged[args.hc_lowrank : args.hc_lowrank + args.hc_count],
        args.hidden_size,
        config.rms_norm_eps,
    )
    ref = R.unflatten(-1, (args.hc_count, args.hidden_size))
    ref = (ref + y.unsqueeze(-2) * ref_inject.unsqueeze(-1)).flatten(-2)

    assert torch.allclose(x, ref_x, rtol=1e-5, atol=1e-6)
    assert torch.allclose(got, ref, rtol=1e-5, atol=1e-6)


def test_hc_merged_gemm_layout_and_top_level_mixer():
    config = _config()
    args = config.qwen4_args
    hc = GatedResidual(config)
    # 320 + 4 lowrank/inject rows padded to a multiple of 16 in the real config
    assert hc.pad_size == (-(args.hc_lowrank + args.hc_count)) % 16
    merged = hc.input_mix_weight_down_block_inject.weight
    assert merged.shape == (
        args.hc_lowrank + args.hc_count + hc.pad_size,
        args.ple_state_width,
    )
    assert set(hc.state_dict()) == {
        "hc_norm.weight",
        "input_mix_weight_down_block_inject.weight",
        "input_mix_weight_up.weight",
    }

    mixer = GatedResidual(config, use_combine=False)
    _fill(mixer, torch.Generator().manual_seed(2))
    assert set(mixer.state_dict()) == {
        "hc_norm.weight",
        "input_mix_weight_down.weight",
        "input_mix_weight_up.weight",
    }
    R = torch.randn(5, args.ple_state_width)
    x, s = mixer.mix(R)
    assert s is None
    ref_x, ref_inject = _hf_gated_residual(
        args.hc_count,
        R,
        mixer.hc_norm.weight,
        mixer.input_mix_weight_down.weight,
        mixer.input_mix_weight_up.weight,
        None,
        args.hidden_size,
        config.rms_norm_eps,
    )
    assert ref_inject is None
    assert torch.allclose(x, ref_x, rtol=1e-5, atol=1e-6)


@requires_cuda
@pytest.mark.parametrize("shape", [(336, 10240), (320, 10240), (13, 40)])
def test_decode_gemv_is_as_accurate_as_linear(shape):
    from kernel_inference.kernel.triton.decode_gemv import decode_gemv

    gen = torch.Generator(device="cuda").manual_seed(3)
    rows, width = shape
    weight = (torch.randn(rows, width, generator=gen, device="cuda") * 0.05).bfloat16()
    x = torch.randn(1, width, generator=gen, device="cuda").bfloat16()
    exact = (x.double() @ weight.double().T)
    got, linear = decode_gemv(x, weight), F.linear(x, weight)
    assert got.dtype == torch.bfloat16 and got.shape == (1, rows)
    # one bf16 rounding of an fp32 sum, like F.linear; only the summation order differs
    assert (got.double() - exact).abs().max() <= 2 * (linear.double() - exact).abs().max() + 1e-6
    assert (got.double() - exact).abs().max() <= exact.abs().max() * 2**-7


@requires_cuda
def test_hc_decode_down_skips_pad_rows_and_keeps_prefill_on_linear():
    from kernel_inference.utils.torch_utils import torch_dtype

    config = _config()
    args = config.qwen4_args
    with torch.device("cuda"), torch_dtype(torch.bfloat16):
        hc = GatedResidual(config)
    _fill(hc, torch.Generator(device="cuda").manual_seed(4), scale=0.2)
    merged = hc.input_mix_weight_down_block_inject.weight
    used = args.hc_lowrank + args.hc_count
    merged[used:] = float("nan")  # the pad rows are zero in checkpoints; the decode GEMV must never read them
    rn = torch.randn(1, args.ple_state_width, device="cuda").bfloat16()
    lora, s = hc._down(rn)
    ref = F.linear(rn.double(), merged[:used].double())
    assert torch.isfinite(lora).all() and torch.isfinite(s).all()
    assert torch.allclose(lora.double(), ref[:, : args.hc_lowrank], rtol=2**-7, atol=1e-3)
    assert torch.allclose(s.double(), ref[:, args.hc_lowrank :], rtol=2**-7, atol=1e-3)
    merged[used:] = 0
    prefill = torch.randn(3, args.ple_state_width, device="cuda").bfloat16()
    lora, s = hc._down(prefill)
    expect = F.linear(prefill, merged)
    assert torch.equal(lora, expect[:, : args.hc_lowrank]) and torch.equal(s, expect[:, args.hc_lowrank : used])


@requires_cuda
def test_decoder_layers_flag_only_the_skinny_linears_for_decode_gemv():
    from kernel_inference.models.qwen4_exp.model import Qwen4ExpModel
    from kernel_inference.utils.torch_utils import torch_dtype

    # built like the other attention tests: get_rope caches its tables across tests
    with torch.device("cuda"), torch_dtype(torch.bfloat16):
        model = Qwen4ExpModel(_config())
    flagged = {name for name, op in _named_ops(model) if getattr(op, "decode_gemv", False)}
    expected = {"hyper_connection_mixer.input_mix_weight_up"}
    for i, layer in enumerate(model.layers.op_list):
        expected |= {f"layers.{i}.{name}" for name in (
            "mlp.gate", "mlp.shared_expert.gate_up_proj", "mlp.shared_expert.down_proj",
            "attn_hyper_connection.input_mix_weight_up", "mlp_hyper_connection.input_mix_weight_up")}
        if layer._is_linear:
            expected |= {f"layers.{i}.linear_attn.{name}" for name in ("in_proj", "out_proj")}
        else:
            expected |= {f"layers.{i}.self_attn.{name}" for name in ("indexer.index_qk_proj", "qkv_proj", "o_proj")}
    assert flagged == expected


@requires_cuda
def test_flagged_linear_uses_decode_gemv_for_one_row_only():
    from kernel_inference.utils.torch_utils import torch_dtype

    with torch.device("cuda"), torch_dtype(torch.bfloat16):
        linear = LinearReplicated(640, 2560, has_bias=False)
    linear.weight.normal_(0, 0.05, generator=torch.Generator(device="cuda").manual_seed(6))
    linear.decode_gemv = True
    row = torch.randn(1, 640, device="cuda").bfloat16()
    exact = row.double() @ linear.weight.double().T
    got = linear.forward(row)
    assert (got.double() - exact).abs().max() <= 2 * (F.linear(row, linear.weight).double() - exact).abs().max() + 1e-6
    rows = torch.randn(5, 640, device="cuda").bfloat16()
    assert torch.equal(linear.forward(rows), F.linear(rows, linear.weight))


@requires_cuda
@pytest.mark.parametrize("hc, hidden, lowrank", [(4, 2560, 320), (4, 64, 40)])
def test_hc_up_gate_mix_is_bit_identical_to_the_unfused_chain(hc, hidden, lowrank):
    from kernel_inference.kernel.triton.decode_gemv import decode_gemv, hc_up_gate_mix
    from kernel_inference.kernel.triton.hc import hc_gate_mix, hc_silu

    gen = torch.Generator(device="cuda").manual_seed(11)
    weight = (torch.randn(hc * hidden, lowrank, generator=gen, device="cuda") * 0.05).bfloat16()
    for scale in (0.1, 1.0, 8.0):
        down = (torch.randn(1, lowrank + hc + 12, generator=gen, device="cuda") * scale).bfloat16()
        lora = down[:, :lowrank]  # the strided slice the mixer passes
        rn = torch.randn(1, hc * hidden, generator=gen, device="cuda").bfloat16()
        expect = hc_gate_mix(rn, decode_gemv(hc_silu(lora, hc), weight), hc)
        assert torch.equal(hc_up_gate_mix(lora, rn, weight, hc), expect)


@requires_cuda
def test_decode_mix_fuses_only_with_the_decode_gemv_flag():
    from kernel_inference.kernel.triton.decode_gemv import decode_gemv
    from kernel_inference.kernel.triton.hc import grouped_gemma_rmsnorm, hc_gate_mix, hc_silu
    from kernel_inference.utils.torch_utils import torch_dtype

    config = _config()
    with torch.device("cuda"), torch_dtype(torch.bfloat16):
        hc = GatedResidual(config)
    _fill(hc, torch.Generator(device="cuda").manual_seed(12), scale=0.2)
    up = hc.input_mix_weight_up
    R = torch.randn(1, config.qwen4_args.ple_state_width, device="cuda").bfloat16()
    rn = grouped_gemma_rmsnorm(R, hc.hc_norm.weight, hc.hc_norm.eps, hc.hc_count)
    lora, s = hc._down(rn)
    up.decode_gemv = True
    x, got_s = hc.mix(R)
    assert torch.equal(x, hc_gate_mix(rn, decode_gemv(hc_silu(lora, hc.hc_count), up.weight), hc.hc_count))
    assert torch.equal(got_s, s)
    up.decode_gemv = False
    x, _ = hc.mix(R)
    assert torch.equal(x, hc_gate_mix(rn, F.linear(hc_silu(lora, hc.hc_count), up.weight), hc.hc_count))


@requires_cuda
@pytest.mark.parametrize("hc, hidden, shared", [(4, 2560, False), (4, 2560, True), (4, 64, False)])
def test_hc_combine_then_rmsnorm_is_bit_identical_to_the_pair(hc, hidden, shared):
    from kernel_inference.kernel.triton.hc import grouped_gemma_rmsnorm, hc_combine, hc_combine_then_rmsnorm

    gen = torch.Generator(device="cuda").manual_seed(14)
    norm = (torch.randn(hidden if shared else hc * hidden, generator=gen, device="cuda") * 0.1).bfloat16()
    for scale in (0.01, 1.0, 20.0):
        R = (torch.randn(1, hc * hidden, generator=gen, device="cuda") * scale).bfloat16()
        y = (torch.randn(1, hidden, generator=gen, device="cuda") * scale).bfloat16()
        down = torch.randn(1, 336, generator=gen, device="cuda").bfloat16()
        s = down[:, 320 : 320 + hc]  # the strided inject slice the mixer passes
        combined = hc_combine(R, y, s, hc)
        got, rn = hc_combine_then_rmsnorm(R, y, s, norm, 1e-6, hc)
        assert torch.equal(got, combined)
        assert torch.equal(rn, grouped_gemma_rmsnorm(combined, norm, 1e-6, hc))


@requires_cuda
@pytest.mark.parametrize("use_combine", [True, False])
def test_combine_then_mix_matches_combine_and_mix(use_combine):
    from kernel_inference.utils.torch_utils import torch_dtype

    config = _config()
    args = config.qwen4_args
    with torch.device("cuda"), torch_dtype(torch.bfloat16):
        prev, hc = GatedResidual(config), GatedResidual(config, use_combine=use_combine)
    gen = torch.Generator(device="cuda").manual_seed(15)
    _fill(prev, gen, scale=0.2)
    _fill(hc, gen, scale=0.2)
    hc.input_mix_weight_up.decode_gemv = True
    R = torch.randn(1, args.ple_state_width, device="cuda").bfloat16()
    y = torch.randn(1, args.hidden_size, device="cuda").bfloat16()
    _, s = prev.mix(R)
    combined, (x, inject) = hc.combine_then_mix(prev, R, y, s)
    expect = prev.combine(R, y, s)
    ref_x, ref_inject = hc.mix(expect)
    assert torch.equal(combined, expect) and torch.equal(x, ref_x)
    assert (inject is None and ref_inject is None) or torch.equal(inject, ref_inject)


@requires_cuda
@pytest.mark.parametrize("hc, hidden, lowrank", [(4, 2560, 320), (4, 64, 40)])
@pytest.mark.parametrize("block_i", [2, 4])
def test_hc_up_gate_mix_index_blocking_is_bit_identical(hc, hidden, lowrank, block_i):
    from kernel_inference.kernel.triton.decode_gemv import hc_up_gate_mix

    gen = torch.Generator(device="cuda").manual_seed(12)
    weight = (torch.randn(hc * hidden, lowrank, generator=gen, device="cuda") * 0.05).bfloat16()
    for scale in (0.1, 1.0, 8.0):
        lora = (torch.randn(1, lowrank + hc + 12, generator=gen, device="cuda") * scale).bfloat16()[:, :lowrank]
        rn = torch.randn(1, hc * hidden, generator=gen, device="cuda").bfloat16()
        assert torch.equal(hc_up_gate_mix(lora, rn, weight, hc, block_i=block_i), hc_up_gate_mix(lora, rn, weight, hc))


@requires_cuda
@pytest.mark.parametrize("rows, width", [(640, 2560), (40, 64)])
def test_decode_gemv_silu_input_is_bit_identical_to_the_pair(rows, width):
    from kernel_inference.kernel.triton.activation import silu_and_mul
    from kernel_inference.kernel.triton.decode_gemv import decode_gemv

    gen = torch.Generator(device="cuda").manual_seed(13)
    weight = (torch.randn(width, rows, generator=gen, device="cuda") * 0.05).bfloat16()
    for scale in (0.1, 1.0, 8.0):
        merged = (torch.randn(1, 2 * rows + 24, generator=gen, device="cuda") * scale).bfloat16()
        gate_up = merged[:, : 2 * rows]  # the leading slice of the merged router GEMV
        assert torch.equal(decode_gemv(gate_up, weight, silu_input=True), decode_gemv(silu_and_mul(gate_up), weight))


@requires_cuda
@pytest.mark.parametrize("heads, head_dim, width", [(24, 256, 2560), (3, 64, 40)])
def test_decode_gemv_gate_input_is_bit_identical_to_the_chain(heads, head_dim, width):
    from kernel_inference.kernel.triton.decode_gemv import decode_gemv

    gen = torch.Generator(device="cuda").manual_seed(17)
    weight = (torch.randn(width, heads * head_dim, generator=gen, device="cuda") * 0.05).bfloat16()
    for scale in (0.1, 1.0, 8.0):
        # the attention layout: per head [q | gate], so the gate view has head stride 2 * head_dim
        qg = (torch.randn(1, heads, 2 * head_dim, generator=gen, device="cuda") * scale).bfloat16()
        o = (torch.randn(1, heads * head_dim, generator=gen, device="cuda") * scale).bfloat16()
        gate = qg[..., head_dim:]
        chain = decode_gemv(o * torch.sigmoid(gate.reshape(1, -1)), weight)
        assert torch.equal(decode_gemv(o, weight, gate=gate), chain)


@requires_cuda
@pytest.mark.parametrize("hidden, hc, topk, shared_norm", [(2560, 4, 10, True), (96, 4, 3, False)])
def test_route_combine_then_rmsnorm_is_bit_identical_to_the_pair(hidden, hc, topk, shared_norm):
    from kernel_inference.kernel.triton.hc import hc_combine_then_rmsnorm, hc_route_combine_then_rmsnorm
    from kernel_inference.kernel.triton.moe_shared_gate import sum_gate_mul_add

    gen = torch.Generator(device="cuda").manual_seed(19)
    weight = torch.randn(hidden if shared_norm else hc * hidden, generator=gen, device="cuda").bfloat16()
    for scale in (0.1, 1.0, 8.0):
        routes = (torch.randn(1, topk, hidden, generator=gen, device="cuda") * scale).bfloat16()
        shared = (torch.randn(1, hidden, generator=gen, device="cuda") * scale).bfloat16()
        gate = torch.rand(1, generator=gen, device="cuda")
        residual = torch.randn(1, hc * hidden, generator=gen, device="cuda").bfloat16()
        logits = torch.randn(1, hc, generator=gen, device="cuda").bfloat16()
        pair = hc_combine_then_rmsnorm(residual, sum_gate_mul_add(routes, shared, gate), logits, weight, 1e-6, hc)
        fused = hc_route_combine_then_rmsnorm(residual, routes, shared, gate, logits, weight, 1e-6, hc)
        assert all(torch.equal(a, b) for a, b in zip(fused, pair))


@requires_cuda
def test_merged_router_shared_decode_is_bit_identical():
    """A paired decode projection retains the checkpoint storage and agrees with separate calls."""
    import copy

    from kernel_inference.models.qwen4_exp.moe import Qwen4ExpMoE
    from kernel_inference.utils.torch_utils import torch_dtype

    config = _config()
    device, dtype = torch.device("cuda"), torch.bfloat16
    with torch.device(device), torch_dtype(dtype):
        moe = Qwen4ExpMoE(config, 0)
    _fill(moe, torch.Generator(device=device).manual_seed(22), scale=0.2)
    for linear in (moe.gate, moe.shared_expert.gate_up_proj, moe.shared_expert.down_proj):
        linear.decode_gemv = True
    plain = copy.copy(moe)
    pointers = (moe.gate.weight.data_ptr(), moe.shared_expert.gate_up_proj.weight.data_ptr())
    moe.load_state_dict(dict(moe.state_dict()))
    assert moe._router_shared_ready and not plain._router_shared_ready
    assert pointers == (moe.gate.weight.data_ptr(), moe.shared_expert.gate_up_proj.weight.data_ptr())
    _fresh_ctx(_batch=SimpleNamespace(is_prefill=False))
    for scale in (0.1, 1.0, 4.0):
        x = torch.randn(1, config.hidden_size, device=device, dtype=dtype) * scale
        assert torch.equal(moe.forward(x.clone()), Qwen4ExpMoE.forward(plain, x.clone()))
        rows = torch.randn(3, config.hidden_size, device=device, dtype=dtype) * scale
        assert torch.equal(moe.forward(rows.clone()), Qwen4ExpMoE.forward(plain, rows.clone()))


@requires_cuda
@pytest.mark.parametrize("first_n, second_n, width", [(1280, 512, 2560), (96, 37, 640), (12, 7, 10240)])
def test_paired_decode_gemv_matches_separate_calls_with_distinct_strides(first_n, second_n, width):
    from kernel_inference.kernel.triton.decode_gemv import decode_gemv, decode_gemv_pair

    gen = torch.Generator(device="cuda").manual_seed(29)
    first = torch.randn(first_n, width + 8, generator=gen, device="cuda", dtype=torch.bfloat16)[:, :width]
    second = torch.randn(second_n, width + 12, generator=gen, device="cuda", dtype=torch.bfloat16)[:, :width]
    for scale in (0.01, 1.0, 30.0):
        x = (torch.randn(1, width, generator=gen, device="cuda") * scale).bfloat16()
        expected = torch.cat([decode_gemv(x, first), decode_gemv(x, second)], dim=1)
        assert torch.equal(decode_gemv_pair(x, first, second), expected)


@requires_cuda
@pytest.mark.parametrize("hidden, topk", [(2560, 10), (64, 2)])
def test_sum_gate_mul_add_is_bit_identical_to_the_pair(hidden, topk):
    from kernel_inference.kernel.moe_impl import moe_sum_reduce_triton
    from kernel_inference.kernel.triton.moe_shared_gate import shared_gate_mul_add, sum_gate_mul_add

    gen = torch.Generator(device="cuda").manual_seed(16)
    for scale in (0.01, 1.0, 30.0):
        routes = (torch.randn(1, topk, hidden, generator=gen, device="cuda") * scale).bfloat16()
        shared = (torch.randn(1, hidden, generator=gen, device="cuda") * scale).bfloat16()
        gate = torch.rand(1, generator=gen, device="cuda")
        routed = torch.empty(1, hidden, device="cuda", dtype=torch.bfloat16)
        moe_sum_reduce_triton(routes, routed)
        assert torch.equal(sum_gate_mul_add(routes, shared, gate), shared_gate_mul_add(routed, shared, gate))


def _named_ops(op, prefix=""):
    for name, child in vars(op).items():
        if isinstance(child, BaseOP):
            path = f"{prefix}{name}"
            yield path, child
            yield from _named_ops(child, path + ".")
        elif name == "op_list":
            for i, item in enumerate(child):
                yield from _named_ops(item, f"{prefix}{i}.")


# --------------------------------------------------------------------------------------
# PLE
# --------------------------------------------------------------------------------------


def _hf_shift_right(tokens, shift, eos):
    if shift == 0:
        return tokens
    batch, seq_len = tokens.shape
    positions = torch.arange(seq_len)
    eos_positions = torch.where(tokens == eos, positions, torch.full_like(positions, -1))
    previous = torch.cummax(eos_positions, dim=1).values
    previous = torch.cat([eos_positions.new_full((batch, 1), -1), previous[:, :-1]], dim=1)
    in_segment = positions.unsqueeze(0) - (previous + 1)
    source = positions - shift
    shifted = tokens.gather(1, source.clamp_min(0).unsqueeze(0).expand(batch, -1))
    valid = (in_segment >= shift) & (source.unsqueeze(0) >= 0)
    return torch.where(valid, shifted, tokens.new_full((), eos))


def _hf_ngram_ids(tokens, context, args, multipliers, sizes, offsets):
    """HF Qwen4ExpTextNGramEmbedding id computation over a dense [B, L] batch."""
    history = torch.cat([context, tokens], dim=-1)
    shifted = [_hf_shift_right(history, s, args.ngram_boundary_token_id) for s in range(args.ngram_size)]
    blocks = []
    for ngram in range(2, args.ngram_size + 1):
        start = (ngram - 2) * args.heads_per_ngram
        end = start + args.heads_per_ngram
        mixed = shifted[0] * multipliers[0]
        for position in range(1, ngram):
            mixed = torch.bitwise_xor(mixed, shifted[position] * multipliers[position])
        ids = torch.remainder(mixed.unsqueeze(-1), sizes[start:end].view(1, 1, -1))
        blocks.append(ids + offsets[start:end].view(1, 1, -1))
    return torch.cat(blocks, dim=-1)[:, -tokens.shape[1] :]


def _ragged(sequences, contexts, args, device="cpu"):
    """Ragged PLEMetadata (prefill) for a list of per-request token lists."""
    lens = [len(s) for s in sequences]
    cu = torch.tensor([0, *lens], dtype=torch.int64).cumsum(0)
    return PLEMetadata(
        input_ids=torch.tensor([t for s in sequences for t in s], dtype=torch.int64, device=device),
        cu_seqlens=cu.to(device),
        seq_lens=tuple(lens),
        ngram_context=torch.tensor(contexts, dtype=torch.int64, device=device),
        state_slots=torch.arange(len(sequences), dtype=torch.int64, device=device),
        fresh_slots=None,
        is_decode=False,
    )


def _make_ple(config, seed: int = 3, rows: int = 4096):
    args = config.qwen4_args
    gen = torch.Generator().manual_seed(seed)
    layer = PLELayer(config, args.ple_layer_ids[0])
    _fill(layer, gen)
    multipliers, sizes, offsets = hash_constants(args)
    layer.ple_embedding.layer_multipliers.copy_(multipliers)
    layer.ple_embedding.ngram_heads_vocab_sizes.copy_(sizes)
    layer.ple_embedding.ngram_heads_offsets.copy_(offsets)
    table = torch.randn(rows, args.ngram_head_dim, generator=gen) * 0.05
    layer.ple_embedding.attach_table(GpuResidentTable(table, dtype=torch.float32))
    return layer, (multipliers, sizes, offsets)


def test_ple_hash_matches_hf():
    """Ragged hash ids vs the HF dense reference, including eos inside and at the start of a request."""
    config = _config()
    args = config.qwen4_args
    layer, (multipliers, sizes, offsets) = _make_ple(config)

    sequences = [[3, 4, EOS, 5, 6], [EOS, 11, 12], [9]]
    contexts = [[EOS, EOS], [21, 22], [EOS, 31]]
    meta = _ragged(sequences, contexts, args)
    got = layer.ple_embedding.row_ids(meta)

    offset = 0
    for tokens, context in zip(sequences, contexts):
        ref = _hf_ngram_ids(
            torch.tensor([tokens]),
            torch.tensor([context]),
            args,
            multipliers,
            sizes,
            offsets,
        )[0]
        assert torch.equal(got[offset : offset + len(tokens)], ref)
        offset += len(tokens)
    # sequences[0][3] sits right after the boundary token, so its window is cut to eos padding
    after_eos = layer.ple_embedding.row_ids(_ragged([[5]], [[EOS, EOS]], args))[0]
    with_history = layer.ple_embedding.row_ids(_ragged([[5]], [[3, 4]], args))[0]
    assert torch.equal(got[3], after_eos)
    assert not torch.equal(got[3], with_history)


def test_ple_forward_matches_hf():
    """Full PLE forward (fp32) against the HF gate/norm chain and an explicit conv tap sum."""
    torch.manual_seed(4)
    config = _config()
    args = config.qwen4_args
    layer, (multipliers, sizes, offsets) = _make_ple(config)
    hidden, hc = args.hidden_size, args.hc_count

    sequences = [[3, 4, EOS, 5, 6, 8], [2, EOS, 11, 12, 13, 14]]
    contexts = [[EOS, EOS], [21, 22]]
    meta = _ragged(sequences, contexts, args)
    total = sum(len(s) for s in sequences)
    R = torch.randn(total, args.ple_state_width)
    states = torch.randn(len(sequences), args.ple_state_width, args.ple_conv_state_len) * 0.1
    got = layer.forward(R, batch=None, meta=meta, conv_states=states.clone())

    offset = 0
    for i, (tokens, context) in enumerate(zip(sequences, contexts)):
        ids = _hf_ngram_ids(
            torch.tensor([tokens]), torch.tensor([context]), args, multipliers, sizes, offsets
        )[0]
        embed = layer.ple_embedding.table.weight[ids.reshape(-1)].view(len(tokens), -1)
        key = _group_norm(
            F.linear(embed, layer.key_proj.weight), layer.norm_key.weight, config.rms_norm_eps, hc
        ).unflatten(-1, (hc, hidden))
        value = F.linear(embed, layer.value_proj.weight)
        rows = R[offset : offset + len(tokens)]
        query = _group_norm(
            rows, layer.norm_query.weight, config.rms_norm_eps, hc
        ).unflatten(-1, (hc, hidden))
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(hidden)
        gate = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
        gated = (gate * value.unsqueeze(-2)).flatten(-2)
        normed = _group_norm(gated, layer.norm_conv.weight, config.rms_norm_eps, hc)
        history = torch.cat([states[i], normed.transpose(0, 1)], dim=-1)
        taps = sum(
            layer.conv1d.weight[:, 0, k].unsqueeze(0)
            * history.transpose(0, 1)[k * args.ple_conv_dilation :][: len(tokens)]
            for k in range(args.ple_conv_kernel_size)
        )
        ref = gated + F.silu(taps)
        assert torch.allclose(got[offset : offset + len(tokens)], ref, rtol=1e-4, atol=1e-5)
        offset += len(tokens)


def _fresh_ctx(**fields):
    import kernel_inference.core as core
    from kernel_inference.core import Context, set_global_ctx

    core._GLOBAL_CTX = None  # test-only: each scenario builds its own ctx
    ctx = Context(page_size=64)
    for name, value in fields.items():
        setattr(ctx, name, value)
    set_global_ctx(ctx)
    return ctx


def _plus_one_rmsnorm(x, weight, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * (1.0 + weight.float())).type_as(x)


def _hf_rope(x, positions, rotary_dim, base):
    """HF apply_rotary_pos_emb on [T, H, D], rotating only the first rotary_dim dims."""
    inv = 1.0 / (
        base ** (torch.arange(0, rotary_dim, 2, device=x.device, dtype=torch.float32) / rotary_dim)
    )
    freqs = positions.float().unsqueeze(-1) * inv
    cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).unsqueeze(1)
    sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).unsqueeze(1)
    rot = x[..., :rotary_dim].float()
    half = rotary_dim // 2
    rotated = torch.cat([-rot[..., half:], rot[..., :half]], dim=-1)
    out = (rot * cos + rotated * sin).type_as(x)
    return torch.cat([out, x[..., rotary_dim:]], dim=-1)


def _hf_attention(x, attn, config, positions):
    """HF Qwen4ExpTextAttention with a dense causal mask (QSA selects every block at this length)."""
    num_q, num_kv, dim = attn.num_q, attn.num_kv, attn.head_dim
    qkv = F.linear(x, attn.qkv_proj.weight)
    qg, k, v = qkv.split(attn._qkv_split, dim=-1)
    qg = qg.view(-1, num_q, dim * 2)
    q, gate = qg[..., :dim], qg[..., dim:].reshape(-1, num_q * dim)
    q = _hf_rope(_plus_one_rmsnorm(q, attn.q_norm.weight, config.rms_norm_eps), positions,
                 config.rotary_config.rotary_dim, config.rotary_config.base)
    k = _hf_rope(
        _plus_one_rmsnorm(k.view(-1, num_kv, dim), attn.k_norm.weight, config.rms_norm_eps),
        positions, config.rotary_config.rotary_dim, config.rotary_config.base,
    )
    v = v.view(-1, num_kv, dim)
    rep = num_q // num_kv
    scores = torch.einsum("qhd,khd->hqk", q.float(), k.repeat_interleave(rep, 1).float())
    scores = scores * dim**-0.5
    mask = torch.arange(x.shape[0], device=x.device) > positions.unsqueeze(-1)
    out = torch.einsum(
        "hqk,khd->qhd", scores.masked_fill(mask, float("-inf")).softmax(-1),
        v.repeat_interleave(rep, 1).float(),
    ).to(x.dtype)
    return F.linear(out.reshape(-1, num_q * dim) * torch.sigmoid(gate), attn.o_proj.weight)


@requires_cuda
def test_qsa_layer_matches_hf_dense():
    """The QSA layer under the dense oracle backend equals HF attention, and freezes what the indexer hands the backend."""
    from kernel_inference.models.qwen4_exp.attention import Qwen4ExpAttention, TorchDenseQSAReference
    from kernel_inference.utils.torch_utils import torch_dtype

    torch.manual_seed(6)
    config = _config()
    device, dtype = torch.device("cuda"), torch.bfloat16
    with torch.device(device), torch_dtype(dtype):
        attn = Qwen4ExpAttention(config, layer_id=3)
    _fill(attn, torch.Generator(device=device).manual_seed(7))

    seq_len = 24
    x = (torch.randn(seq_len, config.hidden_size, device=device, dtype=dtype) * 0.5)
    positions = torch.arange(seq_len, device=device, dtype=torch.int64)
    req = SimpleNamespace(extend_len=seq_len, cached_len=0, table_idx=1)
    batch = SimpleNamespace(
        padded_reqs=[req], reqs=[req], positions=positions, get_attn_positions=lambda: positions
    )

    backend = TorchDenseQSAReference(config, num_slots=4, max_len=64, device=device, dtype=dtype)
    _fresh_ctx(attn_backend=backend)
    ref = _hf_attention(x, attn, config, positions)
    got = attn.forward(x, batch)
    assert torch.allclose(got.float(), ref.float(), rtol=2e-2, atol=2e-2)

    index = attn.indexer.forward(x)
    args = config.qwen4_args
    raw = F.linear(x, attn.indexer.index_qk_proj.weight)
    assert index.q.shape == (seq_len, args.index_n_heads, args.index_head_dim)
    assert index.k.shape == (seq_len, args.index_head_dim)
    assert torch.equal(index.q.reshape(seq_len, -1), raw[:, : args.index_n_heads * args.index_head_dim])
    assert torch.equal(index.k, raw[:, args.index_n_heads * args.index_head_dim :])
    assert index.q_norm_weight.data_ptr() == attn.indexer.q_layernorm.weight.data_ptr()


class _StubLinearMixer(BaseOP):
    """Stands in for the GDN layer; same [T, hidden] -> [T, hidden] shape."""

    def __init__(self, config, layer_id, prefix=""):
        self.out_proj = LinearReplicated(config.hidden_size, config.hidden_size, has_bias=False)

    def forward(self, x):
        return self.out_proj.forward(x)


@pytest.mark.parametrize("prefill", [False, True])
def test_shadow_predictor_reads_residual_before_attention(prefill):
    from kernel_inference.models.qwen4_exp.model import Qwen4ExpDecoderLayer

    forecasts = []
    mixer = SimpleNamespace(mix=lambda x: (x * 2, None),
                            combine=lambda x, y, inject: x + y)
    layer = SimpleNamespace(ple=None, _layer_id=0, _is_linear=True,
        expert_predictor=SimpleNamespace(begin_from_residual=lambda i, x, m: forecasts.append(m.mix(x)[0].clone())),
        attn_hyper_connection=mixer, mlp_hyper_connection=mixer,
        linear_attn=SimpleNamespace(forward=lambda x: x),
        mlp=SimpleNamespace(forward=lambda x: x))
    hidden = torch.ones(1, 4)
    output = Qwen4ExpDecoderLayer.forward(layer, hidden, SimpleNamespace(is_prefill=prefill))
    torch.testing.assert_close(output, torch.full_like(hidden, 9))
    if prefill:
        assert forecasts == []
    else:
        torch.testing.assert_close(forecasts[0], hidden * 2)


@requires_cuda
@pytest.mark.parametrize("rows", [1, 3])
def test_predictor_forecast_mix_matches_model_mixer(tmp_path, rows):
    from kernel_inference.moe.qwen4_predictor import Qwen4Predictor
    from kernel_inference.utils.torch_utils import torch_dtype

    config = _config()
    device, dtype = torch.device("cuda"), torch.bfloat16
    with torch.device(device), torch_dtype(dtype):
        mixer = GatedResidual(config)
    _fill(mixer, torch.Generator(device=device).manual_seed(5), scale=0.2)
    path = tmp_path / "qwen-predictor.pt"
    torch.save(dict(format_version=1, architecture="warm-router-linear",
        config=dict(hidden_size=config.hidden_size, num_experts=config.num_experts, num_layers=1),
        trace_metadata=dict(model=str(tmp_path), capture_location=Qwen4Predictor.capture_location, top_k=2),
        state_dict=dict(router_weight=torch.zeros(1, config.num_experts, config.hidden_size),
                        router_bias=torch.zeros(1, config.num_experts))), path)
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=SimpleNamespace(
        hidden_size=config.hidden_size, num_experts=config.num_experts, top_k=2)))
    predictor = Qwen4Predictor(path, [layer], device, model_path=tmp_path, k=2)
    R = torch.randn(rows, config.qwen4_args.ple_state_width, device=device, dtype=dtype)
    forecast = predictor.forecast_mix(mixer, R)
    assert predictor.mix_buffers, "the GEMV fast path must run for bf16 mixer weights"
    torch.testing.assert_close(forecast, mixer.mix(R)[0], rtol=2e-2, atol=2e-2)


@requires_cuda
@pytest.mark.parametrize("prediction", [False, True])
def test_shared_expert_gate_fusion_matches_eager(tmp_path, prediction):
    """Qwen4ExpMoE only swaps qwen3_5's gemv+sigmoid+mul+add gate chain for two triton kernels."""
    from kernel_inference.models.qwen3_5_moe.moe import Qwen3_5MoE
    from kernel_inference.models.qwen4_exp.moe import Qwen4ExpMoE
    from kernel_inference.utils.torch_utils import torch_dtype

    config = _config()
    device, dtype = torch.device("cuda"), torch.bfloat16
    with torch.device(device), torch_dtype(dtype):
        moe = Qwen4ExpMoE(config, 0)
    _fill(moe, torch.Generator(device=device).manual_seed(21), scale=0.2)
    _fresh_ctx(_batch=SimpleNamespace(is_prefill=not prediction))

    x = torch.randn(6, config.hidden_size, device=device, dtype=dtype) * 0.5
    if prediction:
        from kernel_inference.moe.qwen4_predictor import Qwen4Predictor

        path = tmp_path / "qwen-predictor.pt"
        torch.save(dict(format_version=1, architecture="warm-router-linear",
            config=dict(hidden_size=config.hidden_size, num_experts=config.num_experts, num_layers=1),
            trace_metadata=dict(model=str(tmp_path), capture_location=Qwen4Predictor.capture_location,
                                top_k=moe.experts.top_k),
            state_dict=dict(router_weight=moe.gate.weight.detach().cpu().float()[None],
                            router_bias=torch.zeros(1, config.num_experts))), path)
        predictor = Qwen4Predictor(path, [SimpleNamespace(mlp=moe)], device,
                                  model_path=tmp_path, k=moe.experts.top_k)
        predictor.batch(SimpleNamespace(size=6))
        moe.experts.expert_predictor = predictor
        predictor.begin(0, x)
    fused = moe.forward(x.clone())
    if prediction:
        assert predictor.statistics()["samples"] == 6
        assert not predictor.predictions
    eager = Qwen3_5MoE.forward(moe, x.clone())

    routed = moe.experts.forward(hidden_states=x.clone(), router_logits=moe.gate.forward(x))
    gate = torch.sigmoid(x.float() @ moe.shared_expert_gate.weight.float().view(-1))
    ref = routed.float() + gate.unsqueeze(1) * moe.shared_expert.forward(x).float()

    assert fused.shape == x.shape and fused.dtype == dtype
    torch.testing.assert_close(fused, eager, rtol=2e-2, atol=2e-2)
    # The fused gate stays in fp32 where the eager chain rounds the scalar to bf16.
    assert (fused.float() - ref).abs().max() <= (eager.float() - ref).abs().max()


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("num_tokens,hidden", [(1, 2560), (7, 640)])
def test_shared_gate_kernels_match_torch(num_tokens, hidden, dtype):
    """Shipping hidden size for the two shared-gate kernels, against the torch chain they replace."""
    from kernel_inference.kernel.triton.moe_shared_gate import shared_gate_mul_add, shared_gate_sigmoid

    gen = torch.Generator(device="cuda").manual_seed(hidden + num_tokens)
    kw = {"generator": gen, "device": "cuda", "dtype": dtype}
    x = torch.randn(num_tokens, hidden, **kw)
    weight = torch.randn(1, hidden, **kw) * 0.05
    shared = torch.randn(num_tokens, hidden, **kw)
    routed = torch.randn(num_tokens, hidden, **kw)

    fused = shared_gate_mul_add(routed, shared, shared_gate_sigmoid(x, weight.view(-1)))
    eager = routed + shared * torch.sigmoid(F.linear(x, weight))
    ref = routed.float() + shared.float() * torch.sigmoid(x.float() @ weight.float().view(-1))[:, None]

    assert fused.dtype == dtype and fused.shape == routed.shape
    torch.testing.assert_close(fused, eager, rtol=2e-2, atol=2e-2)
    assert (fused.float() - ref).abs().max() <= (eager.float() - ref).abs().max() + 1e-6


@requires_cuda
def test_decoder_stack_prefill_and_decode(monkeypatch):
    """Ragged bs=3 prefill then a bs=3 decode step through the whole model with dummy weights."""
    from kernel_inference.kvcache.linear_state_pool import LinearStatePool
    from kernel_inference.models.qwen4_exp import model as model_module
    from kernel_inference.models.qwen4_exp.attention import TorchDenseQSAReference
    from kernel_inference.models.qwen4_exp.ple import GpuResidentTable
    from kernel_inference.utils.torch_utils import torch_dtype

    torch.manual_seed(8)
    config = _config()
    args = config.qwen4_args
    device, dtype = torch.device("cuda"), torch.bfloat16
    monkeypatch.setattr(model_module, "build_linear_mixer", _StubLinearMixer)

    with torch.device(device), torch_dtype(dtype):
        model = model_module.Qwen4ExpForCausalLM(config)
    gen = torch.Generator(device=device).manual_seed(9)
    _fill(model, gen)
    multipliers, sizes, offsets = hash_constants(args)
    table = torch.randn(4096, args.ngram_head_dim, generator=gen, device=device, dtype=dtype) * 0.05
    for ple in model.model.ple_layers:
        ple.ple_embedding.layer_multipliers.copy_(multipliers)
        ple.ple_embedding.ngram_heads_vocab_sizes.copy_(sizes)
        ple.ple_embedding.ngram_heads_offsets.copy_(offsets)
        ple.ple_embedding.attach_table(GpuResidentTable(table, dtype=dtype))

    num_slots, max_len = 4, 64
    pool = LinearStatePool(
        config.linear_attention_group(), num_slots, dtype, device,
        slot_states=config.slot_states,
    )
    prompts = [[3, 4, EOS, 5, 6, 8], [2, EOS, 11, 12], [9, 10, 11, 12, 13]]
    ctx = _fresh_ctx(
        attn_backend=TorchDenseQSAReference(config, num_slots, max_len, device, dtype),
        linear_state_pool=pool,
    )
    reqs = [
        SimpleNamespace(
            extend_len=len(p), cached_len=0, table_idx=i + 1, linear_slot_idx=None,
            input_ids=torch.tensor(p, dtype=torch.int64),
        )
        for i, p in enumerate(prompts)
    ]
    flat = [t for p in prompts for t in p]
    last = torch.tensor(
        [sum(len(p) for p in prompts[: i + 1]) - 1 for i in range(len(prompts))], device=device
    )
    positions = torch.cat([torch.arange(len(p)) for p in prompts]).to(device)
    batch = SimpleNamespace(
        padded_reqs=reqs, reqs=reqs, size=len(reqs), is_prefill=True, is_decode=False,
        input_ids=torch.tensor(flat, dtype=torch.int64, device=device),
        positions=positions, get_attn_positions=lambda: positions, mm_embeds=None,
        attn_metadata=SimpleNamespace(get_last_indices=lambda bs: last[:bs]),
    )
    with ctx.forward_batch(batch):
        logits = model.forward()
    assert logits.shape == (len(prompts), config.vocab_size)
    assert torch.isfinite(logits.float()).all()

    for r, p in zip(reqs, prompts):
        r.cached_len = len(p)
        r.extend_len = 1
        r.input_ids = torch.cat([r.input_ids, torch.tensor([14], dtype=torch.int64)])
    decode_positions = torch.tensor([len(p) for p in prompts], dtype=torch.int64, device=device)
    decode = SimpleNamespace(
        padded_reqs=reqs, reqs=reqs, size=len(reqs), is_prefill=False, is_decode=True,
        input_ids=torch.tensor([14] * len(reqs), dtype=torch.int64, device=device),
        positions=decode_positions, get_attn_positions=lambda: decode_positions, mm_embeds=None,
        attn_metadata=None,
    )
    with ctx.forward_batch(decode):
        decode_logits = model.forward()
    assert decode_logits.shape == (len(prompts), config.vocab_size)
    assert torch.isfinite(decode_logits.float()).all()
