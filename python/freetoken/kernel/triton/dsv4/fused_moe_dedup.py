"""DS-FP4 routed-expert decode for several rows (MTP verify): one program per distinct cache slot and N block
dequantizes each weight tile once and applies it to every row routed to that slot. Per row the loads, products
and K reduction are those of fused_moe._decode_dsfp4_moe_kernel, so the output bits are the same."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

@triton.jit
def _dedup_kernel(a_ptr, packed_ptr, scale_ptr, c_ptr, tw_ptr, slots_ptr, leader_ptr, member_ptr, lut_ptr,
                  N, K, stride_am, stride_pe, stride_pn, stride_se, stride_sn, stride_cr,
                  T: tl.constexpr, TP: tl.constexpr, TOP_K: tl.constexpr, BLOCK_SIZE_N: tl.constexpr,
                  BLOCK_SIZE_KB: tl.constexpr, A_ROW_IS_ROUTE: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr,
                  compute_type: tl.constexpr):
    r = tl.program_id(0)
    nb = tl.program_id(1)
    if tl.load(leader_ptr + r) != r:
        return
    slot = tl.load(slots_ptr + r).to(tl.int64)
    slot_ok = slot >= 0
    slot = tl.where(slot_ok, slot, 0)
    offs_n = nb * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    n_mask = offs_n < N
    NB: tl.constexpr = BLOCK_SIZE_KB // 16
    offs_kb = tl.arange(0, BLOCK_SIZE_KB)
    offs_nb = tl.arange(0, NB)
    packed_slot = packed_ptr + slot * stride_pe
    scale_slot = scale_ptr + slot * stride_se
    m0 = tl.load(member_ptr + r * TP + 0) if TP > 0 else -1
    acc0 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    m1 = tl.load(member_ptr + r * TP + 1) if TP > 1 else -1
    acc1 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    m2 = tl.load(member_ptr + r * TP + 2) if TP > 2 else -1
    acc2 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    m3 = tl.load(member_ptr + r * TP + 3) if TP > 3 else -1
    acc3 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    m4 = tl.load(member_ptr + r * TP + 4) if TP > 4 else -1
    acc4 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    m5 = tl.load(member_ptr + r * TP + 5) if TP > 5 else -1
    acc5 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    m6 = tl.load(member_ptr + r * TP + 6) if TP > 6 else -1
    acc6 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    m7 = tl.load(member_ptr + r * TP + 7) if TP > 7 else -1
    acc7 = tl.zeros((BLOCK_SIZE_N,), dtype=tl.float32)
    for kb_start in range(0, tl.where(slot_ok, (K // 2) // BLOCK_SIZE_KB, 0)):
        byte_idx = kb_start * BLOCK_SIZE_KB + offs_kb
        bytes_ = tl.load(packed_slot + offs_n[:, None] * stride_pn + byte_idx[None, :], mask=n_mask[:, None], other=0).to(tl.int32)
        b_lo = tl.load(lut_ptr + (bytes_ & 0xF))
        b_hi = tl.load(lut_ptr + ((bytes_ >> 4) & 0xF))
        sblk = kb_start * NB + offs_nb
        codes = tl.load(scale_slot + offs_n[:, None] * stride_sn + sblk[None, :], mask=n_mask[:, None], other=0).to(tl.float32)
        sc = tl.exp2(codes - 127.0)
        b_lo = tl.reshape(tl.reshape(b_lo, (BLOCK_SIZE_N, NB, 16)) * sc[:, :, None], (BLOCK_SIZE_N, BLOCK_SIZE_KB))
        b_hi = tl.reshape(tl.reshape(b_hi, (BLOCK_SIZE_N, NB, 16)) * sc[:, :, None], (BLOCK_SIZE_N, BLOCK_SIZE_KB))
        if TP > 0:
            if m0 >= 0:
                ab = a_ptr + ((m0) if A_ROW_IS_ROUTE else 0) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc0 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc0 += tl.sum(b_hi * a_hi[None, :], axis=1)
        if TP > 1:
            if m1 >= 0:
                ab = a_ptr + ((m1) if A_ROW_IS_ROUTE else 1) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc1 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc1 += tl.sum(b_hi * a_hi[None, :], axis=1)
        if TP > 2:
            if m2 >= 0:
                ab = a_ptr + ((m2) if A_ROW_IS_ROUTE else 2) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc2 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc2 += tl.sum(b_hi * a_hi[None, :], axis=1)
        if TP > 3:
            if m3 >= 0:
                ab = a_ptr + ((m3) if A_ROW_IS_ROUTE else 3) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc3 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc3 += tl.sum(b_hi * a_hi[None, :], axis=1)
        if TP > 4:
            if m4 >= 0:
                ab = a_ptr + ((m4) if A_ROW_IS_ROUTE else 4) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc4 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc4 += tl.sum(b_hi * a_hi[None, :], axis=1)
        if TP > 5:
            if m5 >= 0:
                ab = a_ptr + ((m5) if A_ROW_IS_ROUTE else 5) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc5 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc5 += tl.sum(b_hi * a_hi[None, :], axis=1)
        if TP > 6:
            if m6 >= 0:
                ab = a_ptr + ((m6) if A_ROW_IS_ROUTE else 6) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc6 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc6 += tl.sum(b_hi * a_hi[None, :], axis=1)
        if TP > 7:
            if m7 >= 0:
                ab = a_ptr + ((m7) if A_ROW_IS_ROUTE else 7) * stride_am
                a_lo = tl.load(ab + 2 * byte_idx).to(tl.float32)
                a_hi = tl.load(ab + 2 * byte_idx + 1).to(tl.float32)
                acc7 += tl.sum(b_lo * a_lo[None, :], axis=1)
                acc7 += tl.sum(b_hi * a_hi[None, :], axis=1)
    if TP > 0:
        if m0 >= 0:
            o = acc0
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m0)
            tl.store(c_ptr + m0 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)
    if TP > 1:
        if m1 >= 0:
            o = acc1
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m1)
            tl.store(c_ptr + m1 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)
    if TP > 2:
        if m2 >= 0:
            o = acc2
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m2)
            tl.store(c_ptr + m2 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)
    if TP > 3:
        if m3 >= 0:
            o = acc3
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m3)
            tl.store(c_ptr + m3 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)
    if TP > 4:
        if m4 >= 0:
            o = acc4
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m4)
            tl.store(c_ptr + m4 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)
    if TP > 5:
        if m5 >= 0:
            o = acc5
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m5)
            tl.store(c_ptr + m5 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)
    if TP > 6:
        if m6 >= 0:
            o = acc6
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m6)
            tl.store(c_ptr + m6 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)
    if TP > 7:
        if m7 >= 0:
            o = acc7
            if MUL_ROUTED_WEIGHT:
                o = o * tl.load(tw_ptr + m7)
            tl.store(c_ptr + m7 * stride_cr + offs_n, o.to(compute_type), mask=n_mask)

def plan(slots):
    T, k = slots.shape
    TP = max(1, triton.next_power_of_2(T))
    flat = slots.reshape(-1)
    eq = flat[:, None] == flat[None, :]                                    # [R, R]
    leader = eq.int().argmax(1).to(torch.int32)
    rows = eq.view(T * k, T, k)
    has = rows.any(2)
    member = torch.where(has, torch.arange(T, device=slots.device)[None, :] * k + rows.int().argmax(2), -1)
    member = torch.nn.functional.pad(member, (0, TP - T), value=-1).to(torch.int32).contiguous()
    return leader, member, TP

def dedup_decode(a, pk, sc, slots, tw, *, a_row_is_route, mul, lut):
    T, k = slots.shape
    N, K = pk.shape[1], pk.shape[2] * 2
    leader, member, TP = plan(slots)
    out = torch.empty((T, k, N), dtype=a.dtype, device=a.device)
    tw = tw if tw is not None else out.new_empty(1, dtype=torch.float32)
    s8 = sc.view(torch.uint8)
    _dedup_kernel[(T * k, triton.cdiv(N, 16))](a, pk, s8, out, tw.reshape(-1).contiguous(), slots.reshape(-1).contiguous(), leader, member, lut,
        N, K, a.stride(0), pk.stride(0), pk.stride(1), s8.stride(0), s8.stride(1), out.stride(1),
        T=T, TP=TP, TOP_K=k, BLOCK_SIZE_N=16, BLOCK_SIZE_KB=128, A_ROW_IS_ROUTE=a_row_is_route,
        MUL_ROUTED_WEIGHT=mul, compute_type=tl.bfloat16 if a.dtype == torch.bfloat16 else tl.float16, num_warps=2)
    return out
