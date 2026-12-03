"""Exact attention of the special (CLS / register) queries over all keys, split along the key axis.

One program per (batch * head, key chunk) computes a partial online softmax; a second kernel merges the chunks. With a
single chunk, ``_special_final_kernel`` does both in one program.
"""
from __future__ import annotations

import torch
from torch import Tensor

import triton
import triton.language as tl

from ._utils import LOG2E, num_sms as _num_sms


@triton.jit
def _special_partial_kernel(
    q_ptr, k_ptr, v_ptr, m_ptr, l_ptr, acc_ptr,
    sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n,
    H, KEYS, CHUNK, qk_scale,
    S: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr,
    SPLITS: tl.constexpr, IEEE: tl.constexpr,
):
    """Partial online softmax of the S special queries over one chunk of the key sequence."""
    bh = tl.program_id(0)
    sp = tl.program_id(1)
    b = (bh // H).to(tl.int64)          # int64: b * stride overflows int32 beyond ~2e9 elements (8192 px, batch >= 4)
    h = (bh % H).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dmask = d < D
    qi = tl.arange(0, BLOCK_Q)
    q = tl.load(q_ptr + b * sq_b + h * sq_h + qi[:, None] * sq_n + d[None, :],
                mask=(qi[:, None] < S) & dmask[None, :], other=0.0)
    m_i = tl.full((BLOCK_Q,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)
    start = sp * CHUNK
    stop = tl.minimum(start + CHUNK, KEYS)
    for n0 in range(start, stop, BLOCK_N):
        tk = n0 + tl.arange(0, BLOCK_N)
        kmask = tk < stop
        mask = kmask[:, None] & dmask[None, :]
        k = tl.load(k_ptr + b * sk_b + h * sk_h + tk[:, None] * sk_n + d[None, :], mask=mask, other=0.0)
        v = tl.load(v_ptr + b * sv_b + h * sv_h + tk[:, None] * sv_n + d[None, :], mask=mask, other=0.0)
        if IEEE:
            s = tl.dot(q, tl.trans(k), input_precision="ieee") * qk_scale
        else:
            s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(kmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        if IEEE:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    base = (bh * SPLITS + sp) * BLOCK_Q
    tl.store(m_ptr + base + qi, m_i)
    tl.store(l_ptr + base + qi, l_i)
    tl.store(acc_ptr + (base + qi[:, None]) * BLOCK_D + d[None, :], acc)

@triton.jit
def _special_combine_kernel(
    m_ptr, l_ptr, acc_ptr, o_ptr, so_b, so_h, so_n, H,
    S: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, SPLITS: tl.constexpr,
):
    bh = tl.program_id(0)
    b = (bh // H).to(tl.int64)          # int64: b * stride overflows int32 beyond ~2e9 elements (8192 px, batch >= 4)
    h = (bh % H).to(tl.int64)
    sp = tl.arange(0, SPLITS)
    qi = tl.arange(0, BLOCK_Q)
    d = tl.arange(0, BLOCK_D)
    base = (bh * SPLITS + sp[:, None]) * BLOCK_Q + qi[None, :]               # [SPLITS, BLOCK_Q]
    m = tl.load(m_ptr + base)
    l = tl.load(l_ptr + base)
    big = tl.max(m, 0)                                                         # [BLOCK_Q]
    big = tl.where(big == float("-inf"), 0.0, big)
    w = tl.exp2(m - big[None, :])
    total = tl.sum(l * w, 0)
    acc = tl.load(acc_ptr + base[:, :, None] * BLOCK_D + d[None, None, :])     # [SPLITS, BLOCK_Q, BLOCK_D]
    out = tl.sum(acc * w[:, :, None], 0) / total[:, None]
    tl.store(o_ptr + b * so_b + h * so_h + qi[:, None] * so_n + d[None, :], out,
             mask=(qi[:, None] < S) & (d[None, :] < D))

@triton.jit
def _special_final_kernel(
    q_ptr, k_ptr, v_ptr, o_ptr,
    sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, sv_b, sv_h, sv_n, so_b, so_h, so_n,
    H, KEYS, qk_scale,
    S: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """Exact attention of the S special queries of one (batch, head) over ALL keys in one program; normalised result stored through ``o``'s strides."""
    bh = tl.program_id(0)
    b = (bh // H).to(tl.int64)
    h = (bh % H).to(tl.int64)
    d = tl.arange(0, BLOCK_D)
    dmask = d < D
    qi = tl.arange(0, BLOCK_Q)
    q = tl.load(q_ptr + b * sq_b + h * sq_h + qi[:, None] * sq_n + d[None, :], mask=(qi[:, None] < S) & dmask[None, :], other=0.0)
    m_i = tl.full((BLOCK_Q,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_Q,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)
    for n0 in range(0, KEYS, BLOCK_N):
        tk = n0 + tl.arange(0, BLOCK_N)
        kmask = tk < KEYS
        mask = kmask[:, None] & dmask[None, :]
        k = tl.load(k_ptr + b * sk_b + h * sk_h + tk[:, None] * sk_n + d[None, :], mask=mask, other=0.0)
        v = tl.load(v_ptr + b * sv_b + h * sv_h + tk[:, None] * sv_n + d[None, :], mask=mask, other=0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        s = tl.where(kmask[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(o_ptr + b * so_b + h * so_h + qi[:, None] * so_n + d[None, :], out, mask=(qi[:, None] < S) & dmask[None, :])


def special_splits(batch_heads: int, keys: int, device) -> int:
    """Number of key-axis splits for the special queries (1 = single-program kernel)."""
    return triton.next_power_of_2(max(1, min(32, (2 * _num_sms(device)) // max(batch_heads, 1), keys // 512)))


def special_attention_into(qs: Tensor, k: Tensor, v: Tensor, out: Tensor, splits: int | None = None, block_n: int = 64) -> Tensor:
    """Exact attention of the S special queries over all keys, written into ``out`` (any strides, ``[B, H, S, D]``)."""
    b, h, s_q, d = qs.shape
    keys = k.shape[2]
    block_q = max(16, triton.next_power_of_2(s_q))
    block_d = triton.next_power_of_2(d)
    if splits is None:
        splits = special_splits(b * h, keys, qs.device)
    if splits == 1:
        _special_final_kernel[(b * h,)](
            qs, k, v, out,
            qs.stride(0), qs.stride(1), qs.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
            out.stride(0), out.stride(1), out.stride(2), h, keys, (d ** -0.5) * LOG2E,
            S=s_q, D=d, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_N=block_n, num_warps=4, num_stages=3,
        )
        return out
    chunk = triton.cdiv(keys, splits)
    m = torch.empty((b * h, splits, block_q), device=qs.device, dtype=torch.float32)
    l = torch.empty_like(m)
    acc = torch.empty((b * h, splits, block_q, block_d), device=qs.device, dtype=torch.float32)
    _special_partial_kernel[(b * h, splits)](
        qs, k, v, m, l, acc,
        qs.stride(0), qs.stride(1), qs.stride(2), k.stride(0), k.stride(1), k.stride(2), v.stride(0), v.stride(1), v.stride(2),
        h, keys, chunk, (d ** -0.5) * LOG2E,
        S=s_q, D=d, BLOCK_D=block_d, BLOCK_Q=block_q, BLOCK_N=block_n, SPLITS=splits, IEEE=False, num_warps=4, num_stages=3,
    )
    _special_combine_kernel[(b * h,)](
        m, l, acc, out, out.stride(0), out.stride(1), out.stride(2), h,
        S=s_q, D=d, BLOCK_D=block_d, BLOCK_Q=block_q, SPLITS=splits, num_warps=4,
    )
    return out
