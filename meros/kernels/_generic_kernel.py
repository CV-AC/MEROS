"""Generic MEROS Triton kernel: any head dim (power-of-two part + 16-wide tail) and an optional decomposed
relative-position bias (ViTDet / ViTMatte / SAM).
"""
import math

import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


@triton.jit
def _kv_block(q_a, q_b, K, V, k_off, v_off, valid, bias, m_i, l_i, acc_a, acc_b, offs_a, offs_b, D, DA: tl.constexpr,
              HAS_B: tl.constexpr, qk_scale, extra):
    """One key block of the online softmax. Head dim split as DA (power of two) + 16-wide tail (HAS_B) so that
    d = 72 / 80 costs 80 channels instead of 128. k_off / v_off: element offsets of the keys' rows; extra: log2 weight."""
    amask = offs_a < D
    kt = tl.load(K + k_off[None, :] + offs_a[:, None], mask=amask[:, None] & valid[None, :], other=0.)
    s = tl.dot(q_a, kt)
    if HAS_B:
        bmask = (offs_b >= DA) & (offs_b < D)
        kb = tl.load(K + k_off[None, :] + offs_b[:, None], mask=bmask[:, None] & valid[None, :], other=0.)
        s += tl.dot(q_b, kb)
    s = s * qk_scale + extra + bias
    s = tl.where(valid[None, :], s, -float("inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    alpha = tl.exp2(m_i - m_new)
    p = tl.exp2(s - m_new[:, None])
    l_i = l_i * alpha + tl.sum(p, 1)
    va = tl.load(V + v_off[:, None] + offs_a[None, :], mask=amask[None, :] & valid[:, None], other=0.)
    acc_a = acc_a * alpha[:, None] + tl.dot(p.to(va.dtype), va)
    if HAS_B:
        vb = tl.load(V + v_off[:, None] + offs_b[None, :], mask=bmask[None, :] & valid[:, None], other=0.)
        acc_b = acc_b * alpha[:, None] + tl.dot(p.to(vb.dtype), vb)
    return m_new, l_i, acc_a, acc_b


@triton.jit
def _meros_fwd(Q, K, V, PK, PV, KY, KX, RH, RW, O,
               sq_b, sq_t, sk_b, sk_t, sv_b, sv_t, sp_b, sp_t, so_b, so_t, srh_b, srh_t, srw_b, srw_t,
               H, COLS, WCOLS, S_TOTAL, SPECIAL, OWN, qk_scale, log2_r,
               D: tl.constexpr, DA: tl.constexpr, HAS_B: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
               WIN: tl.constexpr, HAS_REL: tl.constexpr, BLOCK_S: tl.constexpr):
    pid = tl.program_id(0)
    bh = tl.program_id(1)
    head = bh % H
    blocks_per_win: tl.constexpr = WIN * WIN // BLOCK_M
    w = pid // blocks_per_win
    wy = w // WCOLS
    wx = w % WCOLS
    loc = (pid % blocks_per_win) * BLOCK_M + tl.arange(0, BLOCK_M)
    q_patch = (wy * WIN + loc // WIN) * COLS + wx * WIN + loc % WIN          # raster patch index of each query
    offs_a = tl.arange(0, DA)
    offs_b = DA + tl.arange(0, 16)
    q_ptr = Q + bh * sq_b + (SPECIAL + q_patch)[:, None] * sq_t
    q_a = tl.load(q_ptr + offs_a[None, :], mask=(offs_a < D)[None, :], other=0.)
    q_b = tl.load(q_ptr + offs_b[None, :], mask=(offs_b < D)[None, :], other=0.)

    m_i = tl.full([BLOCK_M], -float("inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc_a = tl.zeros([BLOCK_M, DA], tl.float32)
    acc_b = tl.zeros([BLOCK_M, 16], tl.float32)
    Kb = K + bh * sk_b
    Vb = V + bh * sv_b

    # ---- exact near window (WIN x WIN keys of the own window)
    for start in range(0, WIN * WIN, BLOCK_N):
        kl = start + tl.arange(0, BLOCK_N)
        k_row = wy * WIN + kl // WIN
        k_col = wx * WIN + kl % WIN
        k_tok = SPECIAL + k_row * COLS + k_col
        bias = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        if HAS_REL:
            bias = (tl.load(RH + bh * srh_b + q_patch[:, None] * srh_t + k_row[None, :]) +
                    tl.load(RW + bh * srw_b + q_patch[:, None] * srw_t + k_col[None, :])) * 1.4426950408889634
        m_i, l_i, acc_a, acc_b = _kv_block(q_a, q_b, Kb, Vb, k_tok * sk_t, k_tok * sv_t, kl < WIN * WIN, bias, m_i, l_i,
                                           acc_a, acc_b, offs_a, offs_b, D, DA, HAS_B, qk_scale, 0.0)

    # ---- exact special tokens (prefix; no relative bias)
    if SPECIAL > 0:
        ks = tl.arange(0, BLOCK_S)
        zero = tl.zeros([BLOCK_M, BLOCK_S], tl.float32)
        m_i, l_i, acc_a, acc_b = _kv_block(q_a, q_b, Kb, Vb, ks * sk_t, ks * sv_t, ks < SPECIAL, zero, m_i, l_i,
                                           acc_a, acc_b, offs_a, offs_b, D, DA, HAS_B, qk_scale, 0.0)

    # ---- far samples (packed, sorted by owner window); the own window's samples are excluded (covered exactly)
    own_lo = w * OWN
    own_hi = own_lo + OWN
    PKb = PK + bh * sp_b
    PVb = PV + bh * sp_b
    for start in range(0, S_TOTAL, BLOCK_N):
        if (start < own_lo) | (start + BLOCK_N > own_hi):   # skip only blocks entirely inside the own range
            kn = start + tl.arange(0, BLOCK_N)
            fvalid = (kn < S_TOTAL) & ((kn < own_lo) | (kn >= own_hi))
            fbias = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
            if HAS_REL:
                ky = tl.load(KY + head * S_TOTAL + kn, mask=fvalid, other=0)
                kx = tl.load(KX + head * S_TOTAL + kn, mask=fvalid, other=0)
                fbias = (tl.load(RH + bh * srh_b + q_patch[:, None] * srh_t + ky[None, :]) +
                         tl.load(RW + bh * srw_b + q_patch[:, None] * srw_t + kx[None, :])) * 1.4426950408889634
            m_i, l_i, acc_a, acc_b = _kv_block(q_a, q_b, PKb, PVb, kn * sp_t, kn * sp_t, fvalid, fbias, m_i, l_i,
                                               acc_a, acc_b, offs_a, offs_b, D, DA, HAS_B, qk_scale, log2_r)

    o_ptr = O + bh * so_b + (SPECIAL + q_patch)[:, None] * so_t
    tl.store(o_ptr + offs_a[None, :], (acc_a / l_i[:, None]).to(O.dtype.element_ty), mask=(offs_a < D)[None, :])
    if HAS_B:
        tl.store(o_ptr + offs_b[None, :], (acc_b / l_i[:, None]).to(O.dtype.element_ty), mask=(offs_b < D)[None, :])


def _split(d):
    """(DA, HAS_B): main power-of-two width plus an optional 16-channel tail."""
    p = triton.next_power_of_2(d)
    if p == d:
        return d, False
    lo = p // 2
    if d - lo <= 16:
        return lo, True
    return p, False
