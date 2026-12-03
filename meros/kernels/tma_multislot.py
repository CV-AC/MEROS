"""MEROS kernel for the patch queries, any r (path ``tma_multislot``; Triton + TMA, sm_90+).

One program computes BLOCK_M queries of one 16 x 16 window with a single online softmax over
(1) the window's 256 keys, (2) the special keys, (3) the packed far samples. Far samples are packed cell-major,
``samples_per_cell`` per 4 x 4 cell, so the far bias follows from the sample index: ``log2(r)``, or ``-inf`` when the
cell lies in the query's window (those keys are already exact).

q, k, v and the output are read / written through 5-D TMA descriptors ``[B, H, rows, cols, D]`` with their own strides,
so no copies are needed. Warp specialization does not compile on Hopper in Triton 3.6; the loops use software
pipelining (``num_stages``).
"""
from __future__ import annotations

import math

import triton
import triton.language as tl
from torch import Tensor

from . import _tma
from ._utils import autotune_ok


@triton.autotune(configs=_tma.configs(), key=["WINDOW", "P", "SPECIAL", "D", "SAMPLES_PER_CELL", "GRID_ROWS", "GRID_COLS"],
                 prune_configs_by={"early_config_prune": _tma.prune})
@triton.jit
def _spatial_attn_tma_fwd(
    desc_q, desc_k, desc_v, desc_ks, desc_vs, desc_fk, desc_fv, desc_o,
    H, qk_scale, far_log2,
    WINDOW: tl.constexpr, WCOLS: tl.constexpr, SPECIAL: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr,
    SAMPLES_PER_CELL: tl.constexpr, POOL: tl.constexpr,
    GRID_ROWS: tl.constexpr, GRID_COLS: tl.constexpr,      # autotune key only
):
    W2: tl.constexpr = WINDOW * WINDOW
    TILES: tl.constexpr = W2 // BLOCK_M
    RBQ: tl.constexpr = BLOCK_M // WINDOW
    BLOCK_NL: tl.constexpr = BLOCK_N if BLOCK_N <= W2 else W2        # key tile inside the window
    pid0 = tl.program_id(0)
    bh = tl.program_id(1)
    win = pid0 // TILES
    tile = pid0 % TILES
    b = bh // H
    h = bh % H
    win_r = win // WCOLS
    win_c = win % WCOLS
    row0 = win_r * WINDOW
    col0 = win_c * WINDOW

    q = tl.reshape(desc_q.load([b, h, row0 + tile * RBQ, col0, 0]), [BLOCK_M, D])
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

    # (1) exact keys of the query's window
    for n0 in tl.range(0, W2, BLOCK_NL):
        r = row0 + n0 // WINDOW
        k = tl.reshape(desc_k.load([b, h, r, col0, 0]), [BLOCK_NL, D])
        v = tl.reshape(desc_v.load([b, h, r, col0, 0]), [BLOCK_NL, D])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new

    # (2) exact special keys
    if SPECIAL > 0:
        ks = tl.reshape(desc_ks.load([b, h, 0, 0]), [BLOCK_S, D])
        vs = tl.reshape(desc_vs.load([b, h, 0, 0]), [BLOCK_S, D])
        sj = tl.arange(0, BLOCK_S)
        s_sp = tl.dot(q, tl.trans(ks)) * qk_scale
        s_sp = tl.where((sj < SPECIAL)[None, :], s_sp, float("-inf"))
        m_sp = tl.maximum(m_i, tl.max(s_sp, 1))
        p_sp = tl.exp2(s_sp - m_sp[:, None])
        a_sp = tl.exp2(m_i - m_sp)
        l_i = l_i * a_sp + tl.sum(p_sp, 1)
        acc = tl.dot(p_sp.to(vs.dtype), vs, acc * a_sp[:, None])
        m_i = m_sp

    # (3) far samples, weight r; samples owned by this window are masked
    for n0 in tl.range(0, P, BLOCK_N):
        k = tl.reshape(desc_fk.load([b, h, n0, 0]), [BLOCK_N, D])
        v = tl.reshape(desc_fv.load([b, h, n0, 0]), [BLOCK_N, D])
        s = tl.dot(q, tl.trans(k)) * qk_scale
        j = n0 + tl.arange(0, BLOCK_N)
        cell = j // SAMPLES_PER_CELL
        cr = cell // POOL
        cc = cell % POOL
        r_top = cr * 4
        c_left = cc * 4
        inside = ((r_top // WINDOW) == win_r) & ((c_left // WINDOW) == win_c)
        bias = tl.where((j < P) & (inside == 0), far_log2, float("-inf"))
        s = s + bias[None, :]
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        m_i = m_new

    out = (acc / l_i[:, None]).to(desc_o.dtype)
    desc_o.store([b, h, row0 + tile * RBQ, col0, 0], tl.reshape(out, [1, 1, RBQ, WINDOW, D]))


def attention_multislot(q: Tensor, k: Tensor, v: Tensor, k_special: Tensor, v_special: Tensor, k_far: Tensor,
                        v_far: Tensor, grid: tuple, *, samples_per_cell: int, far_weight: float, out: Tensor,
                        window: int = 16) -> Tensor:
    """Patch-query rows of MEROS attention, written into ``out``.

    q, k, v, out: [B, H, rows*cols, D] patch tokens (any strides, 16-byte aligned rows). k_special, v_special:
    [B, H, S, D]. k_far, v_far: [B, H, N/r, D] far samples packed cell-major (``meros.kernels.pack.pack_pair``).
    """
    rows, cols = grid
    b, h, n, d = q.shape
    special, num_far = k_special.shape[2], k_far.shape[2]
    block_s = max(16, triton.next_power_of_2(max(special, 1)))
    box = [1, 1, 1, window, d]                    # replaced by set_block_shapes for the chosen tile
    desc_q = _tma.desc5(q, rows, cols, box)
    desc_k = _tma.desc5(k, rows, cols, box)
    desc_v = _tma.desc5(v, rows, cols, box)
    desc_o = _tma.desc5(out, rows, cols, box)
    desc_ks = _tma.desc4(k_special, [1, 1, block_s, d]) if special else desc_k
    desc_vs = _tma.desc4(v_special, [1, 1, block_s, d]) if special else desc_v
    k_far, v_far = k_far.contiguous(), v_far.contiguous()
    desc_fk = _tma.desc4(k_far, [1, 1, 64, d])
    desc_fv = _tma.desc4(v_far, [1, 1, 64, d])
    windows = (rows // window) * (cols // window)
    launch = lambda m: (windows * (window * window // m["BLOCK_M"]), b * h)  # noqa: E731
    args = (desc_q, desc_k, desc_v, desc_ks, desc_vs, desc_fk, desc_fv, desc_o, h, (d ** -0.5) * _tma.LOG2E,
            math.log2(far_weight))
    consts = dict(WINDOW=window, WCOLS=cols // window, SPECIAL=special, P=num_far, D=d, BLOCK_S=block_s,
                  SAMPLES_PER_CELL=samples_per_cell, POOL=cols // 4, GRID_ROWS=rows, GRID_COLS=cols)
    key = (window, num_far, special, d, samples_per_cell, rows, cols)
    if _tma.autotune_enabled() and autotune_ok("tma_multislot", key):
        _spatial_attn_tma_fwd[launch](*args, **consts)
    else:
        fixed = _tma.fixed_tile(num_far, window)
        names = ("desc_q", "desc_k", "desc_v", "desc_ks", "desc_vs", "desc_fk", "desc_fv", "desc_o")
        _tma.set_block_shapes({**dict(zip(names, args)), **consts, **fixed})
        _spatial_attn_tma_fwd.fn[launch](*args, **consts, **fixed, num_warps=4, num_stages=3)
    return out
