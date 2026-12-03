"""Joint pack and scatter for the Blackwell kernel (Triton, bit-preserving, any source strides).

Packed key / value sequence of one (batch, head), ``[B, P + N + TAIL, H, D]``:
``[P far samples (owner-sorted) | the N patch tokens in window-major order | special tokens, padded to one tile]``.
Packed queries ``[B, N, H, D]``: the patch queries in window-major order. ``scatter`` writes the window-major output
back to token order.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _window_major_to_token(slot, COLS: tl.constexpr):
    """Raster patch index of window-major slot (16 x 16 windows, row-major inside a window)."""
    win = slot // 256
    inner = slot % 256
    return (win // (COLS // 16) * 16 + inner // 16) * COLS + win % (COLS // 16) * 16 + inner % 16


@triton.jit
def _pack(Q, K, V, I, PQ, PK, PV,
          H: tl.constexpr, N: tl.constexpr, P: tl.constexpr, S: tl.constexpr, D: tl.constexpr,
          COLS: tl.constexpr, TAIL: tl.constexpr,
          qb: tl.constexpr, qh: tl.constexpr, qn: tl.constexpr,
          kb: tl.constexpr, kh: tl.constexpr, kn: tl.constexpr,
          vb: tl.constexpr, vh: tl.constexpr, vn: tl.constexpr, BLOCK: tl.constexpr):
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = x // D
    dd = x % D
    full = P + N + TAIL
    far = slot < P
    local = (slot >= P) & (slot < P + N)
    original = _window_major_to_token(slot - P, COLS)
    selected = tl.load(I + h * P + slot, far, other=0).to(tl.int64)
    token = tl.where(far, selected + S, tl.where(local, original + S, slot - P - N))
    valid = (slot < full) & (far | local | ((slot - P - N) < S))
    kval = tl.load(K + b * kb + h * kh + token * kn + dd, valid, other=0)
    vval = tl.load(V + b * vb + h * vh + token * vn + dd, valid, other=0)
    dst = ((b * full + slot) * H + h) * D + dd
    tl.store(PK + dst, kval, slot < full)
    tl.store(PV + dst, vval, slot < full)
    qtoken = _window_major_to_token(slot, COLS) + S
    qval = tl.load(Q + b * qb + h * qh + qtoken * qn + dd, slot < N, other=0)
    tl.store(PQ + ((b * N + slot) * H + h) * D + dd, qval, slot < N)


@triton.jit
def _scatter(O, DEST, H: tl.constexpr, N: tl.constexpr, S: tl.constexpr, D: tl.constexpr, COLS: tl.constexpr,
             db: tl.constexpr, dh: tl.constexpr, dn: tl.constexpr, BLOCK: tl.constexpr):
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = x // D
    dd = x % D
    token = _window_major_to_token(slot, COLS) + S
    val = tl.load(O + ((b * N + slot) * H + h) * D + dd, slot < N, other=0)
    tl.store(DEST + b * db + h * dh + token * dn + dd, val, slot < N)


def allocate(q, index, grid, tail):
    b, h, t, d = q.shape
    n = grid[0] * grid[1]
    p = index.shape[-1]
    pq = torch.empty((b, n, h, d), device=q.device, dtype=q.dtype)
    pk = torch.empty((b, p + n + tail, h, d), device=q.device, dtype=q.dtype)
    return pq, pk, torch.empty_like(pk), torch.empty_like(pq)


def pack(q, k, v, index, grid, buffers, tail):
    b, h, t, d = q.shape
    n = grid[0] * grid[1]
    p = index.shape[-1]
    pq, pk, pv, _ = buffers
    _pack[(triton.cdiv((p + n + tail) * d, 512), b * h)](
        q, k, v, index, pq, pk, pv, h, n, p, t - n, d, grid[1], tail,
        *q.stride()[:3], *k.stride()[:3], *v.stride()[:3], BLOCK=512, num_warps=4)
    return pq, pk, pv


def scatter(packed, out, grid):
    b, h, t, d = out.shape
    n = grid[0] * grid[1]
    _scatter[(triton.cdiv(n * d, 512), b * h)](
        packed, out, h, n, t - n, d, grid[1], *out.stride()[:3], BLOCK=512, num_warps=4)
