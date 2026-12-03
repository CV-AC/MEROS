"""Gather the static far samples of K and V into contiguous buffers (bit-preserving copy)."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_pair(K, V, I, PK, PV,
               H: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
               kb: tl.constexpr, kh: tl.constexpr, kn: tl.constexpr,
               vb: tl.constexpr, vh: tl.constexpr, vn: tl.constexpr,
               BLOCK: tl.constexpr, SAMPLES_PER_CELL: tl.constexpr = 2):
    tl.static_assert(P % SAMPLES_PER_CELL == 0)
    bh = tl.program_id(1)
    b = bh // H
    h = bh % H
    x = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slot = x // D
    d = x % D
    n = tl.load(I + h * P + slot, slot < P, other=0).to(tl.int64)
    k = tl.load(K + b * kb + h * kh + n * kn + d, slot < P, other=0)
    v = tl.load(V + b * vb + h * vh + n * vn + d, slot < P, other=0)
    tl.store(PK + bh * P * D + x, k, slot < P)
    tl.store(PV + bh * P * D + x, v, slot < P)


def pack_pair(k, v, index, block=512, warps=4, samples_per_cell=2, out=None):
    """k, v: [B, H, N, D] patch tokens (any strides); index: int64 [H, P] sample positions.
    Returns k_far, v_far: [B, H, P, D] contiguous."""
    b, h, _, d = k.shape
    p = index.shape[-1]
    if out is None:
        pk = torch.empty((b, h, p, d), device=k.device, dtype=k.dtype)
        pv = torch.empty_like(pk)
    else:
        pk, pv = out
        assert pk.shape == pv.shape == (b, h, p, d) and pk.dtype == k.dtype and pv.dtype == v.dtype
    _pack_pair[(triton.cdiv(p * d, block), b * h)](
        k, v, index, pk, pv, h, p, d, *k.stride()[:3], *v.stride()[:3],
        BLOCK=block, SAMPLES_PER_CELL=samples_per_cell, num_warps=warps)
    return pk, pv
