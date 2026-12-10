"""Blackwell (sm_100 family) MEROS path: Triton joint pack -> one CuTe DSL kernel -> Triton scatter.

Packed key/value sequence per (batch, head):  [P far samples sorted by owner window | the N patch tokens reordered
window-major | special tokens (one tail tile)]. Queries are reordered window-major, so every 128-row query tile belongs to
one 16x16 window and reads: all far tiles (its own window's samples masked), its own window's 256 keys, the tail tile.

The far region must be a multiple of the KV tile (64 or 128). When N / r is not, it is padded with empty slots that the
kernel masks (``real_sample_count < sample_count``); when it is, the compiled kernel is exactly the unpadded one.
Only the patch queries are computed here; the special queries are exact and run separately.
"""
from __future__ import annotations

import importlib.util
import math

import torch

from .pack import allocate, pack, scatter

_COMPILED: dict = {}
# Head counts checked against the FP64 definition on B300 (tests/test_kernels.py). The kernel and its pack / scatter
# take the head count as a run-time dimension: 12 / 16 are ViT-B / L, 6 / 20 the DINOv3 encoders of Depth Pro 2-S / H+.
HEADS = (6, 12, 16, 20)


def supported(q: torch.Tensor, r: int, tile_k: int, special: int) -> str | None:
    """None if the sm100 path can run this call, else the reason."""
    if not q.is_cuda or torch.cuda.get_device_capability(q.device)[0] != 10:
        return "needs a Blackwell data-center GPU (compute capability 10.x; validated on B300 = sm_103)"
    if importlib.util.find_spec("cutlass") is None or importlib.util.find_spec("cuda") is None:
        return "nvidia-cutlass-dsl is not installed (pip install -e '.[blackwell]')"
    if q.dtype != torch.bfloat16:
        return "needs bf16"
    if q.shape[-1] != 64:
        return "needs head_dim 64"
    if q.shape[1] not in HEADS:
        return "validated for 6, 12, 16 or 20 heads"
    if r not in (2, 4, 8):
        return "r must be 2, 4 or 8"
    if special > tile_k:
        return "more special tokens than one KV tile"
    return None


def padded_count(n: int, r: int, tile_k: int) -> int:
    p = n // r
    return -(-p // tile_k) * tile_k


def pad_index(index: torch.Tensor, n: int, r: int, tile_k: int) -> torch.Tensor:
    """[H, N/r] owner-sorted sample ids -> [H, P_pad]; trailing empty slots point at patch 0 and are masked in the kernel."""
    p = index.shape[-1]
    if p != n // r:
        raise ValueError("index length != N/r")
    extra = padded_count(n, r, tile_k) - p
    if extra == 0:
        return index.contiguous()
    return torch.cat((index, index.new_zeros(index.shape[0], extra)), 1).contiguous()


def compile_native(buffers, grid, r: int, special: int, tile):
    """Compile (cached) the CuTe DSL kernel for these packed buffers; returns a zero-argument launcher on the current stream."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from . import fmha as module

    pq, pk, pv, po = buffers
    b, n, h, d = pq.shape
    tail = tile[1]
    p = pk.shape[1] - n - tail
    real = n // r
    if p % tile[1] or p < real or p - real >= tile[1]:
        raise ValueError((p, real, tile))
    fmha = module.SpatialSampleBlackwellFullAttention(cutlass.Float32, cutlass.Float32, tile, d, True,
                                                       module.fmha_utils.MaskEnum.RESIDUAL_MASK, False, False)
    fmha.sample_count = p
    fmha.real_sample_count = real
    fmha.window_count = n // 256
    fmha.special_count = special
    fmha.r = r
    fmha.log_weight_raw = math.log(r) * math.sqrt(d)
    tensors = [from_dlpack(x.unsqueeze(3), assumed_align=16) for x in (pq, pk, pv, po)]
    args = (*tensors, (b, n, n, p + 256 + special, h, h, d, d), None, None, None, None,
            cutlass.Float32(math.log2(math.e) / math.sqrt(d)), cutlass.Float32(1 / math.sqrt(d)),
            cutlass.Float32(1), None, None, None, None, None,
            cuda.CUstream(torch.cuda.current_stream().cuda_stream), False)
    key = (tuple(pq.shape), tuple(pk.shape), r, special, tile, real, tuple(pq.stride()), tuple(pk.stride()), str(pq.device))
    if key not in _COMPILED:
        _COMPILED[key] = cute.compile(fmha, *args, options="--opt-level=2")
    compiled = _COMPILED[key]

    def launch():
        compiled(*args[:-2], cuda.CUstream(torch.cuda.current_stream().cuda_stream), False)
    return launch


class Sm100Buffers:
    """Packed buffers + compiled kernel for one (shape, r, tile, special). Shared by all layers of a model: the kernel and
    the buffers do not depend on the layer (the layer's sample ids only enter the pack), and layers run sequentially."""

    _SHARED: dict = {}

    @classmethod
    def get(cls, q, k, v, index_padded, grid, r, special, tile):
        key = (tuple(q.shape), q.stride(), k.stride(), v.stride(), tuple(grid), r, tuple(tile), special, str(q.device))
        if key not in cls._SHARED:
            buffers = allocate(q, index_padded, grid, tile[1])
            pack(q, k, v, index_padded, grid, buffers, tile[1])
            cls._SHARED[key] = (buffers, compile_native(buffers, grid, r, special, tile))
        return cls._SHARED[key]

    @classmethod
    def discard(cls, q, k, v, grid, r, special, tile_k):
        """Free the buffers of one tile configuration (used after path selection for the tiles that lost)."""
        key = (tuple(q.shape), q.stride(), k.stride(), v.stride(), tuple(grid), r, (128, tile_k), special, str(q.device))
        cls._SHARED.pop(key, None)

    @classmethod
    def clear(cls):
        cls._SHARED.clear()


def make_runner(q, k, v, index_sorted, grid, r, special, tile_k):
    """Return ``run(q, k, v, out)`` computing the patch-query rows of ``out`` ([B, H, S+N, D], any strides)."""
    tile = (128, tile_k)
    n = grid[0] * grid[1]
    ip = pad_index(index_sorted, n, r, tile_k)
    buffers, native = Sm100Buffers.get(q, k, v, ip, grid, r, special, tile)

    def run(q, k, v, out):
        pack(q, k, v, ip, grid, buffers, tile_k)
        native()
        scatter(buffers[-1], out, grid)
    return run
