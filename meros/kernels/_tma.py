"""Shared pieces of the Triton + TMA MEROS kernels (sm_90+)."""
from __future__ import annotations

import os

import triton
from torch import Tensor
from triton.tools.tensor_descriptor import TensorDescriptor

LOG2E = 1.4426950408889634

# (BLOCK_M, BLOCK_N, num_warps, num_stages)
_TILES = ((64, 64, 4, 3), (64, 64, 4, 4), (64, 128, 4, 3), (64, 128, 4, 4), (64, 256, 4, 3), (128, 64, 4, 3),
          (128, 64, 8, 3), (128, 128, 4, 3), (128, 128, 4, 4), (128, 128, 8, 3), (128, 256, 4, 3),
          (256, 64, 8, 3), (256, 128, 8, 3))


def desc5(t: Tensor, rows: int, cols: int, box: list) -> TensorDescriptor:
    """[B, H, rows*cols, D] tensor (any strides) seen as [B, H, rows, cols, D]."""
    b, h, n, d = t.shape
    return TensorDescriptor(t, [b, h, rows, cols, d], [t.stride(0), t.stride(1), cols * t.stride(2), t.stride(2), 1], box)


def desc4(t: Tensor, box: list) -> TensorDescriptor:
    return TensorDescriptor(t, list(t.shape), list(t.stride()), box)


def set_block_shapes(nargs):
    """Tile shapes live in the descriptors: set them for the configuration about to run."""
    w, d = nargs["WINDOW"], nargs["D"]
    bm, bn = nargs["BLOCK_M"], nargs["BLOCK_N"]
    nargs["desc_q"].block_shape = [1, 1, bm // w, w, d]
    nargs["desc_o"].block_shape = [1, 1, bm // w, w, d]
    nargs["desc_k"].block_shape = [1, 1, min(bn, w * w) // w, w, d]
    nargs["desc_v"].block_shape = [1, 1, min(bn, w * w) // w, w, d]
    nargs["desc_fk"].block_shape = [1, 1, bn, d]
    nargs["desc_fv"].block_shape = [1, 1, bn, d]


def prune(configs, named_args, **kwargs):
    """BLOCK_M: whole window rows of one window. BLOCK_N: whole rows; if smaller than the window it must tile it."""
    w = kwargs.get("WINDOW", named_args.get("WINDOW"))
    keep = [c for c in configs if c.kwargs["BLOCK_M"] % w == 0 and (w * w) % c.kwargs["BLOCK_M"] == 0
            and c.kwargs["BLOCK_N"] % w == 0 and ((w * w) % c.kwargs["BLOCK_N"] == 0 or c.kwargs["BLOCK_N"] > w * w)]
    return keep or configs[:1]


def configs():
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps=nw, num_stages=ns, pre_hook=set_block_shapes)
            for bm, bn, nw, ns in _TILES]


def autotune_enabled() -> bool:
    return os.environ.get("MEROS_AUTOTUNE", "1") != "0"


def fixed_tile(num_far: int, window: int) -> dict:
    """Tile used without autotuning (MEROS_AUTOTUNE=0, or graph capture of a shape never run eagerly)."""
    if not autotune_enabled():
        return dict(BLOCK_M=64, BLOCK_N=64)
    big = num_far >= 1024 and window * window >= 128
    return dict(BLOCK_M=128 if big else 64, BLOCK_N=128 if big else 64)
