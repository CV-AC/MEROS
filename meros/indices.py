"""Static far-field sample of MEROS: center-reflected pairs in every 4x4 cell, fixed per (layer, head, cell).

Every 4x4 cell of the patch grid has 16 positions u = (y, x) forming 8 pairs {u, (3-y, 3-x)}. For each
(seed, layer, head, cell) the 8 pairs are put in a random order once; budget r keeps the first 8/r pairs, i.e. 16/r
positions per cell, so every patch is sampled with probability exactly 1/r and the samples of r = 8, 4, 2 are nested.

Two deterministic random streams produce the order (both draw the pair order uniformly at random):

* ``nested_4x4_legacy_prefix_v1``: square 64 / 128 / 256 patch grids of 12-head models at layer < 12 (e.g. ViT-B/16 at
  1024 / 2048 / 4096 px). The first pair of each cell is drawn with ``torch.randint``, the other seven are ordered by a
  SHA-256-seeded ``torch.rand`` argsort.
* ``meros-cell-v1``: every other shape. One ``random.Random`` stream per (seed, layer, head, cell), seeded with SHA-256.

These are the samples behind the paper's results. The stream names are part of the seeds: changing them changes the
samples (not their distribution).

Index tensors are int64 ``[heads, N / r]`` of patch positions (row-major, *without* the special-token offset), in cell-major
order (cells row-major, 16/r samples per cell). The Blackwell kernel uses the same set re-ordered by owner window
(:func:`window_order`).
"""
from __future__ import annotations

import hashlib
import random

import torch
from torch import Tensor

WINDOW = 16
CELL = 4
_CACHE: dict = {}


def index_sha256(indices: Tensor) -> str:
    """SHA-256 of the int64 index content (CPU, C order)."""
    value = indices.detach().to(device="cpu", dtype=torch.int64).contiguous()
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def _prefix_stream(rows: int, cols: int, layer: int, heads: int, r: int, seed: int) -> Tensor:
    m = 16 // r
    cells = rows * cols // 16
    old_generator = torch.Generator().manual_seed(seed + 1000003 * layer + 10007 * 4 + 101 * 4)
    first = torch.randint(16, (heads, cells), generator=old_generator)
    local = torch.stack((first, 15 - first), -1)
    stream = f"nested_4x4_legacy_prefix_v1|pair|{seed}|{layer}|{rows}|{cols}".encode()
    tail_seed = int.from_bytes(hashlib.sha256(stream).digest()[:8], "little") % (2**63)
    generator = torch.Generator().manual_seed(tail_seed)
    scores = torch.rand((heads, cells, 8), generator=generator, dtype=torch.float64)
    pair_id = torch.minimum(first, 15 - first)
    scores.scatter_(2, pair_id[:, :, None], float("inf"))
    tail = scores.argsort(dim=2, stable=True)[:, :, :7]
    remaining = torch.stack((tail, 15 - tail), -1).reshape(heads, cells, 14)
    selected = torch.cat((local, remaining), 2)[:, :, :m]
    cy = (torch.arange(cells) // (cols // 4) * 4)[None, :, None]
    cx = (torch.arange(cells) % (cols // 4) * 4)[None, :, None]
    return ((cy + selected // 4) * cols + cx + selected % 4).reshape(heads, -1).long().contiguous()


_CELL_ORDERS: dict = {}


def _cell_orders(seed: int, layer: int, heads: int, cy_max: int, cx_max: int) -> Tensor:
    """[heads, cy_max, cx_max, 16] within-cell sample order of the meros-cell-v1 stream (cached and grown on demand, so
    several resolutions of one model share the work)."""
    key = (seed, layer, heads)
    have = _CELL_ORDERS.get(key)
    if have is not None and have.shape[1] >= cy_max and have.shape[2] >= cx_max:
        return have
    cy_all = max(cy_max, have.shape[1] if have is not None else 0)
    cx_all = max(cx_max, have.shape[2] if have is not None else 0)
    table = torch.empty((heads, cy_all, cx_all, 16), dtype=torch.long)
    for h in range(heads):
        for cy in range(cy_all):
            for cx in range(cx_all):
                if have is not None and cy < have.shape[1] and cx < have.shape[2]:
                    table[h, cy, cx] = have[h, cy, cx]
                    continue
                stream = f"meros-cell-v1|{seed}|{layer}|{h}|{cy}|{cx}|pair".encode()
                generator = random.Random(int.from_bytes(hashlib.sha256(stream).digest(), "little"))
                pairs = list(range(8))
                generator.shuffle(pairs)
                order = []
                for j in pairs:
                    pair = [j, 15 - j]
                    if generator.randrange(2):
                        pair.reverse()
                    order.extend(pair)
                table[h, cy, cx] = torch.tensor(order)
    _CELL_ORDERS[key] = table
    return table


def _cell_v1(rows: int, cols: int, layer: int, heads: int, r: int, seed: int) -> Tensor:
    m = 16 // r
    order = _cell_orders(seed, layer, heads, rows // 4, cols // 4)[:, :rows // 4, :cols // 4, :m]
    cy = torch.arange(rows // 4)[None, :, None, None]
    cx = torch.arange(cols // 4)[None, None, :, None]
    return ((cy * 4 + order // 4) * cols + cx * 4 + order % 4).reshape(heads, -1).long().contiguous()


def layout_version(grid, layer: int, heads: int) -> str:
    rows, cols = map(int, grid)
    if rows == cols and rows in (64, 128, 256) and heads == 12 and layer < 12:
        return "nested_4x4_legacy_prefix_v1"
    return "meros-cell-v1"


def make_indices(grid, layer: int, heads: int, r: int = 8, seed: int = 17) -> Tensor:
    """Frozen sample of one layer: CPU int64 ``[heads, N / r]`` patch positions, cell-major. Cached."""
    rows, cols = map(int, grid)
    if min(rows, cols, heads) <= 0 or rows % WINDOW or cols % WINDOW or layer < 0:
        raise ValueError("the patch grid must be a positive multiple of 16 in both axes (pad the image), layer >= 0")
    if r not in (2, 4, 8):
        raise ValueError("MEROS budgets are r = 2, 4, 8 (r = 1 is exact attention)")
    key = (rows, cols, layer, heads, r, seed)
    if key not in _CACHE:
        if layout_version((rows, cols), layer, heads) == "nested_4x4_legacy_prefix_v1":
            _CACHE[key] = _prefix_stream(rows, cols, layer, heads, r, seed)
        else:
            _CACHE[key] = _cell_v1(rows, cols, layer, heads, r, seed)
    return _CACHE[key]


def validate_indices(indices: Tensor, grid, heads: int, r: int) -> None:
    """Check shape, range, 16/r samples per cell and complete reflected pairs."""
    rows, cols = map(int, grid)
    n = rows * cols
    if indices.dtype != torch.int64 or tuple(indices.shape) != (heads, n // r):
        raise ValueError("indices must be int64 [heads, N/r] patch positions")
    ids = indices.detach().cpu()
    if torch.any(ids < 0) or torch.any(ids >= n):
        raise ValueError("index out of range (indices exclude the special-token offset)")
    if ids.shape[1] > 1 and torch.any(ids.sort(1).values.diff(dim=1) == 0):
        raise ValueError("duplicate sample in one head")
    cell = ids // cols // 4 * (cols // 4) + ids % cols // 4
    local = (ids // cols % 4) * 4 + ids % cols % 4
    occupancy = torch.zeros((heads, n // 16, 16), dtype=torch.bool)
    occupancy[torch.arange(heads)[:, None], cell, local] = True
    if not torch.all(occupancy.sum(-1) == 16 // r):
        raise ValueError("wrong number of samples in a 4x4 cell")
    if not torch.equal(occupancy, occupancy.flip(-1)):
        raise ValueError("incomplete center-reflected pair")


def owner_window(indices: Tensor, cols: int) -> Tensor:
    """Index of the 16x16 window that contains each sample (row-major over windows)."""
    return indices // cols // WINDOW * (cols // WINDOW) + indices % cols // WINDOW


def window_order(indices: Tensor, grid) -> Tensor:
    """The same sample set, stably re-ordered by owner window (layout of the Blackwell and generic kernels)."""
    _, cols = map(int, grid)
    permutation = owner_window(indices, cols).argsort(dim=1, stable=True)
    return indices.gather(1, permutation).contiguous()


def clear_cache() -> None:
    _CACHE.clear()
    _CELL_ORDERS.clear()


__all__ = ["make_indices", "validate_indices", "window_order", "owner_window", "index_sha256", "layout_version",
           "clear_cache"]
