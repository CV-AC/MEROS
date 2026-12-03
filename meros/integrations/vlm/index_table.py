"""Fast construction of the MEROS far-field sample for arbitrary (native-resolution) VLM image grids.

The sample is the one of :func:`meros.indices.make_indices`. Building it cell by cell in Python is slow for the first very
large image, so a table per seed can be built once (``python -m meros.integrations.vlm.index_table``, 64 MB); with it the
indices of a new image shape are a vectorised GPU gather. Both routes give identical indices.

Table file: ``$MEROS_INDEX_CACHE/celltab_pair_s{seed}_L32_H16_C256.npy`` (default directory ``~/.cache/meros/index_tables``).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from ...indices import make_indices, window_order
from ...kernels.generic import GenericMeros

L_MAX, H_MAX, C_MAX = 32, 16, 256
_WARNED: set = set()


def cache_dir() -> Path:
    return Path(os.environ.get("MEROS_INDEX_CACHE", Path.home() / ".cache" / "meros" / "index_tables"))


def table_path(seed: int) -> Path:
    return cache_dir() / f"celltab_pair_s{seed}_L{L_MAX}_H{H_MAX}_C{C_MAX}.npy"


# ----------------------------------------------------------------------------------------------------- table generation
def _cell_packed(seed: int, layer: int, head: int, cy: int, cx: int) -> int:
    """Same stream as meros.indices (meros-cell-v1, pair); returns order[0] | order[2] << 4 | order[4] << 8 | order[6] << 12."""
    raw = f"meros-cell-v1|{seed}|{layer}|{head}|{cy}|{cx}|pair".encode()
    rng = random.Random(int.from_bytes(hashlib.sha256(raw).digest(), "little"))
    pairs = list(range(8))
    rng.shuffle(pairs)
    order = []
    for j in pairs:
        pair = [j, 15 - j]
        if rng.randrange(2):
            pair.reverse()
        order.extend(pair)
    return order[0] | order[2] << 4 | order[4] << 8 | order[6] << 12


def _plane(args):
    seed, layer, head = args
    out = np.empty((C_MAX, C_MAX), dtype=np.uint16)
    for cy in range(C_MAX):
        for cx in range(C_MAX):
            out[cy, cx] = _cell_packed(seed, layer, head, cy, cx)
    return layer, head, out


def build_table(seed: int = 17, procs: int | None = None) -> float:
    """Generate and store the universal table of one seed (CPU, multiprocessing). Returns the elapsed seconds."""
    import multiprocessing as mp
    procs = procs or os.cpu_count() or 1
    tab = np.empty((L_MAX, H_MAX, C_MAX, C_MAX), dtype=np.uint16)
    jobs = [(seed, layer, head) for layer in range(L_MAX) for head in range(H_MAX)]
    t0 = time.time()
    with mp.Pool(procs) as pool:
        for layer, head, plane in pool.imap_unordered(_plane, jobs, chunksize=4):
            tab[layer, head] = plane
    path = table_path(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, tab)
    tmp.rename(path)
    return time.time() - t0


# ----------------------------------------------------------------------------------------------------------- loading
_TABLES: dict = {}        # (seed, device) -> uint16 values as int32 tensor [L, H, C, C]


def get_table(seed: int, device) -> torch.Tensor:
    key = (seed, str(device))
    if key not in _TABLES:
        p = table_path(seed)
        if not p.exists():
            raise FileNotFoundError(f"{p}: run `python -m meros.integrations.vlm.index_table --seeds {seed}`")
        arr = np.load(p)
        _TABLES[key] = torch.from_numpy(arr.view(np.int16)).to(device=device).to(torch.int32) & 0xFFFF
    return _TABLES[key]


def in_table(grid, layer: int, heads: int, seed: int) -> bool:
    rows, cols = grid
    return (seed is not None and layer < L_MAX and heads <= H_MAX and rows // 4 <= C_MAX and cols // 4 <= C_MAX
            and table_path(seed).exists() and not (rows == cols and rows in (64, 128, 256) and heads == 12 and layer < 12))


def cellmajor_layout(grid, layers, heads: int, r: int, seed: int, device) -> torch.Tensor:
    """[len(layers), heads, rows/4, cols/4, 16/r] int64 patch indices, identical to make_indices(grid, layer, heads, r, seed)
    for each layer (cell-major: cy, cx, then the first 16 / r positions of the cell's pair order)."""
    rows, cols = grid
    if rows % 16 or cols % 16:
        raise ValueError(f"grid {grid} is not a multiple of the 16x16 MEROS tile")
    m = 16 // r
    cy_n, cx_n = rows // 4, cols // 4
    tab = get_table(seed, device)
    p = tab[list(layers), :heads, :cy_n, :cx_n]                                   # [L, H, CY, CX]
    shifts = torch.arange(4, device=device, dtype=torch.int32) * 4
    first = (p[..., None] >> shifts) & 15                                           # [L, H, CY, CX, 4] = order[0, 2, 4, 6]
    order = torch.stack((first, 15 - first), dim=-1).reshape(*first.shape[:-1], 8)[..., :m].long()   # order[:m]
    cy = torch.arange(cy_n, device=device).view(1, 1, cy_n, 1, 1)
    cx = torch.arange(cx_n, device=device).view(1, 1, 1, cx_n, 1)
    return (cy * 4 + order // 4) * cols + cx * 4 + order % 4                       # [L, H, CY, CX, m]


def owner_sorted(ix5: torch.Tensor, window: int = 16) -> torch.Tensor:
    """Cell-major [L, H, CY, CX, m] -> window order (meros.indices.window_order) as a reshape: windows in raster order,
    inside a window its cells in raster order, inside a cell the original sample order."""
    L, H, cy_n, cx_n, m = ix5.shape
    c = window // 4
    return ix5.reshape(L, H, cy_n // c, c, cx_n // c, c, m).permute(0, 1, 2, 4, 3, 5, 6).reshape(L, H, -1)


def build_indices(grid, layers, heads: int, r_of_layer: dict, seed: int, device) -> dict:
    """{layer: (ix, ky, kx)} in the GenericMeros index-cache format (window order) for many layers at once."""
    rows, cols = grid
    out = {}
    by_r: dict = {}
    for layer in layers:
        by_r.setdefault(r_of_layer[layer], []).append(layer)
    for r, ls in by_r.items():
        if all(in_table(grid, layer, heads, seed) for layer in ls):
            ix = owner_sorted(cellmajor_layout(grid, ls, heads, r, seed, device))
        else:
            if seed not in _WARNED and not table_path(seed).exists():
                _WARNED.add(seed)
                warnings.warn(f"MEROS index table for seed {seed} not found ({table_path(seed)}); building indices on the CPU "
                              f"(slow for large images). Build it once: python -m meros.integrations.vlm.index_table --seeds {seed}")
            ix = torch.stack([window_order(make_indices(grid, layer, heads, r, seed), grid) for layer in ls]).to(device)
        ky = (ix // cols).to(torch.int32)
        kx = (ix % cols).to(torch.int32)
        for i, layer in enumerate(ls):
            out[layer] = (ix[i], ky[i].contiguous(), kx[i].contiguous())
    return out


def build_ops(grid, r_of_layer: dict, heads: int, seed: int, device) -> dict:
    """All MEROS operators of one encoder shape: {layer: GenericMeros}. r_of_layer: {layer: r}."""
    device = torch.device(device)
    layers = sorted(r_of_layer)
    pre = build_indices(tuple(grid), layers, heads, r_of_layer, seed, device)
    ops = {}
    for layer in layers:
        op = GenericMeros(tuple(grid), 0, layer, r_of_layer[layer], seed=seed)
        op.cache[(heads, str(device))] = pre[layer]
        ops[layer] = op
    return ops


def main():
    ap = argparse.ArgumentParser(description="Build the universal MEROS index table(s) for VLM vision towers.")
    ap.add_argument("--seeds", default="17", help="comma-separated sampling seeds")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    for s in [int(x) for x in a.seeds.split(",") if x]:
        if table_path(s).exists():
            print("exists", table_path(s), flush=True)
            continue
        sec = build_table(s, a.procs)
        print(f"seed {s}: {table_path(s)} built in {sec:.1f} s with {a.procs} processes", flush=True)


if __name__ == "__main__":
    main()
