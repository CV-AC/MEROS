"""VLM index table (CPU, no table file): packed cell orders, table route == meros.make_indices, merge-order permutation."""
import warnings

import pytest
import torch

pytest.importorskip("triton")                    # the VLM integration imports the generic Triton kernel

from meros.indices import _cell_orders, make_indices, window_order  # noqa: E402
from meros.integrations.vlm import index_table  # noqa: E402
from meros.integrations.vlm._common import merge_order_perm  # noqa: E402

SEED = 17


@pytest.mark.parametrize("layer,head,cy,cx", [(0, 0, 0, 0), (3, 5, 7, 2), (31, 15, 9, 13), (12, 11, 4, 11)])
def test_cell_packed_decodes_to_cell_orders(layer, head, cy, cx):
    packed = index_table._cell_packed(SEED, layer, head, cy, cx)
    first = [(packed >> (4 * j)) & 15 for j in range(4)]
    decoded = [x for f in first for x in (f, 15 - f)]
    assert decoded == _cell_orders(SEED, layer, head + 1, cy + 1, cx + 1)[head, cy, cx, :8].tolist()


def test_table_route_equals_make_indices():
    grid, layers, heads = (32, 48), [0, 1, 2], 16
    cy_n, cx_n = grid[0] // 4, grid[1] // 4
    tab = torch.empty(len(layers), heads, cy_n, cx_n, dtype=torch.int32)
    for layer in layers:
        for h in range(heads):
            for cy in range(cy_n):
                for cx in range(cx_n):
                    tab[layer, h, cy, cx] = index_table._cell_packed(SEED, layer, h, cy, cx)
    index_table._TABLES[(SEED, "cpu")] = tab           # in memory, no file
    try:
        for r in (2, 4, 8):
            cell_major = index_table.cellmajor_layout(grid, layers, heads, r, SEED, "cpu")
            owner = index_table.owner_sorted(cell_major)
            for i, layer in enumerate(layers):
                ref = make_indices(grid, layer, heads, r, SEED)
                assert torch.equal(cell_major[i].reshape(heads, -1), ref)
                assert torch.equal(owner[i], window_order(ref, grid))
    finally:
        index_table._TABLES.pop((SEED, "cpu"), None)


def test_fallback_route_without_table(tmp_path, monkeypatch):
    monkeypatch.setenv("MEROS_INDEX_CACHE", str(tmp_path))
    grid = (32, 48)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = index_table.build_indices(grid, [0, 5], 16, {0: 8, 5: 2}, SEED, torch.device("cpu"))
    for layer, r in ((0, 8), (5, 2)):
        ix, ky, kx = out[layer]
        ref = window_order(make_indices(grid, layer, 16, r, SEED), grid)
        assert torch.equal(ix, ref)
        assert torch.equal(ky.long(), ref // grid[1]) and torch.equal(kx.long(), ref % grid[1])


@pytest.mark.parametrize("rows,cols", [(4, 6), (16, 16), (32, 48)])
def test_merge_order_perm_is_permutation(rows, cols):
    p = merge_order_perm(rows, cols, 2)
    assert torch.equal(p.sort().values, torch.arange(rows * cols))
    unit = (torch.arange(rows)[:, None] // 2 * (cols // 2) + torch.arange(cols)[None, :] // 2).reshape(-1)
    assert torch.equal(p // 4, unit)                   # the 4 patches of a 2x2 merge unit are consecutive
