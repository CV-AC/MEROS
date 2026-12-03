"""The static sample: properties and bit-exact agreement with the samples used for the paper's results."""
import json
from pathlib import Path

import pytest
import torch

import meros
from meros.indices import index_sha256, layout_version, make_indices, validate_indices, window_order

GOLDEN = json.loads((Path(__file__).parent / "data" / "index_sha256.json").read_text())


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_golden_hash(key):
    grid, h, l, r, s = key.split("|")
    rows, cols = map(int, grid.split("x"))
    ix = make_indices((rows, cols), int(l[1:]), int(h[1:]), int(r[1:]), int(s[1:]))
    assert index_sha256(ix) == GOLDEN[key]


@pytest.mark.parametrize("grid,heads,layer", [((64, 64), 12, 0), ((32, 48), 16, 7), ((48, 32), 6, 30)])
def test_properties(grid, heads, layer):
    n = grid[0] * grid[1]
    sets = {}
    for r in (2, 4, 8):
        ix = make_indices(grid, layer, heads, r)
        validate_indices(ix, grid, heads, r)              # 16/r per cell, complete reflected pairs, no duplicates
        assert ix.shape == (heads, n // r)
        sets[r] = [set(row.tolist()) for row in ix]
    for h in range(heads):                                # nested budgets: S8 subset S4 subset S2
        assert sets[8][h] <= sets[4][h] <= sets[2][h]


def test_window_order_is_permutation():
    ix = make_indices((32, 48), 2, 4, 4)
    wo = window_order(ix, (32, 48))
    assert torch.equal(ix.sort(1).values, wo.sort(1).values)
    owner = wo // 48 // 16 * 3 + wo % 48 // 16
    assert torch.all(owner.diff(dim=1) >= 0)


def test_layout_rule():
    assert layout_version((128, 128), 3, 12) == "nested_4x4_legacy_prefix_v1"
    assert layout_version((128, 128), 3, 16) == "meros-cell-v1"
    assert layout_version((128, 128), 12, 12) == "meros-cell-v1"
    assert layout_version((160, 160), 3, 12) == "meros-cell-v1"


def test_inclusion_probability():
    """Over all cells every position is sampled equally often (probability exactly 1/r per draw of the pair order)."""
    grid, heads, r = (64, 64), 16, 4
    ix = make_indices(grid, 0, heads, r)
    local = (ix // grid[1] % 4) * 4 + ix % grid[1] % 4
    counts = torch.bincount(local.flatten(), minlength=16).float()
    assert counts.sum() == heads * grid[0] * grid[1] // r
    assert (counts / counts.mean() - 1).abs().max() < 0.1


def test_bad_grid():
    with pytest.raises(ValueError):
        meros.make_indices((30, 32), 0, 12, 8)
    with pytest.raises(ValueError):
        meros.make_indices((32, 32), 0, 12, 3)
