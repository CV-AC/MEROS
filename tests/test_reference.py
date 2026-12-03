"""The differentiable reference equals the dense FP64 definition of MEROS (CPU)."""
import pytest
import torch

import meros


@pytest.mark.parametrize("grid,special,heads,d,r", [((16, 32), 5, 4, 64, 8), ((32, 16), 1, 2, 32, 4), ((16, 16), 0, 3, 16, 2)])
def test_reference_matches_dense(grid, special, heads, d, r):
    torch.manual_seed(0)
    t = special + grid[0] * grid[1]
    q, k, v = [torch.randn(2, heads, t, d, dtype=torch.float64) for _ in range(3)]
    ix = meros.make_indices(grid, 3, heads, r)
    a = meros.meros_attention_reference(q, k, v, grid=grid, num_special=special, r=r, sample_indices=ix)
    b = meros.dense_fp64_reference(q, k, v, grid=grid, num_special=special, r=r, sample_indices=ix)
    assert (a - b).abs().max() < 1e-12


def test_r1_is_exact():
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 2, 5 + 256, 16, dtype=torch.float64) for _ in range(3)]
    out = meros.MerosOp((16, 16), 5, 0, r=1)(q, k, v)
    ref = torch.softmax(q @ k.transpose(-1, -2) / 4, -1) @ v
    assert (out - ref).abs().max() < 1e-12


def test_single_window_far_field_empty():
    """With one 16x16 window there is no far field, so MEROS equals exact attention for every r."""
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 2, 1 + 256, 16, dtype=torch.float64) for _ in range(3)]
    ref = torch.softmax(q @ k.transpose(-1, -2) / 4, -1) @ v
    for r in (2, 4, 8):
        out = meros.MerosOp((16, 16), 1, 0, r=r)(q, k, v)
        assert (out - ref).abs().max() < 1e-12


def test_gradients_flow():
    torch.manual_seed(0)
    q, k, v = [torch.randn(1, 2, 1 + 512, 16, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    out = meros.MerosOp((16, 32), 1, 0, r=4)(q, k, v)
    out.square().sum().backward()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in (q, k, v))
