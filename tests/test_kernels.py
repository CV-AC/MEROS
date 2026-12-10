"""Every kernel path available on this GPU computes MEROS (checked against the FP64 dense definition)."""
import pytest
import torch

import meros

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")

CASES = [  # (B, H, D, special, grid, r)
    (1, 12, 64, 5, (64, 64), 8),
    (1, 12, 64, 5, (64, 64), 4),
    (1, 12, 64, 5, (32, 64), 2),
    (2, 12, 64, 1, (48, 48), 8),
    (1, 16, 64, 0, (64, 64), 8),     # no special token (SigLIP-style)
    (1, 12, 64, 1, (80, 80), 8),     # N / r not a multiple of the Blackwell KV tile -> padded far region
    (1, 8, 128, 1, (32, 32), 4),
    (1, 6, 64, 5, (64, 64), 8),      # Depth Pro 2-S encoder
    (1, 20, 64, 5, (64, 64), 8),     # Depth Pro 2-H+ encoder
]


def _paths(q, r, special):
    return meros.candidate_paths(q, r, special) + ["generic"]


@pytest.mark.parametrize("b,h,d,special,grid,r", CASES)
def test_paths_match_dense(b, h, d, special, grid, r):
    n = grid[0] * grid[1]
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = [torch.randn(b, h, special + n, d, generator=g, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    ix = meros.make_indices(grid, 2, h, r)
    ref = meros.dense_fp64_reference(q, k, v, grid=grid, num_special=special, r=r, sample_indices=ix) if n <= 4096 else None
    outputs = {}
    for path in _paths(q, r, special):
        out = meros.MerosOp(grid, special, 2, r, path=path)(q, k, v).double()
        assert torch.isfinite(out).all(), path
        outputs[path] = out
        if ref is not None:
            rel = (out - ref).norm() / ref.norm()
            assert rel < 1e-2, (path, rel.item())             # BF16 inputs / outputs
    base = outputs["generic"]
    for path, out in outputs.items():
        assert ((out - base).norm() / base.norm()) < 1e-2, path


def test_auto_selection_and_graph():
    grid, special, r = (64, 64), 5, 8
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = [torch.randn(1, 12, special + 4096, 64, generator=g, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    op = meros.MerosOp(grid, special, 0, r)
    out = op(q, k, v)
    if not meros.candidate_paths(q, r, special):
        pytest.skip("no fast path on this GPU")
    assert op.last_path in meros.FAST_PATHS
    runner = meros.CUDAGraphRunner(lambda: op(q, k, v))
    assert torch.equal(runner(), out)
