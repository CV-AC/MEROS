"""Depth Pro 2: the cross-frame operator (definition and kernels) and the model integration."""
import pytest
import torch

import meros
from meros.kernels.cross_frame import CrossFrameMeros, available_paths, cross_frame_reference

D, S = 64, 5


def _stream(grid, heads, window, device, seed=0):
    g = torch.Generator(device=device).manual_seed(seed)
    n = grid[0] * grid[1]
    q = torch.randn(1, heads, n, D, generator=g, device=device, dtype=torch.bfloat16)
    kv = torch.randn(2, 1, heads, S + window * n, D, generator=g, device=device, dtype=torch.bfloat16)
    return q, kv


def _rel(a, b):
    return ((a.double() - b.double()).norm() / b.double().norm()).item()


def test_one_cached_frame_is_the_meros_operator():
    """With one cached frame, cross-frame MEROS is the layer's MEROS operator on the patch queries."""
    grid, heads, layer, r = (32, 32), 2, 3, 8
    n = grid[0] * grid[1]
    g = torch.Generator().manual_seed(0)
    q, k, v = [torch.randn(1, heads, S + n, 16, generator=g, dtype=torch.float64) for _ in range(3)]
    ref = meros.meros_attention_reference(q, k, v, grid=grid, num_special=S, r=r,
                                          sample_indices=meros.make_indices(grid, layer, heads, r))[:, :, S:]
    out = cross_frame_reference(q[:, :, S:], k, v, grid, 4, layer, 0, 1, r=r, special=S)
    assert _rel(out, ref) < 1e-12


def test_single_window_frames_are_exact():
    """One 16 x 16 window per frame: every key is exact, so the operator is softmax attention over the cache."""
    grid, heads, window = (16, 16), 2, 3
    q, kv = _stream(grid, heads, window, "cpu")
    out = cross_frame_reference(q, kv[0], kv[1], grid, window, 0, 2, 3, special=S)
    exact = torch.softmax(q.double() @ kv[0].double().transpose(-1, -2) * D ** -0.5, -1) @ kv[1].double()
    assert _rel(out, exact) < 1e-2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("grid,heads,window", [((32, 48), 6, 3), ((32, 32), 20, 4)])
def test_cross_frame_kernels_match_definition(grid, heads, window):
    q, kv = _stream(grid, heads, window, "cuda")
    n = grid[0] * grid[1]
    for path in available_paths(q)[:-1]:                       # every kernel on this GPU (not the reference)
        op = CrossFrameMeros(grid, window, 7, path=path)
        for slot, frames in [(f, f + 1) for f in range(window)] + [(0, window), (1, window)]:     # fill, then wrap
            key = kv[0][:, :, S + slot * n: S + (slot + 1) * n]
            value = kv[1][:, :, S + slot * n: S + (slot + 1) * n]
            keys, values = kv[0][:, :, :S + frames * n], kv[1][:, :, :S + frames * n]
            out = op(q, key, value, keys, values, slot, frames)
            ref = cross_frame_reference(q, keys, values, grid, window, 7, slot, frames, special=S)
            assert torch.isfinite(out).all(), path
            assert _rel(out, ref) < 1e-2, (path, slot, frames)


# ----------------------------------------------------------------------------------------------- the model
def _tiny_model():
    depth_pro_2 = pytest.importorskip("depth_pro_2")
    torch.manual_seed(0)
    model = depth_pro_2.DepthPro2(backbone_preset="vit_small_patch16_dinov3", reassembled_blocks=(2, 5, 8, 11),
                                  cross_frame_blocks=(5, 7, 9, 11), dims_reassemble=(48, 96, 192, 384), dim_decoder=64,
                                  fov=False, precision=torch.bfloat16)
    return model.cuda().eval().requires_grad_(False)


def _frames(t, size, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.rand(t, 3, *size, generator=g, device="cuda")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_depth_pro_2_is_detected_and_restored():
    model = _tiny_model()
    assert meros.find_adapter(model).name == "depth_pro_2"
    x = _frames(1, (512, 512))
    with torch.no_grad():
        before = model.predict_inverse_depth(x)
        handle = meros.apply_meros(model, r=8)
        out = model.predict_inverse_depth(x)
        assert torch.isfinite(out).all() and out.shape == before.shape
        assert len(handle.modules) == 12 and handle.last_paths()
        handle.remove()
        assert torch.equal(model.predict_inverse_depth(x), before)
    with pytest.raises(ValueError):
        with meros.apply_meros(model, r=8), torch.no_grad():
            model.predict_inverse_depth(_frames(1, (512, 384)))       # 384 is not a multiple of 256


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_single_window_frames_match_exact_streaming():
    """At 256 x 256 px a frame is one 16 x 16 window, so MEROS (all blocks, cross-frame blocks with a key-value cache
    included) computes exact attention: streaming, buffered clips and single frames must match the official model."""
    from depth_pro_2.network.encoder import KVCache
    model = _tiny_model()
    frames = _frames(5, (256, 256))

    def stream():
        cache = KVCache(3)
        return torch.cat([model.predict_inverse_depth(f[None], cache) for f in frames])
    with torch.no_grad():
        exact_stream, exact_clip = stream(), model.predict_inverse_depth(frames[:3])
        with meros.apply_meros(model, r=8):
            meros_stream, meros_clip = stream(), model.predict_inverse_depth(frames[:3])
    assert _rel(meros_stream, exact_stream) < 2e-2
    assert _rel(meros_clip, exact_clip) < 2e-2
