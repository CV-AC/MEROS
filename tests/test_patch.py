"""apply_meros on small randomly initialised timm / Hugging Face ViTs (CPU, reference path)."""
import pytest
import torch

import meros

timm = pytest.importorskip("timm")


def _vit():
    torch.manual_seed(0)
    return timm.create_model("vit_tiny_patch16_224", pretrained=False, dynamic_img_size=True, reg_tokens=4).eval()


def test_r1_leaves_model_unchanged():
    model, x = _vit(), torch.randn(1, 3, 256, 512)
    with torch.no_grad():
        ref = model.forward_features(x)
        with meros.apply_meros(model, r=1):
            out = model.forward_features(x)
    assert torch.equal(out, ref)


def test_patch_and_remove():
    model, x = _vit(), torch.randn(1, 3, 256, 512)
    with torch.no_grad():
        ref = model.forward_features(x)
        handle = meros.apply_meros(model, r=2)
        out = model.forward_features(x)
        assert handle.grid == (16, 32)
        assert len(handle.modules) == len(model.blocks)
        assert 0 < ((out - ref).norm() / ref.norm()) < 0.5
        with pytest.raises(RuntimeError):
            meros.apply_meros(model, r=4)                  # already patched
        handle.remove()
        assert torch.equal(model.forward_features(x), ref)


def test_single_window_is_exact():
    """A 256 x 256 image is one 16 x 16 window: no far field, MEROS equals exact attention."""
    model, x = _vit(), torch.randn(1, 3, 256, 256)
    with torch.no_grad():
        ref = model.forward_features(x)
        with meros.apply_meros(model, r=8):
            out = model.forward_features(x)
    assert (out - ref).abs().max() < 1e-4


def test_bad_size_raises():
    model = _vit()
    with meros.apply_meros(model, r=8), pytest.raises(ValueError):
        model.forward_features(torch.randn(1, 3, 224, 224))


def test_huggingface_mae_keeps_token_order():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.ViTMAEConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                                    patch_size=16, image_size=256, mask_ratio=0.0)
    torch.manual_seed(0)
    model = transformers.ViTMAEModel(cfg).eval()
    x = torch.randn(1, 3, 256, 512)
    noise = (torch.arange(512.0) / 512)[None]
    with torch.no_grad(), meros.apply_meros(model, r=8):
        auto = model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state
        explicit = model(pixel_values=x, interpolate_pos_encoding=True, noise=noise).last_hidden_state
    assert torch.equal(auto, explicit)
