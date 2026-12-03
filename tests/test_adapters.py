"""meros.apply_meros on small randomly initialised foundation-model architectures (CPU; reference path).

For each model: the right adapter is chosen, r = 1 leaves the model unchanged, a one-window input (no far field) gives
exact attention, a larger input runs and differs from exact attention by a moderate amount, and ``remove()`` restores
the original model bit-exactly.
"""
import pytest
import torch

import meros

transformers = pytest.importorskip("transformers")
timm = pytest.importorskip("timm")

SMALL = dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128)


def _hf(model_cls, config_cls, kwargs=None, **cfg):
    torch.manual_seed(0)
    model = model_cls(config_cls(**cfg)).eval()
    kwargs = kwargs or {}

    def forward(m, x):
        out = m(pixel_values=x, **kwargs)
        return out.predicted_depth if hasattr(out, "predicted_depth") else out.last_hidden_state
    return model, forward


def _timm(name, **kw):
    torch.manual_seed(0)
    model = timm.create_model(name, pretrained=False, dynamic_img_size=True, **kw).eval()
    return model, lambda m, x: m.forward_features(x)


def _mae():
    """MAE shuffles tokens with random noise; a fixed increasing noise keeps the exact reference deterministic."""
    torch.manual_seed(0)
    model = transformers.ViTMAEModel(transformers.ViTMAEConfig(patch_size=16, image_size=256, mask_ratio=0.0, **SMALL)).eval()

    def forward(m, x):
        n = (x.shape[-2] // 16) * (x.shape[-1] // 16)
        noise = (torch.arange(n, dtype=torch.float32) / n)[None]
        return m(pixel_values=x, interpolate_pos_encoding=True, noise=noise).last_hidden_state
    return model, forward


def _depth_anything():
    backbone = transformers.Dinov2Config(**dict(SMALL, num_hidden_layers=4), patch_size=14, image_size=224,
                                         out_indices=[1, 2, 3, 4], reshape_hidden_states=False)
    cfg = transformers.DepthAnythingConfig(backbone_config=backbone, reassemble_hidden_size=64, patch_size=14,
                                           neck_hidden_sizes=[16, 32, 32, 32], fusion_hidden_size=32, head_hidden_size=16)
    torch.manual_seed(0)
    model = transformers.DepthAnythingForDepthEstimation(cfg).eval()
    return model, lambda m, x: m(pixel_values=x).predicted_depth


MODELS = {
    "dinov2": (lambda: _hf(transformers.Dinov2Model, transformers.Dinov2Config, patch_size=14, image_size=224, **SMALL), 14),
    "dinov2_registers": (lambda: _hf(transformers.Dinov2WithRegistersModel, transformers.Dinov2WithRegistersConfig,
                                     patch_size=14, image_size=224, num_register_tokens=4, **SMALL), 14),
    "dinov3_hf": (lambda: _hf(transformers.DINOv3ViTModel, transformers.DINOv3ViTConfig, patch_size=16,
                              num_register_tokens=4, **SMALL), 16),
    "mae": (lambda: _mae(), 16),
    "vit": (lambda: _hf(transformers.ViTModel, transformers.ViTConfig, dict(interpolate_pos_encoding=True),
                        patch_size=16, image_size=256, **SMALL), 16),
    "clip": (lambda: _hf(transformers.CLIPVisionModel, transformers.CLIPVisionConfig, dict(interpolate_pos_encoding=True),
                         patch_size=16, image_size=256, **SMALL), 16),
    "siglip": (lambda: _hf(transformers.SiglipVisionModel, transformers.SiglipVisionConfig,
                           dict(interpolate_pos_encoding=True), patch_size=16, image_size=256, **SMALL), 16),
    "depth_anything": (_depth_anything, 14),
    "deit3": (lambda: _timm("deit3_small_patch16_224"), 16),
    "eva02": (lambda: _timm("eva02_tiny_patch14_224"), 14),
    "vit_registers": (lambda: _timm("vit_tiny_patch16_224", reg_tokens=4), 16),
}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_foundation_model(name):
    build, patch = MODELS[name]
    model, forward = build()
    assert meros.find_adapter(model).name == "vit"
    one_window = torch.randn(1, 3, 16 * patch, 16 * patch)
    two_windows = torch.randn(1, 3, 16 * patch, 32 * patch)
    with torch.no_grad():
        ref_one, ref_two = forward(model, one_window), forward(model, two_windows)
        with meros.apply_meros(model, r=1):
            assert torch.equal(forward(model, two_windows), ref_two)
        handle = meros.apply_meros(model, r=4)
        assert len(handle.modules) > 0
        out_one = forward(model, one_window)
        out_two = forward(model, two_windows)
        handle.remove()
        back = forward(model, two_windows)
    assert (out_one - ref_one).abs().max() <= 1e-4 * ref_one.abs().max().clamp_min(1)
    assert torch.isfinite(out_two).all()
    assert 0 < ((out_two - ref_two).norm() / ref_two.norm()) < 0.5
    assert torch.equal(back, ref_two)


def test_official_dinov3_is_detected():
    class Attn(torch.nn.Module):
        def compute_attention(self, qkv, attn_bias=None, rope=None):
            return qkv

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

    class FakeDinov3(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = torch.nn.ModuleList([Block()])
            self.rope_embed = torch.nn.Identity()
    assert meros.find_adapter(FakeDinov3()).name == "dinov3"


def test_register_custom_adapter():
    calls = []

    class MyNet(torch.nn.Module):
        pass

    meros.register_adapter("my_net", lambda m: isinstance(m, MyNet), lambda m, r, seed, **kw: calls.append((r, seed)),
                           priority=50)
    try:
        meros.apply_meros(MyNet(), r=4, seed=29)
        assert calls == [(4, 29)]
        with pytest.raises(ValueError):
            meros.register_adapter("my_net", lambda m: False, lambda m, r, seed, **kw: None)
    finally:
        import importlib
        importlib.import_module("meros.registry")._REGISTRY.pop("my_net")


def test_unknown_model():
    with pytest.raises(NotImplementedError):
        meros.apply_meros(torch.nn.Linear(4, 4))
