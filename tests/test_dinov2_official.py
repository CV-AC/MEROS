"""The ``dinov2`` integration (official DINOv2 code, as copied in Depth Anything V2 and MoGe) and the guard against a
patched model that never reaches MEROS. CPU, reference path, small random models that follow the official classes."""
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import meros
from meros.integrations.dinov2 import fit_to_grid, moge_num_tokens


class PatchEmbed(nn.Module):
    def __init__(self, patch=14, dim=64):
        super().__init__()
        self.patch_size = (patch, patch)
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    """Official DINOv2 / Depth Anything V2 attention: explicit q @ k^T (no SDPA call)."""

    def __init__(self, dim=64, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(0.0)

    def forward(self, x, attn_bias=None):
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        x = ((q @ k.transpose(-2, -1)).softmax(-1) @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class SdpaAttention(Attention):
    """MoGe's copy: the same module calling SDPA."""

    def forward(self, x, attn_bias=None):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias).permute(0, 2, 1, 3).reshape(b, n, c)
        return self.proj_drop(self.proj(x))


class Block(nn.Module):
    def __init__(self, attn_cls):
        super().__init__()
        self.norm1 = nn.LayerNorm(64)
        self.attn = attn_cls()

    def forward(self, x):
        return x + self.attn(self.norm1(x))


class DinoVisionTransformer(nn.Module):
    def __init__(self, attn_cls=Attention, registers=0, depth=2):
        super().__init__()
        self.patch_embed = PatchEmbed()
        self.cls_token = nn.Parameter(torch.randn(1, 1, 64) * 0.02)
        self.register_tokens = nn.Parameter(torch.randn(1, registers, 64) * 0.02) if registers else None
        self.blocks = nn.ModuleList([Block(attn_cls) for _ in range(depth)])

    def prepare_tokens_with_masks(self, x, masks=None):
        x = self.patch_embed(x)
        x = torch.cat((self.cls_token.expand(len(x), -1, -1), x), 1)
        if self.register_tokens is not None:
            x = torch.cat((x[:, :1], self.register_tokens.expand(len(x), -1, -1), x[:, 1:]), 1)
        return x

    def forward(self, x):
        x = self.prepare_tokens_with_masks(x)
        for blk in self.blocks:
            x = blk(x)
        return x


class Refiner(nn.Module):
    """A non-encoder module with its own qkv attention (as in MoGe-3's sparse refiner): must stay untouched."""

    def __init__(self):
        super().__init__()
        self.attn = SdpaAttention()

    def forward(self, x):
        return self.attn(x)


class DepthModel(nn.Module):
    """Depth Anything V2 / MoGe layout: a DINOv2 encoder plus decoder parts."""

    def __init__(self, attn_cls, registers=0):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.backbone = DinoVisionTransformer(attn_cls, registers)
        self.refiner = Refiner()
        self.head = nn.Linear(64, 1)

    def forward(self, x):
        t = self.encoder.backbone(x)
        return self.head(self.refiner(t))


@pytest.mark.parametrize("attn_cls,registers", [(Attention, 0), (SdpaAttention, 4)])
def test_dinov2_family(attn_cls, registers):
    torch.manual_seed(0)
    model = DepthModel(attn_cls, registers).eval()
    assert meros.find_adapter(model).name == "dinov2"
    one, two = torch.randn(1, 3, 224, 224), torch.randn(1, 3, 224, 448)
    with torch.no_grad():
        ref_one, ref_two = model(one), model(two)
        handle = meros.apply_meros(model, r=4)
        assert len(handle.modules) == 2 and model.refiner.attn not in handle.modules
        out_one, out_two = model(one), model(two)
        assert handle.last_paths() == ["reference"]
        handle.remove()
        back = model(two)
    assert (out_one - ref_one).abs().max() <= 1e-4 * ref_one.abs().max().clamp_min(1)     # one window: exact
    assert 0 < ((out_two - ref_two).norm() / ref_two.norm()) < 0.5
    assert torch.equal(back, ref_two)
    assert not any(hasattr(b.attn, "_meros_ops") for b in model.encoder.backbone.blocks)


def test_dinov2_bad_size():
    model = DinoVisionTransformer().eval()
    with meros.apply_meros(model, r=8), pytest.raises(ValueError, match="multiple of 224"):
        model(torch.randn(1, 3, 224, 238))


def test_fit_to_grid_and_moge_tokens():
    x = torch.rand(2, 3, 4032, 6048)
    y = fit_to_grid(x)
    assert y.shape[-2:] == (4032, 6048)                  # already 18 x 27 windows of 224 px
    z = fit_to_grid(torch.rand(3, 1000, 1500))
    assert z.shape == (3, 896, 1568)
    assert moge_num_tokens(z) == (896 // 14) * (1568 // 14)
    h, w = z.shape[-2:]
    a = w / h
    n = moge_num_tokens(z)
    assert (round((n / a) ** 0.5), round((n * a) ** 0.5)) == (h // 14, w // 14)       # MoGe's own rounding
    with pytest.raises(ValueError):
        moge_num_tokens(torch.rand(3, 1000, 1500))


class _PlainVit(nn.Module):
    """Not the DINOv2 layout (no prepare_tokens_with_masks) and no SDPA call: the generic adapter cannot reach it."""

    def __init__(self):
        super().__init__()
        self.patch_embed = PatchEmbed(patch=16)
        self.blocks = nn.ModuleList([Block(Attention)])

    def forward(self, x):
        t = self.patch_embed(x)
        for blk in self.blocks:
            t = blk(t)
        return t


def test_guard_against_silent_no_op():
    model = _PlainVit().eval()
    assert meros.find_adapter(model).name == "vit"
    handle = meros.apply_meros(model, r=8)
    with torch.no_grad(), pytest.raises(RuntimeError, match="none of them called"):
        model(torch.randn(1, 3, 256, 512))
    handle.remove()
    with torch.no_grad():
        model(torch.randn(1, 3, 256, 512))                # restored: no check any more
