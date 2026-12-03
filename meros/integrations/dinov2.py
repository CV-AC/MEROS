"""MEROS for ViTs built on the official DINOv2 code: ``facebookresearch/dinov2`` (torch.hub), Depth Anything V2
(``DepthAnything/Depth-Anything-V2``) and MoGe-1 / 2 / 3 (``microsoft/MoGe``), the depth and point-map models of the paper.

These repositories compute attention inside their own ``Attention`` / ``MemEffAttention`` modules, with an explicit
``q @ k^T``, with xFormers or with SDPA depending on the repository and on whether xFormers is installed. MEROS therefore
replaces the forward of the attention module of every encoder block instead of intercepting SDPA. Only the blocks of the
DINOv2 encoder change; the DPT head of Depth Anything, and the neck, heads and sparse refiner of MoGe run unchanged.

    handle = meros.apply_meros(model, r=8)       # picks this integration for DepthAnythingV2 / MoGeModel / DINOv2 hub models

The encoder token grid must be a multiple of 16 patches in both directions (224 px for patch 14). Depth Anything V2 takes
the image size you pass to ``model(x)``; MoGe derives its token grid from ``num_tokens`` and the aspect ratio of the image.
:func:`fit_to_grid` resizes an image to the nearest valid size and :func:`moge_num_tokens` gives the matching ``num_tokens``:

    x = fit_to_grid(image)                                        # [B, 3, H, W], H and W multiples of 224
    depth = dav2(normalize(x))                                    # Depth Anything V2 (official)
    out = moge.infer(x, num_tokens=moge_num_tokens(x))            # MoGe: token grid exactly (H / 14, W / 14)

See docs/integrations/depth.md.
"""
from __future__ import annotations

import types
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..op import MerosOp
from ..patch import MerosHandle

WINDOW = 16


# ----------------------------------------------------------------------------------------------- detection
def _blocks(vit: nn.Module) -> list:
    """Transformer blocks of an official DINOv2 ViT in depth order (also when they are grouped in ``BlockChunk``s)."""
    out = []
    for b in vit.blocks:
        if hasattr(b, "attn"):
            out.append(b)
        else:
            out.extend(c for c in b if hasattr(c, "attn"))
    return out


def is_dinov2_vit(module: nn.Module) -> bool:
    """True for a ``DinoVisionTransformer`` of the official DINOv2 code (and its copies in Depth Anything V2 and MoGe)."""
    if not (hasattr(module, "blocks") and hasattr(module, "patch_embed") and hasattr(module, "cls_token")
            and hasattr(module, "prepare_tokens_with_masks")):
        return False
    try:
        blocks = _blocks(module)
    except TypeError:
        return False
    if not blocks:
        return False
    attn = blocks[0].attn
    return (hasattr(attn, "qkv") and hasattr(attn, "num_heads") and hasattr(attn, "proj")
            and not hasattr(attn, "compute_attention") and not hasattr(module, "rope_embed"))


def dinov2_backbones(model: nn.Module) -> list:
    """``(name, vit)`` for every official-DINOv2 ViT inside ``model`` (outermost ones; the model itself may be one)."""
    found = []
    for name, module in model.named_modules():
        if any(name.startswith(n + ".") for n, _ in found):
            continue
        if is_dinov2_vit(module):
            found.append((name, module))
    return found


def _patch_size(vit: nn.Module) -> int:
    p = getattr(vit.patch_embed, "patch_size", None)
    if p is not None:
        return int(p[0] if isinstance(p, (tuple, list)) else p)
    return int(vit.patch_embed.proj.stride[0])


# ----------------------------------------------------------------------------------------------- the patched attention
def _meros_forward(self, x: torch.Tensor, attn_bias=None) -> torch.Tensor:
    if attn_bias is not None:
        raise NotImplementedError("MEROS: attn_bias (nested tensors / masks) is not supported in DINOv2 attention layers")
    handle = self._meros_handle
    if handle.grid is None:
        raise RuntimeError("MEROS: patch grid unknown (the patch embedding has not seen an image)")
    b, t, c = x.shape
    h = self.num_heads
    d = c // h
    q, k, v = self.qkv(x).reshape(b, t, 3, h, d).permute(2, 0, 3, 1, 4).unbind(0)
    rows, cols = handle.grid
    special = t - rows * cols
    if special < 0:
        raise RuntimeError(f"MEROS: {t} tokens < patch grid {handle.grid}")
    key = (handle.grid, special)
    op = self._meros_ops.get(key)
    if op is None:
        op = self._meros_ops[key] = MerosOp(handle.grid, special, self._meros_layer, handle.r, handle.seed, handle.path)
    scale = getattr(self, "scale", None)
    if scale is not None and abs(scale - d ** -0.5) <= 1e-6 * d ** -0.5:
        scale = None                                    # default scale: the fast kernel paths apply
    out = op(q, k, v, scale=scale)
    x = out.transpose(1, 2).reshape(b, t, c)
    x = self.proj(x)
    return self.proj_drop(x) if hasattr(self, "proj_drop") else x


# ----------------------------------------------------------------------------------------------- public API
def apply_meros_dinov2(model: nn.Module, r: int = 8, *, seed: int = 17, path: str = "auto",
                       layers: Optional[list] = None) -> MerosHandle:
    """Replace the self-attention of the official-DINOv2 encoder(s) inside ``model`` by MEROS, in place.

    Args:
        model: a ``DinoVisionTransformer`` or a model that contains one (``DepthAnythingV2``, ``MoGeModel``, ...).
        r: budget 2 / 4 / 8 (1 keeps exact attention).
        seed: sampling seed.
        path: kernel path, ``"auto"`` (fastest measured) or one of :data:`meros.ALL_PATHS`.
        layers: optional list of block indices to replace (default: all).

    Returns a :class:`meros.MerosHandle`; ``handle.remove()`` restores the model.
    """
    if r not in (1, 2, 4, 8):
        raise ValueError("r must be 1, 2, 4 or 8")
    vits = dinov2_backbones(model)
    if not vits:
        raise ValueError("no official-DINOv2 ViT (DinoVisionTransformer) found in the model")
    if len(vits) > 1:
        raise NotImplementedError(f"{len(vits)} DINOv2 encoders found ({[n for n, _ in vits]}); apply MEROS to each one")
    _, vit = vits[0]
    p = _patch_size(vit)
    handle = MerosHandle(model=model, r=r, seed=seed, path=path, patch_size=p, family="dinov2")
    if r == 1:
        return handle
    attns = [blk.attn for blk in _blocks(vit)]
    if any(hasattr(a, "_meros_layer") for a in attns):
        raise RuntimeError("model already patched by MEROS; call remove() on the previous handle first")

    def set_grid(module, args):
        x = args[0] if args else None
        if isinstance(x, torch.Tensor) and x.ndim == 4:
            hh, ww = x.shape[-2:]
            if hh % (WINDOW * p) or ww % (WINDOW * p):
                raise ValueError(f"MEROS: encoder input {hh}x{ww} must be a multiple of {WINDOW * p} px "
                                 f"(16 x patch {p}); use meros.integrations.dinov2.fit_to_grid")
            handle.grid = (hh // p, ww // p)
        return None
    handle._restore.append(vit.patch_embed.register_forward_pre_hook(set_grid).remove)

    for layer, attn in enumerate(attns):
        if layers is not None and layer not in layers:
            continue
        attn._meros_layer = layer
        attn._meros_ops = {}
        attn._meros_handle = handle
        had_own = "forward" in attn.__dict__
        original = attn.__dict__.get("forward")
        attn.forward = types.MethodType(_meros_forward, attn)
        handle.modules.append(attn)

        def restore(attn=attn, had_own=had_own, original=original):
            if had_own:
                attn.forward = original
            else:
                del attn.forward
            for a in ("_meros_layer", "_meros_ops", "_meros_handle"):
                if hasattr(attn, a):
                    delattr(attn, a)
        handle._restore.append(restore)
    return handle


# ----------------------------------------------------------------------------------------------- input helpers
def fit_to_grid(x: torch.Tensor, patch: int = 14, size: Optional[tuple] = None, mode: str = "bicubic") -> torch.Tensor:
    """Resize an image batch ``[B, 3, H, W]`` (or ``[3, H, W]``) so that both sides are multiples of ``16 * patch`` px.

    By default each side goes to the nearest multiple (at least one 16 x 16 window), which keeps the native resolution
    as closely as possible; ``size=(H, W)`` asks for another target, rounded the same way. Depth and point-map models
    resize their input anyway, so resizing (rather than padding) leaves their outputs aligned with the image.
    """
    if not x.is_floating_point():
        raise ValueError("pass a floating-point image")
    squeeze = x.ndim == 3
    if squeeze:
        x = x[None]
    unit = WINDOW * patch
    h, w = size if size is not None else x.shape[-2:]
    th, tw = max(unit, round(h / unit) * unit), max(unit, round(w / unit) * unit)
    if (th, tw) != tuple(x.shape[-2:]):
        dtype = x.dtype
        x = F.interpolate(x.float(), (th, tw), mode=mode, align_corners=False, antialias=True).to(dtype)
    return x[0] if squeeze else x


def moge_num_tokens(x: torch.Tensor, patch: int = 14) -> int:
    """``num_tokens`` for ``MoGeModel.forward`` / ``infer`` that makes MoGe use the token grid ``(H / patch, W / patch)``
    of an image already sized by :func:`fit_to_grid` (MoGe picks ``round(sqrt(num_tokens / aspect))`` rows)."""
    h, w = x.shape[-2:]
    if h % (WINDOW * patch) or w % (WINDOW * patch):
        raise ValueError(f"image {h}x{w}: resize it with fit_to_grid first (multiples of {WINDOW * patch} px)")
    rows, cols = h // patch, w // patch
    a = w / h
    if round((rows * cols / a) ** 0.5) != rows or round((rows * cols * a) ** 0.5) != cols:   # pragma: no cover
        raise RuntimeError("MoGe would not reproduce the token grid for this aspect ratio")
    return rows * cols


__all__ = ["apply_meros_dinov2", "dinov2_backbones", "is_dinov2_vit", "fit_to_grid", "moge_num_tokens"]
