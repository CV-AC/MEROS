"""Drop MEROS into a pretrained ViT without changing its weights.

``apply_meros(model, r=8)`` replaces the global self-attention of every transformer block. Two mechanisms:

* **DINOv3 (official repository, facebookresearch/dinov3)**: each ``SelfAttention.compute_attention`` is replaced; q / k are
  rotated with a fused RoPE kernel and the MEROS operator runs on the rotated q, k and v (the paper's deployment path).
* **Every other model** (Hugging Face transformers: DINOv2, DINOv3-HF, MAE, SigLIP / SigLIP 2, CLIP, ViT, ...; timm: DeiT III,
  EVA-02, ViT, ...): the call to ``torch.nn.functional.scaled_dot_product_attention`` made *inside* each visual
  self-attention module is routed to MEROS. q and k therefore arrive after the model's own q/k-norm, RoPE and scaling.
  Hugging Face models are switched to ``attn_implementation="sdpa"``; timm models must use their fused SDPA path.

The patch grid is read from the image tensor of each forward call (``rows = H / patch``, ``cols = W / patch``); the image
side must be a multiple of ``16 * patch`` pixels (see :func:`meros.pad_to_multiple`). The number of special tokens
(CLS, registers) is ``T - rows * cols`` and they must precede the patch tokens. r = 1 leaves the model unchanged.
"""
from __future__ import annotations

import contextvars
import math
import types
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from .op import MerosOp
from .reference import EXACT_SDPA

_ACTIVE = contextvars.ContextVar("meros_active_module", default=None)
_INSTALLED = 0                       # number of live handles that use the SDPA interception


@dataclass
class MerosHandle:
    """Returned by :func:`apply_meros`. ``remove()`` restores the original attention."""
    model: nn.Module
    r: int
    seed: int
    path: str
    patch_size: int
    family: str
    modules: list = field(default_factory=list)
    _restore: list = field(default_factory=list)
    grid: Optional[tuple] = None
    _calls: int = 0                  # MEROS calls in the current forward (SDPA interception)
    _saw_image: bool = False         # the current forward received an image

    def remove(self):
        for fn in reversed(self._restore):
            fn()
        self._restore.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False

    def ops(self):
        """The MerosOp of each patched layer (after at least one forward)."""
        return [getattr(m, "_meros_ops", {}) for m in self.modules]

    def last_paths(self):
        return sorted({op.last_path for m in self.modules for op in getattr(m, "_meros_ops", {}).values() if op.last_path})


# ----------------------------------------------------------------------------------------------- helpers
def pad_to_multiple(x: torch.Tensor, multiple: int, value: float = 0.0) -> torch.Tensor:
    """Pad an image batch [B, C, H, W] at the bottom / right so that H and W are multiples of ``multiple``
    (use ``16 * patch_size``; the padded tokens take part in attention)."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % multiple, (-w) % multiple
    if ph == 0 and pw == 0:
        return x
    return F.pad(x, (0, pw, 0, ph), value=value)


def _image_tensor(args, kwargs):
    for name in ("pixel_values", "x", "images", "image"):
        t = kwargs.get(name)
        if isinstance(t, torch.Tensor) and t.ndim == 4:
            return t
    for t in args:
        if isinstance(t, torch.Tensor) and t.ndim == 4:
            return t
    return None


def _patch_size(model) -> int:
    """Patch size from the stride of the patch-embedding convolution (falls back to the model config)."""
    embed = _patch_embed_module(model)
    if embed is not None:
        convs = [embed] if isinstance(embed, nn.Conv2d) else [m for m in embed.modules() if isinstance(m, nn.Conv2d)]
        if convs:
            return int(convs[0].stride[0])
    cfg = getattr(model, "config", None)
    for sub in (cfg, getattr(cfg, "vision_config", None), getattr(cfg, "backbone_config", None)):
        p = getattr(sub, "patch_size", None)
        if p is not None:
            return int(p[0] if isinstance(p, (tuple, list)) else p)
    raise ValueError("cannot infer the patch size; pass patch_size=")


def _is_official_dinov3(model):
    blocks = getattr(model, "blocks", None)
    return (blocks is not None and len(blocks) > 0 and hasattr(blocks[0], "attn")
            and hasattr(blocks[0].attn, "compute_attention") and hasattr(model, "rope_embed"))


_EXCLUDE = ("pool", "head", "decoder", "text", "merger", "projector", "language_model", "llm")


def attention_modules(model: nn.Module) -> list:
    """Visual self-attention modules of a HF / timm ViT in depth order: the outermost modules that own qkv or q/k/v
    projections (the SDPA call of the layer happens inside their forward)."""
    found = []
    for name, module in model.named_modules():
        if any(x in name.lower() for x in _EXCLUDE):
            continue
        if any(name.startswith(n + ".") for n, _ in found):
            continue
        if hasattr(module, "qkv") or all(hasattr(module, x) for x in ("q_proj", "k_proj", "v_proj")) or \
                all(hasattr(module, x) for x in ("query", "key", "value")):
            found.append((name, module))
    return found


def _use_sdpa(model: nn.Module) -> None:
    """Switch Hugging Face models (or their sub-models, e.g. the backbone of a depth model) to the SDPA attention path."""
    if not hasattr(model, "set_attn_implementation"):
        return
    try:
        model.set_attn_implementation("sdpa")
    except ValueError:                                  # wrapper without SDPA support: switch the sub-models that have it
        for sub in model.children():
            _use_sdpa(sub)


def _patch_embed_module(model: nn.Module):
    """The module that receives the image tensor (its forward pre-hook sees [B, C, H, W])."""
    if hasattr(model, "patch_embed"):
        return model.patch_embed
    for name, module in model.named_modules():
        if name.endswith(("patch_embeddings", "patch_embedding", "patch_embed")):
            return module
    return None


# ----------------------------------------------------------------------------------------------- SDPA interception
def _scoped_sdpa(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, **kw):
    active = _ACTIVE.get()
    if active is None:
        return EXACT_SDPA(query, key, value, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal, scale=scale,
                          enable_gqa=enable_gqa, **kw)
    module, handle = active
    if attn_mask is not None or is_causal or dropout_p or enable_gqa:
        raise NotImplementedError("MEROS: attention mask / causal / dropout / GQA are not supported in a patched ViT layer")
    token = _ACTIVE.set(None)            # SDPA calls made by MEROS itself go to the original SDPA
    handle._calls += 1
    try:
        return _layer_op(module, handle, query)(query, key, value, scale=scale)
    finally:
        _ACTIVE.reset(token)


def _layer_op(module, handle, q):
    grid = handle.grid
    if grid is None:
        raise RuntimeError("MEROS: patch grid unknown (no 4-D image tensor seen by the model's forward)")
    special = q.shape[2] - grid[0] * grid[1]
    if special < 0:
        raise RuntimeError(f"MEROS: {q.shape[2]} tokens < patch grid {grid}")
    key = (grid, special)
    ops = module._meros_ops
    if key not in ops:
        ops[key] = MerosOp(grid, special, module._meros_layer, handle.r, handle.seed, handle.path)
    return ops[key]


def _install_sdpa():
    global _INSTALLED
    if _INSTALLED == 0:
        F.scaled_dot_product_attention = _scoped_sdpa
        torch.nn.functional.scaled_dot_product_attention = _scoped_sdpa
    _INSTALLED += 1

    def uninstall():
        global _INSTALLED
        _INSTALLED -= 1
        if _INSTALLED == 0:
            F.scaled_dot_product_attention = EXACT_SDPA
            torch.nn.functional.scaled_dot_product_attention = EXACT_SDPA
    return uninstall


# ----------------------------------------------------------------------------------------------- DINOv3 (official)
def _dinov3_compute(handle):
    from .kernels.rope import rope_qk

    def compute(self, qkv, attn_bias=None, rope=None):
        if attn_bias is not None:
            raise NotImplementedError("MEROS: attn_bias is not supported in DINOv3 layers")
        b, t, _ = qkv.shape
        h = self.num_heads
        d = self.qkv.in_features // h
        q, k, v = [x.transpose(1, 2) for x in qkv.reshape(b, t, 3, h, d).unbind(2)]
        if rope is not None:
            q, k = rope_qk(self, q, k, rope)
        return _layer_op(self, handle, q)(q, k, v).transpose(1, 2).reshape(b, t, -1)
    return compute


# ----------------------------------------------------------------------------------------------- public API
def apply_meros_vit(model: nn.Module, r: int = 8, *, seed: int = 17, path: str = "auto", patch_size: Optional[int] = None,
                layers: Optional[list] = None) -> MerosHandle:
    """Replace the global self-attention of a ViT backbone by MEROS (in place, no weight change).

    Usually called through :func:`meros.apply_meros`, which picks the integration for the model type.

    Args:
        model: a ViT backbone (official DINOv3, Hugging Face vision model, or timm ViT). For a Hugging Face model with a
            vision tower inside (e.g. ``CLIPModel``), pass the vision tower.
        r: budget 2 / 4 / 8 (1 = keep exact attention). Larger r = faster, slightly less accurate.
        seed: sampling seed.
        path: kernel path, ``"auto"`` (fastest measured) or one of :data:`meros.ALL_PATHS`.
        patch_size: override the inferred patch size.
        layers: optional list of layer indices to patch (default: all).

    Returns a :class:`MerosHandle`; call ``handle.remove()`` to restore the model.
    """
    if r not in (1, 2, 4, 8):
        raise ValueError("r must be 1, 2, 4 or 8")
    family = "dinov3" if _is_official_dinov3(model) else "sdpa"
    p = patch_size or _patch_size(model)
    handle = MerosHandle(model=model, r=r, seed=seed, path=path, patch_size=p, family=family)
    if r == 1:
        return handle
    if family == "dinov3":
        modules = [(f"blocks.{i}.attn", b.attn) for i, b in enumerate(model.blocks)]
    else:
        modules = attention_modules(model)
        if not modules:
            raise ValueError("no visual self-attention module found")
        _use_sdpa(model)
        for _, m in modules:
            if getattr(m, "fused_attn", True) is False:
                m.fused_attn = True            # timm: make the layer call F.scaled_dot_product_attention
    if any(hasattr(m, "_meros_layer") for _, m in modules):
        raise RuntimeError("model already patched by MEROS; call remove() on the previous handle first")
    for layer, (_, m) in enumerate(modules):
        if layers is not None and layer not in layers:
            continue
        m._meros_layer = layer
        m._meros_ops = {}
        handle.modules.append(m)

    # patch grid from the image of each forward (patch-embedding input; the root forward as a fallback)
    def set_grid(x):
        h, w = x.shape[-2:]
        if h % (16 * p) or w % (16 * p):
            raise ValueError(f"MEROS: image {h}x{w} must be a multiple of {16 * p} px (16 x patch {p}); "
                             "use meros.pad_to_multiple(x, 16 * patch)")
        handle.grid = (h // p, w // p)
        handle._saw_image = True

    def root_hook(mod, args, kwargs):
        handle._calls, handle._saw_image = 0, False
        x = _image_tensor(args, kwargs)
        if x is None:
            return None
        set_grid(x)
        if type(mod).__name__ == "ViTMAEModel" and kwargs.get("noise") is None:
            # MAE shuffles tokens with random noise even at mask_ratio 0; increasing noise keeps the raster order
            if getattr(mod.config, "mask_ratio", 0.0) != 0.0:
                raise ValueError("MEROS: load ViTMAEModel with mask_ratio=0.0")
            n = handle.grid[0] * handle.grid[1]
            noise = (torch.arange(n, device=x.device, dtype=torch.float32) / n)[None].expand(x.shape[0], -1).contiguous()
            return args, dict(kwargs, noise=noise)
        return None

    def embed_hook(mod, args):
        if args and isinstance(args[0], torch.Tensor) and args[0].ndim == 4:
            set_grid(args[0])
        return None
    handle._restore.append(model.register_forward_pre_hook(root_hook, with_kwargs=True).remove)
    embed = _patch_embed_module(model)
    if embed is not None:
        handle._restore.append(embed.register_forward_pre_hook(embed_hook).remove)

    if family == "dinov3":
        compute = _dinov3_compute(handle)
        for m in handle.modules:
            original = m.compute_attention
            m.compute_attention = types.MethodType(compute, m)
            handle._restore.append(lambda m=m, original=original: setattr(m, "compute_attention", original))
    else:
        handle._restore.append(_install_sdpa())

        def check_calls(mod, args, output):
            # A layer whose attention does not go through SDPA (explicit q @ k^T, xFormers, a custom kernel) would run
            # exact attention without any sign of it; refuse instead.
            if handle._saw_image and handle._calls == 0:
                raise RuntimeError(
                    f"MEROS was applied to {len(handle.modules)} attention layers of {type(model).__name__}, but none of "
                    "them called torch.nn.functional.scaled_dot_product_attention during this forward, so the model ran "
                    "its own attention. Models built on the official DINOv2 code (Depth Anything V2, MoGe) use the "
                    "'dinov2' adapter; for other models register an adapter (docs/TUTORIAL.md, section 10).")
            return None
        handle._restore.append(model.register_forward_hook(check_calls).remove)
        for m in handle.modules:
            def before(mod, args, m=m):
                _ACTIVE.set((m, handle))

            def after(mod, args, output):
                _ACTIVE.set(None)
            h1 = m.register_forward_pre_hook(before)
            h2 = m.register_forward_hook(after, always_call=True)
            handle._restore.extend([h1.remove, h2.remove])
    for m in handle.modules:
        handle._restore.append(lambda m=m: [delattr(m, a) for a in ("_meros_layer", "_meros_ops") if hasattr(m, a)])
    return handle


__all__ = ["apply_meros_vit", "MerosHandle", "pad_to_multiple", "attention_modules"]
