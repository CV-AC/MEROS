"""Hugging Face transformers SAM (``SamModel``, ``SamVisionModel``) for :mod:`meros.integrations.sam`.

The public functions of :mod:`meros.integrations.sam` dispatch here for transformers models. Only the vision encoder's
global-attention layers (``window_size == 0``) are replaced; the decomposed relative-position bias is built with each
layer's own ``get_rel_pos`` and added exactly to every key the kernel reads. See docs/integrations/vitmatte_sam.md.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..kernels.generic import GenericMeros

WINDOW = 16


def encoder(model: nn.Module) -> Optional[nn.Module]:
    """The ``SamVisionEncoder`` of a transformers ``SamModel`` / ``SamVisionModel`` (or the encoder itself), else None."""
    enc = getattr(model, "vision_encoder", model)
    layers = getattr(enc, "layers", None)
    if not type(enc).__module__.startswith("transformers.") or not layers:
        return None
    if not all(hasattr(layer, "window_size") and hasattr(getattr(layer, "attn", None), "get_rel_pos") for layer in layers):
        return None
    return enc


def is_hf_sam(model: nn.Module) -> bool:
    """True for a transformers ``SamModel``, ``SamVisionModel`` or ``SamVisionEncoder``."""
    return encoder(model) is not None


def global_attention(model: nn.Module) -> list:
    """[(layer index, attention module)] of the global-attention layers."""
    enc = encoder(model)
    if enc is None:
        raise TypeError(f"expected a transformers SamModel or SamVisionModel (got {type(model).__name__})")
    return [(i, layer.attn) for i, layer in enumerate(enc.layers) if layer.window_size == 0]


# ----------------------------------------------------------------------------------------------- resolution
def set_processor_resolution(processor, size: int):
    """Make a ``SamProcessor`` (or ``SamImageProcessor``) resize and pad to ``size`` px and normalise prompt
    coordinates for that size; mask inputs to ``size / 4``."""
    from transformers.image_utils import SizeDict
    ip = getattr(processor, "image_processor", processor)
    ip.size = SizeDict(longest_edge=size)
    ip.pad_size = SizeDict(height=size, width=size)
    ip.mask_size = SizeDict(longest_edge=size // 4)
    ip.mask_pad_size = SizeDict(height=size // 4, width=size // 4)
    if hasattr(processor, "target_size"):
        processor.target_size = size
    return processor


def set_resolution(model: nn.Module, size: int, processor=None) -> nn.Module:
    """Adapt a transformers SAM model built at 1024 px to a ``size`` x ``size`` input (``size`` multiple of 256).

    pos_embed is interpolated bicubically (align_corners=False) from the saved FP32 original table; the patch-embedding
    size check, the vision config and the prompt encoder's embedding / input sizes are updated; the global layers' rel-pos
    tables are resized by ``get_rel_pos`` itself. With ``processor``, it is updated too (:func:`set_processor_resolution`).
    """
    enc = encoder(model)
    if enc is None:
        raise TypeError(f"expected a transformers SamModel or SamVisionModel (got {type(model).__name__})")
    patch = enc.patch_embed.patch_size[0]
    if size % (WINDOW * patch):
        raise ValueError(f"size must be a multiple of {WINDOW * patch} px")
    g = size // patch
    if enc.pos_embed is not None:
        if not hasattr(enc, "_pos_embed_fp32_orig"):
            enc._pos_embed_fp32_orig = enc.pos_embed.detach().float().clone()
        src = enc._pos_embed_fp32_orig                                    # [1, g0, g0, C]
        if src.shape[1] == g:
            new = src
        else:
            new = F.interpolate(src.permute(0, 3, 1, 2), size=(g, g), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
        enc.pos_embed = nn.Parameter(new.to(device=enc.pos_embed.device, dtype=enc.pos_embed.dtype).contiguous(),
                                     requires_grad=False)
    enc.patch_embed.image_size = (size, size)
    enc.image_size = size
    enc.config.image_size = size
    pe = getattr(model, "prompt_encoder", None)
    if pe is not None:
        pe.image_embedding_size = (g, g)
        pe.input_image_size = size
        model.config.prompt_encoder_config.image_embedding_size = g
        model.config.prompt_encoder_config.image_size = size
    if processor is not None:
        set_processor_resolution(processor, size)
    return model


# ----------------------------------------------------------------------------------------------- shared pieces
def _qkv(attn, x):
    """The layer's own projection (as SamVisionAttention.forward): q, k, v [B*heads, N, d]."""
    B, H, W, _ = x.shape
    t = attn.qkv(x).reshape(B, H * W, 3, attn.num_attention_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = t.reshape(3, B * attn.num_attention_heads, H * W, -1).unbind(0)
    return q, k, v


def _out_proj(attn, o, B, H, W):
    o = o.view(B, attn.num_attention_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
    return attn.proj(o)


def _rel_terms(attn, q, H, W):
    """Decomposed bias terms of get_decomposed_rel_pos: rel_h [B*heads, N, H] (key row), rel_w [B*heads, N, W]."""
    Rh = attn.get_rel_pos(H, H, attn.rel_pos_h)
    Rw = attn.get_rel_pos(W, W, attn.rel_pos_w)
    b, n, d = q.shape
    r_q = q.reshape(b, H, W, d)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    return rel_h.reshape(b, n, H), rel_w.reshape(b, n, W)


# ----------------------------------------------------------------------------------------------- forwards
def meros_forward(attn, layer: int, r: int, seed: int, ops: dict) -> Callable:
    """MEROS in one global layer; returns ``(output, None)`` like the SDPA attention of transformers."""
    def forward(hidden_states, output_attentions=None):
        B, H, W, _ = hidden_states.shape
        if H % WINDOW or W % WINDOW:
            raise ValueError(f"MEROS: token grid {H}x{W} is not a multiple of {WINDOW}; "
                             "use set_resolution(model, S) with S a multiple of 256")
        q, k, v = _qkv(attn, hidden_states)
        bh, N, d = q.shape
        h = attn.num_attention_heads
        rel_h, rel_w = _rel_terms(attn, q, H, W) if attn.use_rel_pos else (None, None)
        if (H, W) not in ops:
            ops[(H, W)] = GenericMeros((H, W), 0, layer, r, seed=seed)
        o = ops[(H, W)](q.reshape(B, h, N, d), k.reshape(B, h, N, d), v.reshape(B, h, N, d), scale=attn.scale,
                        rel_h=rel_h, rel_w=rel_w)
        return _out_proj(attn, o.reshape(bh, N, d), B, H, W), None
    return forward


def exact_chunked_forward(attn, elems: int) -> Callable:
    """Exact attention with the arithmetic of the eager transformers layer, per chunk of query rows (<= ``elems`` score
    elements per chunk)."""
    def forward(hidden_states, output_attentions=None):
        B, H, W, _ = hidden_states.shape
        q, k, v = _qkv(attn, hidden_states)
        bh, N, d = q.shape
        rows = max(1, min(H, elems // (bh * N * W)))
        if attn.use_rel_pos:
            Rh = attn.get_rel_pos(H, H, attn.rel_pos_h)
            Rw = attn.get_rel_pos(W, W, attn.rel_pos_w)
        outs = []
        for r0 in range(0, H, rows):
            r1 = min(H, r0 + rows)
            qc = q[:, r0 * W:r1 * W]
            a = (qc * attn.scale) @ k.transpose(-2, -1)
            if attn.use_rel_pos:
                r_q = qc.reshape(bh, r1 - r0, W, d)
                rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh[r0:r1])
                rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
                bias = rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]
                a = (a.view(bh, r1 - r0, W, H, W) + bias).view(bh, (r1 - r0) * W, N)
            a = a.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
            outs.append(a @ v)
            del a
        return _out_proj(attn, torch.cat(outs, 1), B, H, W), None
    return forward


def cache_rel_pos(model: nn.Module, cache: dict) -> Callable:
    """Route every layer's ``get_rel_pos`` through ``cache`` (same values, computed once); returns the undo function."""
    patched = []
    for layer in encoder(model).layers:
        attn = layer.attn
        original = attn.get_rel_pos

        def cached(q_size, k_size, rel_pos, original=original):
            key = (q_size, k_size, rel_pos.data_ptr(), rel_pos.dtype, rel_pos.shape[0])
            if key not in cache:
                cache[key] = original(q_size, k_size, rel_pos)
            return cache[key]
        patched.append((attn, "get_rel_pos" in attn.__dict__, original))
        attn.get_rel_pos = cached

    def restore():
        for attn, had_own, original in reversed(patched):
            if had_own:
                attn.get_rel_pos = original
            else:
                del attn.get_rel_pos
    return restore


__all__ = ["is_hf_sam", "set_resolution", "set_processor_resolution", "global_attention"]
