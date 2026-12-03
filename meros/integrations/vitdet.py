"""MEROS for ViTDet backbones in Hugging Face transformers (``VitMatteForImageMatting``, ``VitDetBackbone``, ``VitDetModel``).

Only the global-attention blocks (``window_size == 0``; ViTMatte: 2, 5, 8, 11) are replaced; window blocks and the decoder
are untouched. The model's decomposed relative-position bias (built with its own ``get_rel_pos``) is added exactly to every
key the kernel reads. The padded image must be a multiple of 256 px (processor ``size_divisor=256``).
See docs/integrations/vitmatte_sam.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import torch
import torch.nn.functional as F
from torch import nn

from ..kernels.generic import GenericMeros

WINDOW = 16
PATCH = 16
SIZE_DIVISOR = WINDOW * PATCH          # 256 px: pad images to this multiple (processor ``size_divisor``)
EXACT_CHUNK = 1024                     # queries per chunk of the exact reference


# ----------------------------------------------------------------------------------------------- model structure
def _layers(model: nn.Module):
    """The ViTDet encoder layers of ``model`` (VitMatteForImageMatting -> .backbone; VitDetBackbone / VitDetModel)."""
    for cand in (model, getattr(model, "backbone", None)):
        enc = getattr(cand, "encoder", None)
        layers = getattr(enc, "layer", None)
        if layers is not None and len(layers) and all(hasattr(l, "window_size") and hasattr(l, "attention") for l in layers):
            return layers
    raise TypeError("expected a transformers VitMatteForImageMatting, VitDetBackbone or VitDetModel "
                    f"(got {type(model).__name__})")


def global_blocks(model: nn.Module) -> list:
    """Indices of the global-attention blocks (``window_size == 0``), e.g. [2, 5, 8, 11] for ViTMatte-S / -B."""
    return [i for i, layer in enumerate(_layers(model)) if layer.window_size == 0]


# ----------------------------------------------------------------------------------------------- shared pieces
def _qkv(attn, hidden_state):
    """The block's own projection (as VitDetAttention.forward): q, k, v [B, heads, N, d] (views, raster order)."""
    b, hh, ww, _ = hidden_state.shape
    qkv = attn.qkv(hidden_state).reshape(b, hh * ww, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    return q, k, v


def _rel_terms(attn, q, hh, ww):
    """Decomposed bias terms of the original block: rel_h [B*heads, N, rows] (indexed by key row),
    rel_w [B*heads, N, cols] (indexed by key column); same einsums as add_decomposed_relative_positions."""
    from transformers.models.vitdet.modeling_vitdet import get_rel_pos
    b, h, n, d = q.shape
    rq = q.reshape(b * h, hh, ww, d)
    rel_h = torch.einsum("bhwc,hkc->bhwk", rq, get_rel_pos(hh, hh, attn.rel_pos_h)).reshape(b * h, n, hh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", rq, get_rel_pos(ww, ww, attn.rel_pos_w)).reshape(b * h, n, ww)
    return rel_h, rel_w


def _out(attn, out, b, hh, ww):
    """[B, heads, N, d] -> the block's own output projection; returns the module's output tuple."""
    out = out.reshape(b, attn.num_heads, hh, ww, -1).permute(0, 2, 3, 1, 4).reshape(b, hh, ww, -1)
    return (attn.proj(out),)


def _no_attentions(output_attentions):
    if output_attentions:
        raise NotImplementedError("MEROS ViTDet blocks do not return attention maps (output_attentions=True)")


# ----------------------------------------------------------------------------------------------- forwards
def _meros_forward(attn, layer: int, r: int, seed: int, ops: dict) -> Callable:
    """MEROS in one global block: generic Triton kernel with the decomposed bias added to every key that is read."""
    def forward(hidden_state, output_attentions=False):
        _no_attentions(output_attentions)
        b, hh, ww, _ = hidden_state.shape
        if hh % WINDOW or ww % WINDOW:
            raise ValueError(f"MEROS: token grid {hh}x{ww} is not a multiple of {WINDOW}; pad the image to a multiple of "
                             f"{SIZE_DIVISOR} px (processor size_divisor={SIZE_DIVISOR})")
        q, k, v = _qkv(attn, hidden_state)
        rel_h, rel_w = _rel_terms(attn, q, hh, ww) if attn.use_relative_position_embeddings else (None, None)
        key = (hh, ww)
        if key not in ops:
            ops[key] = GenericMeros((hh, ww), 0, layer, r, seed=seed)
        out = ops[key](q, k, v, scale=attn.scale, rel_h=rel_h, rel_w=rel_w)
        return _out(attn, out, b, hh, ww)
    return forward


def _exact_chunked_forward(attn, chunk: int) -> Callable:
    """Exact attention, same scores as the original block (incl. the decomposed bias), computed per query chunk with
    SDPA and the bias as an additive mask so that 4K inputs fit in memory. Reference / speed baseline only."""
    def forward(hidden_state, output_attentions=False):
        _no_attentions(output_attentions)
        b, hh, ww, _ = hidden_state.shape
        q, k, v = _qkv(attn, hidden_state)
        n = hh * ww
        rel_h, rel_w = _rel_terms(attn, q, hh, ww) if attn.use_relative_position_embeddings else (None, None)
        out = torch.empty_like(q)
        rows = torch.arange(n, device=q.device) // ww
        cols = torch.arange(n, device=q.device) % ww
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            bias = None
            if rel_h is not None:
                bias = (rel_h[:, s:e][..., rows] + rel_w[:, s:e][..., cols]).reshape(b, attn.num_heads, e - s, n).to(q.dtype)
            out[:, :, s:e] = F.scaled_dot_product_attention(q[:, :, s:e], k, v, attn_mask=bias, scale=attn.scale)
        return _out(attn, out, b, hh, ww)
    return forward


# ----------------------------------------------------------------------------------------------- handle / install
@dataclass
class VitDetHandle:
    """Returned by :func:`apply_meros_vitdet` / :func:`apply_exact_chunked_vitdet`. ``remove()`` restores the original
    attention; also usable as a context manager."""
    model: nn.Module
    mode: str                                   # "meros" | "exact_chunked" | "exact" (r = 1, nothing replaced)
    r: int
    seed: int
    blocks: list = field(default_factory=list)  # replaced block indices
    _ops: dict = field(default_factory=dict, repr=False)
    _saved: list = field(default_factory=list, repr=False)

    def remove(self) -> None:
        for attn, had_own, previous in reversed(self._saved):
            if had_own:
                attn.forward = previous
            else:
                del attn.forward
            attn.__dict__.pop("_meros_patched", None)
        self._saved.clear()

    def ops(self) -> dict:
        """{block index: {(rows, cols): GenericMeros}} (filled on the first forward of each grid)."""
        return self._ops

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()
        return False


def _install(model, handle: VitDetHandle, make_forward) -> VitDetHandle:
    layers = _layers(model)
    for i, layer in enumerate(layers):
        if layer.window_size != 0:
            continue
        attn = layer.attention
        if getattr(attn, "_meros_patched", False):
            handle.remove()                    # undo the blocks patched so far
            raise RuntimeError(f"block {i} is already patched; call remove() on the previous handle first")
        had_own = "forward" in attn.__dict__
        handle._saved.append((attn, had_own, attn.__dict__.get("forward")))
        attn.forward = make_forward(attn, i)
        attn._meros_patched = True
        handle.blocks.append(i)
    if not handle.blocks:
        raise ValueError("no global-attention block (window_size == 0) found")
    return handle


def apply_meros_vitdet(model: nn.Module, r: int = 8, *, seed: int = 17) -> VitDetHandle:
    """Replace the global self-attention blocks of a ViTDet backbone by MEROS (in place, weights unchanged).

    Args:
        model: ``VitMatteForImageMatting`` (its ``.backbone`` is patched), ``VitDetBackbone`` or ``VitDetModel``.
        r: budget 2 / 4 / 8 (1 = exact attention, nothing replaced). Larger r = faster, slightly less accurate.
        seed: sampling seed (default 17). Block ``i`` uses ``make_indices(grid, i, heads, r, seed)``.

    Constraints: token grid a multiple of 16 per side (image padded to a multiple of :data:`SIZE_DIVISOR` = 256 px);
    batch size, head dim and dtype (BF16 under autocast; FP16 / FP32 also run) are free.
    """
    if r not in (1, 2, 4, 8):
        raise ValueError("r must be 1, 2, 4 or 8")
    if r == 1:
        _layers(model)
        return VitDetHandle(model=model, mode="exact", r=1, seed=seed)
    handle = VitDetHandle(model=model, mode="meros", r=r, seed=seed)
    return _install(model, handle, lambda attn, i: _meros_forward(attn, i, r, seed, handle._ops.setdefault(i, {})))


def apply_exact_chunked_vitdet(model: nn.Module, *, chunk: int = EXACT_CHUNK) -> VitDetHandle:
    """Exact attention in the global blocks, computed in query chunks of ``chunk`` queries (SDPA + the decomposed bias as
    an additive mask). Same function as the original block; fits 4K inputs where the original runs out of memory."""
    handle = VitDetHandle(model=model, mode="exact_chunked", r=1, seed=0)
    return _install(model, handle, lambda attn, i: _exact_chunked_forward(attn, chunk))


__all__ = ["apply_meros_vitdet", "apply_exact_chunked_vitdet", "VitDetHandle", "global_blocks", "SIZE_DIVISOR"]
