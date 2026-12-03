"""MEROS for the Segment Anything (SAM v1) image encoder: the official ``segment_anything`` package and Hugging Face
transformers (``SamModel``, ``SamVisionModel``; see :mod:`meros.integrations.sam_hf`). Every function here accepts both.

Only the attention of the global blocks (``window_size == 0``; ViT-H 7/15/23/31, ViT-L 5/11/17/23) is replaced; window
blocks, neck, prompt encoder and mask decoder are untouched. The decomposed relative-position bias (built with the
model's own ``get_rel_pos``) is added exactly to every key the kernel reads; head dim 80 (ViT-H) is supported. Encoder
inputs must be multiples of 256 px (:func:`set_resolution`); :class:`SamEncoderGraph` captures the whole encoder in one
CUDA graph. See docs/integrations/vitmatte_sam.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import nn

from ..graph import CUDAGraphRunner
from ..kernels.generic import GenericMeros
from . import sam_hf as _hf
from .sam_hf import is_hf_sam

WINDOW = 16
PATCH = 16
SIZE_MULTIPLE = WINDOW * PATCH         # 256 px: encoder input sizes must be multiples of this
CHUNK_ELEMS = 2 ** 30                  # max score elements per query chunk of the exact chunked reference


def _ie():
    from segment_anything.modeling import image_encoder
    return image_encoder


def _encoder(model: nn.Module) -> nn.Module:
    """``Sam`` -> its ``image_encoder``; an ``ImageEncoderViT`` is returned as is."""
    enc = getattr(model, "image_encoder", model)
    if not hasattr(enc, "blocks") or not all(hasattr(b, "window_size") and hasattr(b, "attn") for b in enc.blocks):
        raise TypeError("expected a segment_anything Sam / ImageEncoderViT or a transformers SamModel / SamVisionModel "
                        f"(got {type(model).__name__})")
    return enc


def _global_attn(model: nn.Module) -> list:
    """[(block index, attention module)] of the global blocks."""
    if is_hf_sam(model):
        return _hf.global_attention(model)
    return [(i, b.attn) for i, b in enumerate(_encoder(model).blocks) if b.window_size == 0]


def global_blocks(model: nn.Module) -> list:
    """Indices of the global-attention blocks (``window_size == 0``), e.g. [7, 15, 23, 31] for ViT-H."""
    return [i for i, _ in _global_attn(model)]


# ----------------------------------------------------------------------------------------------- resolution
def set_resolution(model: nn.Module, size: int, processor=None) -> nn.Module:
    """Adapt a SAM model built at 1024 px to a ``size`` x ``size`` encoder input (``size`` multiple of 256).

    For a transformers model see :func:`meros.integrations.sam_hf.set_resolution`; pass its ``SamProcessor`` as
    ``processor`` to update the resize / pad size and the prompt-coordinate normalisation too. For the official package:

    * pos_embed: bicubic interpolation (align_corners=False, as ViTDet's get_abs_pos) of the saved FP32 64 x 64 table to
      (size/16)^2; repeated calls always start from the original table;
    * ``image_encoder.img_size = size`` (read by ResizeLongestSide, preprocess padding and postprocess_masks);
    * prompt encoder: ``image_embedding_size = (size/16, size/16)``, ``input_image_size = (size, size)``,
      ``mask_input_size`` = 4 x the embedding size;
    * the global blocks' rel-pos tables are interpolated by ``get_rel_pos`` itself; window tables are unchanged.

    Create ``SamPredictor`` / ``SamAutomaticMaskGenerator`` after this call. Returns ``model``.
    """
    if is_hf_sam(model):
        return _hf.set_resolution(model, size, processor)
    if processor is not None:
        raise ValueError("processor applies to transformers models only")
    if size % SIZE_MULTIPLE:
        raise ValueError(f"size must be a multiple of {SIZE_MULTIPLE} px")
    enc = _encoder(model)
    if not hasattr(enc, "_pos_embed_fp32_1024"):
        enc._pos_embed_fp32_1024 = enc.pos_embed.detach().float().clone()
    g = size // PATCH
    src = enc._pos_embed_fp32_1024                                       # [1, 64, 64, C]
    if src.shape[1] == g:
        new = src
    else:
        new = F.interpolate(src.permute(0, 3, 1, 2), size=(g, g), mode="bicubic", align_corners=False).permute(0, 2, 3, 1)
    enc.pos_embed = nn.Parameter(new.to(device=enc.pos_embed.device, dtype=enc.pos_embed.dtype).contiguous(),
                                 requires_grad=False)
    enc.img_size = size
    pe = getattr(model, "prompt_encoder", None)
    if pe is not None:
        pe.image_embedding_size = (g, g)
        pe.input_image_size = (size, size)
        pe.mask_input_size = (4 * g, 4 * g)
    return model


# ----------------------------------------------------------------------------------------------- shared pieces
def _qkv(attn, x):
    """The module's own projection, exactly as Attention.forward: q, k, v [B*heads, N, d]."""
    B, H, W, _ = x.shape
    t = attn.qkv(x).reshape(B, H * W, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = t.reshape(3, B * attn.num_heads, H * W, -1).unbind(0)
    return q, k, v


def _out_proj(attn, o, B, H, W):
    """o [B*heads, N, d] -> the module's own output projection (as Attention.forward)."""
    o = o.view(B, attn.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
    return attn.proj(o)


def _rel_terms(attn, q, H, W):
    """Decomposed bias terms of add_decomposed_rel_pos: rel_h [B*heads, N, H] (key row), rel_w [B*heads, N, W] (key
    column). ``get_rel_pos`` is looked up at call time so that :class:`RelPosCache` applies."""
    ie = _ie()
    Rh = ie.get_rel_pos(H, H, attn.rel_pos_h)
    Rw = ie.get_rel_pos(W, W, attn.rel_pos_w)
    b, n, d = q.shape
    r_q = q.reshape(b, H, W, d)
    rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh)
    rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
    return rel_h.reshape(b, n, H), rel_w.reshape(b, n, W)


# ----------------------------------------------------------------------------------------------- forwards
def _meros_forward(attn, layer: int, r: int, seed: int, ops: dict) -> Callable:
    """MEROS in one global block (generic Triton kernel, bias added to every key that is read)."""
    def forward(x):
        B, H, W, _ = x.shape
        if H % WINDOW or W % WINDOW:
            raise ValueError(f"MEROS: token grid {H}x{W} is not a multiple of {WINDOW}; "
                             f"use set_resolution(sam, S) with S a multiple of {SIZE_MULTIPLE}")
        q, k, v = _qkv(attn, x)
        bh, N, d = q.shape
        h = attn.num_heads
        rel_h, rel_w = _rel_terms(attn, q, H, W) if attn.use_rel_pos else (None, None)
        if (H, W) not in ops:
            ops[(H, W)] = GenericMeros((H, W), 0, layer, r, seed=seed)
        o = ops[(H, W)](q.reshape(B, h, N, d), k.reshape(B, h, N, d), v.reshape(B, h, N, d), scale=attn.scale,
                        rel_h=rel_h, rel_w=rel_w)
        return _out_proj(attn, o.reshape(bh, N, d), B, H, W)
    return forward


def _exact_chunked_forward(attn, elems: int) -> Callable:
    """Original arithmetic (same ops in the same order as Attention.forward + add_decomposed_rel_pos) per chunk of whole
    image rows of queries, <= ``elems`` score elements per chunk. Only to fit in memory (the official forward needs a
    16 x 65,536 x 65,536 score tensor for ViT-H at 4096 px); not faster."""
    def forward(x):
        ie = _ie()
        B, H, W, _ = x.shape
        q, k, v = _qkv(attn, x)
        bh, N, d = q.shape
        rows = max(1, min(H, elems // (bh * N * W)))
        if attn.use_rel_pos:
            Rh = ie.get_rel_pos(H, H, attn.rel_pos_h)
            Rw = ie.get_rel_pos(W, W, attn.rel_pos_w)
        outs = []
        for r0 in range(0, H, rows):
            r1 = min(H, r0 + rows)
            qc = q[:, r0 * W:r1 * W]
            a = (qc * attn.scale) @ k.transpose(-2, -1)
            if attn.use_rel_pos:
                r_q = qc.reshape(bh, r1 - r0, W, d)
                rel_h = torch.einsum("bhwc,hkc->bhwk", r_q, Rh[r0:r1])
                rel_w = torch.einsum("bhwc,wkc->bhwk", r_q, Rw)
                a = (a.view(bh, r1 - r0, W, H, W) + rel_h[:, :, :, :, None] + rel_w[:, :, :, None, :]).view(bh, (r1 - r0) * W, N)
            a = a.softmax(dim=-1)
            outs.append(a @ v)
            del a
        return _out_proj(attn, torch.cat(outs, 1), B, H, W)
    return forward


# ----------------------------------------------------------------------------------------------- rel-pos cache
class RelPosCache:
    """Context manager that caches ``get_rel_pos`` (identical values): the module function of ``segment_anything``, or,
    with a transformers ``model``, the method of each of its attention layers.

    The original function indexes a CUDA table with a CPU index tensor (a pageable host-to-device copy), which cannot be
    captured in a CUDA graph. Inside this context every distinct (sizes, table) is computed once and reused, so the whole
    encoder becomes capturable. Keep the object alive as long as a graph captured under it is replayed."""

    def __init__(self, model: Optional[nn.Module] = None):
        self.cache = {}
        self.hf_model = model if model is not None and is_hf_sam(model) else None
        if self.hf_model is None:
            self.ie = _ie()
            self.orig = self.ie.get_rel_pos

    def __enter__(self):
        if self.hf_model is not None:
            self._restore = _hf.cache_rel_pos(self.hf_model, self.cache)
            return self
        orig, cache = self.orig, self.cache

        def cached(q_size, k_size, rel_pos):
            key = (q_size, k_size, rel_pos.data_ptr(), rel_pos.dtype, rel_pos.shape[0])
            if key not in cache:
                cache[key] = orig(q_size, k_size, rel_pos)
            return cache[key]
        self.ie.get_rel_pos = cached
        return self

    def __exit__(self, *exc):
        if self.hf_model is not None:
            self._restore()
        else:
            self.ie.get_rel_pos = self.orig
        return False


# ----------------------------------------------------------------------------------------------- handle / install
@dataclass
class SamHandle:
    """Returned by :func:`apply_meros_sam` / :func:`apply_exact_chunked_sam`. ``remove()`` restores the original
    attention; also usable as a context manager."""
    model: nn.Module
    mode: str                                   # "meros" | "exact_chunked" | "exact" (r = 1, nothing replaced)
    r: int
    seed: int
    blocks: list = field(default_factory=list)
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


def _install(model, handle: SamHandle, make_forward) -> SamHandle:
    for i, attn in _global_attn(model):
        if getattr(attn, "_meros_patched", False):
            handle.remove()                    # undo the blocks patched so far
            raise RuntimeError(f"block {i} is already patched; call remove() on the previous handle first")
        handle._saved.append((attn, "forward" in attn.__dict__, attn.__dict__.get("forward")))
        attn.forward = make_forward(attn, i)
        attn._meros_patched = True
        handle.blocks.append(i)
    if not handle.blocks:
        raise ValueError("no global-attention block (window_size == 0) found")
    return handle


def apply_meros_sam(model: nn.Module, r: int = 8, *, seed: int = 17) -> SamHandle:
    """Replace the global self-attention blocks of the SAM image encoder by MEROS (in place, weights unchanged).

    Args:
        model: ``segment_anything`` ``Sam`` / ``ImageEncoderViT``, or transformers ``SamModel`` / ``SamVisionModel``.
        r: budget 2 / 4 / 8 (1 = exact attention, nothing replaced).
        seed: sampling seed (default 17). Block ``i`` uses ``make_indices(grid, i, heads, r, seed)``.

    Constraints: encoder input a multiple of 256 px (see :func:`set_resolution`); any head dim (ViT-H 80, ViT-L/B 64);
    BF16 weights or FP32 weights under BF16 autocast; FP16 / FP32 also run.
    """
    if r not in (1, 2, 4, 8):
        raise ValueError("r must be 1, 2, 4 or 8")
    if r == 1:
        _global_attn(model)
        return SamHandle(model=model, mode="exact", r=1, seed=seed)
    handle = SamHandle(model=model, mode="meros", r=r, seed=seed)
    make = _hf.meros_forward if is_hf_sam(model) else _meros_forward
    return _install(model, handle, lambda attn, i: make(attn, i, r, seed, handle._ops.setdefault(i, {})))


def apply_exact_chunked_sam(model: nn.Module, *, elems: int = CHUNK_ELEMS) -> SamHandle:
    """Exact attention in the global blocks, original arithmetic per chunk of query rows (<= ``elems`` score elements).
    Use it where the official forward runs out of memory (ViT-H at 4096 px needs a 16 x 65,536 x 65,536 score tensor)."""
    handle = SamHandle(model=model, mode="exact_chunked", r=1, seed=0)
    make = _hf.exact_chunked_forward if is_hf_sam(model) else _exact_chunked_forward
    return _install(model, handle, lambda attn, i: make(attn, elems))


# ----------------------------------------------------------------------------------------------- CUDA graph
class SamEncoderGraph:
    """Fastest encoder path: the whole image encoder (patch embedding -> neck) captured in one CUDA graph, with
    ``get_rel_pos`` cached (:class:`RelPosCache`) so that capture is possible.

        sam.image_encoder.to(torch.bfloat16)                 # BF16 encoder weights and input (transformers: vision_encoder)
        handle = apply_meros_sam(sam, r=8)
        graph = SamEncoderGraph(sam, x)                      # x: [B, 3, S, S] preprocessed, same dtype as the weights
        emb = graph()                                        # replay; graph(new_x) copies new_x into the static input

    The first eager call (inside the cache) compiles the Triton kernel, builds the sample indices and fills the rel-pos
    cache; then 3 warm-up calls on a side stream and the capture. The output tensor is static (overwritten on every
    replay). Do not capture under ``torch.autocast`` (cast the encoder instead)."""

    def __init__(self, model: nn.Module, example: torch.Tensor, warmup: int = 3):
        hf = is_hf_sam(model)
        enc = _hf.encoder(model) if hf else _encoder(model)
        weight = enc.patch_embed.projection.weight if hf else enc.patch_embed.proj.weight
        if torch.is_autocast_enabled("cuda"):
            raise RuntimeError("capture the encoder with BF16 weights instead of under torch.autocast")
        if example.dtype != weight.dtype:
            raise ValueError(f"input dtype {example.dtype} != encoder weight dtype {weight.dtype}")
        self.encoder = enc
        self.input = example
        self.relpos = RelPosCache(model)
        # the captured kernels read the sample indices held by the patched forwards
        self._forwards = [attn.__dict__.get("forward") for _, attn in _global_attn(model)]
        call = (lambda: enc(self.input).last_hidden_state) if hf else (lambda: enc(self.input))
        with self.relpos, torch.no_grad():
            call()                             # Triton JIT, index build, rel-pos cache fill
            torch.cuda.synchronize()
            self.runner = CUDAGraphRunner(call, warmup)
        self.output = self.runner.output

    def __call__(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x is not None:
            self.input.copy_(x)
        return self.runner()


__all__ = ["apply_meros_sam", "apply_exact_chunked_sam", "SamHandle", "set_resolution", "global_blocks", "RelPosCache",
           "SamEncoderGraph", "is_hf_sam", "SIZE_MULTIPLE"]
