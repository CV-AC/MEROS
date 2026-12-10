"""MEROS for Depth Pro 2 (https://github.com/apple-aiml-research/ml-depth-pro-2): every attention block of its DINOv3
encoder, including the cross-frame blocks of video streaming.

Depth Pro 2 encodes each frame with a timm DINOv3 ViT (patch 16, a class and 4 register tokens, RoPE). Most blocks are
global self-attention over one frame. The cross-frame blocks (S, B: 5, 7, 9, 11; L: 9, 11, ..., 23; H+: 11, 13, ..., 31)
also read the patch tokens of other frames, in one of three ways:

* one frame (``model.infer`` on an image, ``predict_inverse_depth`` without a cache): a cross-frame block is ordinary
  global self-attention, and every block runs the MEROS operator;
* unbuffered streaming (``model.stream(mode="unbuffered")``, ``predict_inverse_depth(x, cache)``): the cross-frame
  blocks attend to a key-value cache of the last ``window`` frames and run cross-frame MEROS
  (:class:`meros.kernels.cross_frame.CrossFrameMeros`); the other blocks run the MEROS operator;
* buffered clips (``model.infer_video`` and ``stream(mode="buffered")``, the official defaults): the other blocks run
  MEROS frame by frame, and the cross-frame blocks, which attend over the whole clip as one sequence, stay exact.

    model, transform = depth_pro_2.create_model_and_transforms("depthpro2-h", device="cuda")
    handle = meros.apply_meros(model, r=8)                  # picks this integration
    cache = KVCache(16)                                     # depth_pro_2.network.encoder.KVCache
    for frame in frames:                                    # [H, W, 3] uint8, H and W multiples of 256
        inverse_depth = model.predict_inverse_depth(transform(frame)[None], cache)[0]

Frames must be a multiple of 256 px in both directions (16 x patch 16). Weights, decoder and heads are unchanged. Each
attention module keeps its own projections and q / k norms; the q and k of the patch tokens are rotated with the fused
RoPE kernel of :mod:`meros.kernels.rope` (timm's rotation in one launch). The cross-frame blocks use the official
helpers ``eva_qkv_rope`` / ``eva_finish`` and the official key-value cache, call for call. See depth_pro_2/README.md.
"""
from __future__ import annotations

import importlib
import types
from typing import Optional

import torch
import torch.nn as nn
from torch.nn import functional as F

from ..kernels.cross_frame import CrossFrameMeros
from ..op import MerosOp
from ..patch import MerosHandle

WINDOW = 16


def find_encoder(model: nn.Module) -> Optional[nn.Module]:
    """The ``MultiViewEncoder`` of a Depth Pro 2 model (or the model itself if it is one), else None."""
    for m in (model, getattr(model, "encoder", None)):
        if (isinstance(m, nn.Module) and hasattr(m, "cached_cross_frame_attention") and hasattr(m, "cross_frame_blocks")
                and hasattr(m, "blocks") and hasattr(m, "rope") and hasattr(m, "patch_embed")):
            return m
    return None


def _cross_frame_path(path: str) -> str:
    """Kernel of the cross-frame blocks that goes with a kernel path of the other blocks."""
    if path.startswith("sm100"):
        return "sm100"
    if path.startswith("tma"):
        return "tma"
    return path if path in ("generic", "reference") else "auto"


# ----------------------------------------------------------------------------------------------- blocks on one frame
def _rotate(attn, q, k, v, rope, prefix):
    """RoPE on the patch tokens (those after ``prefix``), as timm's EvaAttention applies it; fused when possible."""
    d = q.shape[-1]
    half = getattr(attn, "rotate_half", False)
    if (half and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16) and d in (64, 128)
            and rope.shape[-1] == 2 * d and rope.shape[0] == q.shape[2] - prefix):
        from ..kernels.rope import rope_qk_fused
        sin, cos = rope.chunk(2, dim=-1)                   # timm's table for half rotation is [sin | cos]
        return rope_qk_fused(q, k, sin, cos)
    from timm.layers.pos_embed_sincos import apply_rot_embed_cat
    q = torch.cat([q[:, :, :prefix], apply_rot_embed_cat(q[:, :, prefix:], rope, half=half)], dim=2).type_as(v)
    k = torch.cat([k[:, :, :prefix], apply_rot_embed_cat(k[:, :, prefix:], rope, half=half)], dim=2).type_as(v)
    return q, k


def _attention_forward(self, x, rope=None, attn_mask=None, **kwargs):
    """Forward of a timm ``EvaAttention`` with MEROS in place of softmax attention. A sequence that is not one frame
    (a buffered clip in a cross-frame block), a mask, causal or gated attention, and training mode take the original
    forward."""
    handle = self._meros_handle
    b, t, c = x.shape
    grid = handle.grid
    prefix = getattr(self, "num_prefix_tokens", 0)
    if (attn_mask is not None or kwargs.get("is_causal") or getattr(self, "gate", None) is not None or self.training
            or grid is None or t != prefix + grid[0] * grid[1]):
        return self._meros_original(x, rope=rope, attn_mask=attn_mask, **kwargs)
    if self.qkv is not None:
        if self.q_bias is None:
            qkv = self.qkv(x)
        else:
            bias = torch.cat((self.q_bias, self.k_bias, self.v_bias))
            qkv = self.qkv(x) + bias if self.qkv_bias_separate else F.linear(x, weight=self.qkv.weight, bias=bias)
        q, k, v = qkv.reshape(b, t, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4).unbind(0)
    else:
        q = self.q_proj(x).reshape(b, t, self.num_heads, -1).transpose(1, 2)
        k = self.k_proj(x).reshape(b, t, self.num_heads, -1).transpose(1, 2)
        v = self.v_proj(x).reshape(b, t, self.num_heads, -1).transpose(1, 2)
    q, k = self.q_norm(q), self.k_norm(k)
    if rope is not None:
        q, k = _rotate(self, q, k, v, rope, prefix)
    key = (grid, prefix)
    op = self._meros_ops.get(key)
    if op is None:
        op = self._meros_ops[key] = MerosOp(grid, prefix, self._meros_layer, handle.r, handle.seed, handle.path)
    y = op(q, k, v).transpose(1, 2).reshape(b, t, c)
    return self.proj_drop(self.proj(self.norm(y)))


# ----------------------------------------------------------------------------------------------- cross-frame blocks
def _cross_frame_attention(encoder, handle, official):
    """Replacement of ``MultiViewEncoder.cached_cross_frame_attention``: the official code with cross-frame MEROS in
    place of its ``scaled_dot_product_attention`` over the cached keys."""
    eva_qkv_rope, eva_finish = official.eva_qkv_rope, official.eva_finish

    def cached_cross_frame_attention(idx, tokens, rope, cache):
        block = encoder.blocks[idx]
        npt = encoder.num_prefix_tokens
        prefix, patches = tokens[:, :npt], tokens[:, npt:]
        query, key, value = eva_qkv_rope(block, patches, rope, 0)
        pooled = cache.update_prefix(idx, prefix)
        _, pooled_key, pooled_value = eva_qkv_rope(block, pooled, None, npt)
        slot = cache.seen[idx] % cache.window                    # the newest frame's slot, before `update` advances it
        keys, values = cache.update(idx, key, value, pooled_key, pooled_value)
        frames = (keys.shape[2] - npt) // key.shape[2]
        ops = block.attn._meros_ops
        op = ops.get(("cross_frame", handle.grid, cache.window))
        if op is None:
            op = ops[("cross_frame", handle.grid, cache.window)] = CrossFrameMeros(
                handle.grid, cache.window, idx, handle.r, handle.seed, _cross_frame_path(handle.path))
        attended = op(query.contiguous(), key, value, keys, values, slot, frames)
        return torch.cat([prefix, eva_finish(block, patches, attended)], dim=1)
    return cached_cross_frame_attention


# ----------------------------------------------------------------------------------------------- public API
def apply_meros_depth_pro_2(model: nn.Module, r: int = 8, *, seed: int = 17, path: str = "auto",
                            cross_frame: bool = True) -> MerosHandle:
    """Replace the attention of every encoder block of a Depth Pro 2 model by MEROS, in place.

    Args:
        model: a ``DepthPro2`` model (or its ``MultiViewEncoder``), in eval mode.
        r: budget 2 / 4 / 8 (1 keeps exact attention).
        seed: sampling seed.
        path: kernel path, ``"auto"`` (fastest measured) or one of :data:`meros.ALL_PATHS`; the cross-frame blocks use
            the matching cross-frame kernel (:data:`meros.kernels.cross_frame.PATHS`).
        cross_frame: also run the cross-frame blocks of unbuffered streaming with MEROS (default); False keeps them
            exact.

    Returns a :class:`meros.MerosHandle`; ``handle.remove()`` restores the model.
    """
    if r not in (1, 2, 4, 8):
        raise ValueError("r must be 1, 2, 4 or 8")
    encoder = find_encoder(model)
    if encoder is None:
        raise ValueError("no Depth Pro 2 MultiViewEncoder found in the model")
    patch = int(encoder.patch_size)
    handle = MerosHandle(model=model, r=r, seed=seed, path=path, patch_size=patch, family="depth_pro_2")
    if r == 1:
        return handle
    attns = [block.attn for block in encoder.blocks]
    if any(hasattr(a, "_meros_layer") for a in attns):
        raise RuntimeError("model already patched by MEROS; call remove() on the previous handle first")

    def set_grid(module, args):
        x = args[0] if args else None
        if isinstance(x, torch.Tensor) and x.ndim == 4:
            h, w = x.shape[-2:]
            if h % (WINDOW * patch) or w % (WINDOW * patch):
                raise ValueError(f"MEROS: frame {h}x{w} must be a multiple of {WINDOW * patch} px in both directions "
                                 f"(16 x patch {patch}); resize it, e.g. 3840x2160 -> 4096x2304")
            handle.grid = (h // patch, w // patch)
        return None
    handle._restore.append(encoder.patch_embed.register_forward_pre_hook(set_grid).remove)

    # The rotary table depends only on the grid (eval mode); timm builds it on the CPU in every forward, which a CUDA
    # graph cannot capture. Computed once per grid by the model's own function.
    rope = encoder.rope
    original_embed, tables = rope.get_embed, {}

    def get_embed(shape=None):
        key = None if shape is None else tuple(int(s) for s in shape)
        if key not in tables:
            tables[key] = original_embed(shape=shape)
        return tables[key]
    rope.get_embed = get_embed
    handle._restore.append(lambda: rope.__dict__.pop("get_embed", None))

    for layer, attn in enumerate(attns):
        attn._meros_layer, attn._meros_ops, attn._meros_handle = layer, {}, handle
        attn._meros_original = attn.forward
        attn.forward = types.MethodType(_attention_forward, attn)
        handle.modules.append(attn)

        def restore(attn=attn):
            for name in ("forward", "_meros_original", "_meros_layer", "_meros_ops", "_meros_handle"):
                attn.__dict__.pop(name, None)
        handle._restore.append(restore)

    if cross_frame:
        official = importlib.import_module(type(encoder).__module__)
        encoder.cached_cross_frame_attention = _cross_frame_attention(encoder, handle, official)
        handle._restore.append(lambda: encoder.__dict__.pop("cached_cross_frame_attention", None))

    def free_blackwell_buffers():
        from ..kernels.sm100 import cross_frame
        cross_frame.clear()
    if torch.cuda.is_available():
        handle._restore.append(free_blackwell_buffers)
    return handle


__all__ = ["apply_meros_depth_pro_2", "find_encoder"]
