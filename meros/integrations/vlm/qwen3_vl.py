"""MEROS in the Qwen3-VL vision tower (Qwen3-VL-4B/8B).

The tower's forward is replaced by an adapted copy of the transformers 5.19 ``Qwen3VLVisionModel.forward``. The token
sequence is permuted once per encoder call from the merge-block order to raster order (hidden states and RoPE cos / sin
rows) and back before every merger (DeepStack mergers and the final merger). Each block runs its own modules (norm1, qkv,
rotary, proj, norm2, mlp) with MEROS as the attention (SDPA for layers kept exact). There is no per-layer permutation and
no per-image ``cu_seqlens`` split, so the block stack of a shape can be captured as one CUDA graph (``graph=True``).

* one image, or several images of the same size: stacked as a batch inside the blocks;
* several images of different sizes in one call: packed sequence, each image raster-ordered in its own segment, linear
  layers on the whole sequence, attention per segment (eager);
* videos (t > 1): not supported.

Usage::

    from meros.integrations.vlm import apply_meros_qwen3_vl
    h = apply_meros_qwen3_vl(model, r=8)            # Qwen3VLForConditionalGeneration or Qwen3VLModel
    out = model.generate(**inputs)                  # image sides multiples of 256 px (see build_inputs)
    h.remove()
"""
from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

from ._common import (ShapeCache, VisionMerosHandle, chat_text, check_transformers, find_visual, grid_inputs,
                      resolve_r_of_layer)

PATCH = 16


def _visual(model):
    return find_visual(model, "deepstack_merger_list")


class Qwen3VLHandle(VisionMerosHandle):
    """Returned by :func:`apply_meros_qwen3_vl`."""

    family = "qwen3_vl"

    def __init__(self, model, r_of_layer: dict, seed: int = 17, graph: bool = False, tune: bool = False):
        super().__init__()
        self.visual = v = _visual(model)
        self._mod = sys.modules[type(v).__module__]
        if not hasattr(self._mod, "apply_rotary_pos_emb_vision"):
            from transformers.models.qwen3_vl import modeling_qwen3_vl as m
            self._mod = m
        heads = v.config.num_heads
        self.cache = ShapeCache(heads, v.config.hidden_size // heads, v.spatial_merge_size, r_of_layer, seed,
                                next(v.parameters()).device, tune=tune)
        self.graph = graph
        self.cur = None
        had = "forward" in v.__dict__
        prev = v.__dict__.get("forward")
        v.forward = self._forward

        def restore():
            if had:
                v.forward = prev
            else:
                del v.forward
            self.drop_graphs()
        self._restore.append(restore)

    def set_grid(self, rows: int, cols: int) -> None:
        self.cur = self.cache.get(rows, cols)

    def drop_graphs(self) -> None:
        for st in self.cache.shapes.values():
            st["graph"] = None

    # Adapted from transformers 5.19, models/qwen3_vl/modeling_qwen3_vl.py (Qwen3VLVisionBlock.forward);
    # Copyright The Qwen Team and The HuggingFace Inc. team; Apache License 2.0.
    def _block(self, blk, x, cos, sin, op, nb):
        """One vision block on raster-ordered tokens; nb images of equal grid stacked along the token axis."""
        n = x.shape[0]
        attn = blk.attn
        q, k, v = attn.qkv(blk.norm1(x)).reshape(n, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        q, k = self._mod.apply_rotary_pos_emb_vision(q, k, cos, sin)
        q, k, v = (t.reshape(nb, n // nb, attn.num_heads, -1).transpose(1, 2) for t in (q, k, v))     # [B, H, N, D]
        o = F.scaled_dot_product_attention(q, k, v, scale=attn.scaling) if op is None else op(q, k, v, scale=attn.scaling)
        x = x + attn.proj(o.transpose(1, 2).reshape(n, -1))
        return x + blk.mlp(blk.norm2(x))

    def _stack(self, x, cos, sin, st, nb=1):
        """Blocks + DeepStack mergers in raster order; returns (last hidden state in merge order, deepstack features)."""
        v = self.visual
        perm, inv = st["perm"], st["inv"]
        if nb > 1:
            n = perm.numel()
            off = torch.arange(nb, device=perm.device)[:, None] * n
            perm, inv = (perm[None] + off).reshape(-1), (inv[None] + off).reshape(-1)
        x = x.index_select(0, perm)
        cos = cos.index_select(0, perm)
        sin = sin.index_select(0, perm)
        ds = []
        for i, blk in enumerate(v.blocks):
            x = self._block(blk, x, cos, sin, st["ops"].get(i), nb)
            if i in v.deepstack_visual_indexes:
                ds.append(v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](x.index_select(0, inv)))
        return x.index_select(0, inv), ds

    def _stack_packed(self, x, cos, sin, sts):
        """Images of different grids: each image raster-ordered inside its own segment of the packed sequence; linear
        layers on the whole sequence, attention per image segment."""
        v = self.visual
        offs, perm, inv, o = [], [], [], 0
        for st in sts:
            n = st["perm"].numel()
            perm.append(st["perm"] + o)
            inv.append(st["inv"] + o)
            offs.append((o, n, st))
            o += n
        perm, inv = torch.cat(perm), torch.cat(inv)
        x, cos, sin = x.index_select(0, perm), cos.index_select(0, perm), sin.index_select(0, perm)
        ds = []
        for i, blk in enumerate(v.blocks):
            attn = blk.attn
            n_all = x.shape[0]
            q, k, vv = attn.qkv(blk.norm1(x)).reshape(n_all, 3, attn.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
            q, k = self._mod.apply_rotary_pos_emb_vision(q, k, cos, sin)
            outs = []
            for o0, n, st in offs:
                qs, ks, vs = (t[o0:o0 + n].transpose(0, 1).unsqueeze(0) for t in (q, k, vv))
                op = st["ops"].get(i)
                ob = F.scaled_dot_product_attention(qs, ks, vs, scale=attn.scaling) if op is None else op(qs, ks, vs, scale=attn.scaling)
                outs.append(ob[0].transpose(0, 1).reshape(n, -1))
            x = x + attn.proj(torch.cat(outs, 0))
            x = x + blk.mlp(blk.norm2(x))
            if i in v.deepstack_visual_indexes:
                ds.append(v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](x.index_select(0, inv)))
        return x.index_select(0, inv), ds

    def _graph_stack(self, x, cos, sin, st, nb):
        """Block stack as one CUDA graph per shape (only the current shape's graph is kept). Returns the graph's static
        output buffers, which the next encoder call of the same shape overwrites."""
        if st["graph"] is None or st["graph"][-1] != nb:
            self.drop_graphs()
            torch.cuda.empty_cache()
            sx, sc, ss = x.clone(), cos.clone(), sin.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self._stack(sx, sc, ss, st, nb)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self._stack(sx, sc, ss, st, nb)
            torch.cuda.synchronize()
            st["graph"] = (g, sx, sc, ss, out, nb)
        g, sx, sc, ss, out, _ = st["graph"]
        sx.copy_(x)
        sc.copy_(cos)
        ss.copy_(sin)
        g.replay()
        return out

    # Adapted from transformers 5.19, models/qwen3_vl/modeling_qwen3_vl.py (Qwen3VLVisionModel.forward);
    # Copyright The Qwen Team and The HuggingFace Inc. team; Apache License 2.0.
    def _forward(self, hidden_states, grid_thw, **kwargs):
        from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids
        v = self.visual
        g_list = grid_thw.tolist()
        nb = len(g_list)
        if any(g[0] != 1 for g in g_list):
            raise RuntimeError(f"MEROS Qwen3-VL integration: images only (t = 1), got grid_thw {g_list}")
        same = all(g == g_list[0] for g in g_list)
        rows, cols = g_list[0][1], g_list[0][2]
        st = self.cache.get(rows, cols) if same else None
        self.cur = st
        interp_indices, interp_weights = get_vision_interpolation_indices_and_weights(
            grid_thw, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode,
            align_corners=v.interpolation_align_corners, spatial_merge_size=v.config.spatial_merge_size, kwargs=kwargs)
        position_ids = get_vision_position_ids(grid_thw, v.spatial_merge_size, kwargs=kwargs)
        x = v.patch_embed(hidden_states)
        pos_embeds = (v.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
        x = x + pos_embeds.to(x.dtype)
        cos, sin = v.rotary_pos_emb(x, position_ids)
        x = x.reshape(x.shape[0], -1)
        if not same:
            last, ds = self._stack_packed(x, cos, sin, [self.cache.get(g[1], g[2]) for g in g_list])
        elif self.graph:
            last, ds = self._graph_stack(x, cos, sin, st, nb)
        else:
            last, ds = self._stack(x, cos, sin, st, nb)
        merged = v.merger(last)
        out_cls = getattr(self._mod, "BaseModelOutputWithDeepstackFeatures", None)
        if out_cls is None:
            from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures as out_cls
        return out_cls(last_hidden_state=last, pooler_output=merged, deepstack_features=list(ds))


def apply_meros_qwen3_vl(model, r=8, seed: int = 17, *, layers=None, graph: bool = False, tune: bool = False,
                         allow_untested_transformers: bool = False) -> Qwen3VLHandle:
    """Replace the attention of every Qwen3-VL vision block (or ``layers``; ``r`` may be a {layer: r} dict) by MEROS.

    graph: run the block stack as one CUDA graph per image shape (one graph kept at a time).
    tune: for every new shape, pick the fastest launch config whose output is bit-identical to the default on a
        random-input check.
    """
    check_transformers(allow_untested_transformers)
    v = _visual(model)
    return Qwen3VLHandle(model, resolve_r_of_layer(len(v.blocks), r, layers), seed=seed, graph=graph, tune=tune)


def build_inputs(processor, image, prompt: str, mp="native", device="cuda"):
    """Processor inputs: ``mp="native"`` pads to multiples of 256 px (16 x 16 patches of 16 px) with the processor's mean
    colour; numeric ``mp`` resizes to at most mp * 2^20 px. Returns (inputs, info)."""
    return grid_inputs(processor, chat_text(processor, prompt), image, mp, device, PATCH)
