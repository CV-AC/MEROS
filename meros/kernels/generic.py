"""Generic MEROS path (Triton, sm_80+): any head dim and an optional decomposed relative-position bias.

Used for models outside the fast paths' contract: head dims 72 / 80 (Qwen-VL, Kimi-VL, SAM ViT-H), fp16/fp32, or a
ViTDet-style relative-position bias (ViTMatte, SAM), which is added to every key that is read (near keys and samples).
Same operator: exact 16x16 window + exact special tokens + weighted far samples, one softmax; special queries exact.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
import triton

from ..indices import make_indices, window_order
from ._generic_kernel import LOG2E, _meros_fwd, _split


class GenericMeros:
    """One layer's MEROS operator on a fixed (rows, cols) patch grid (raster patch order, optional special prefix)."""

    def __init__(self, grid, special: int, layer: int, r: int, seed: int = 17, window: int = 16, block_m: int = 128,
                 block_n: int = 64, num_warps: int | None = None, num_stages: int = 2, sample_indices=None):
        if r not in (2, 4, 8):
            raise ValueError("r must be 2, 4 or 8 (r = 1 is exact attention)")
        if window != 16:
            raise ValueError("MEROS uses 16x16 windows")
        self.grid, self.special, self.layer, self.r, self.seed, self.window = tuple(map(int, grid)), special, layer, r, seed, window
        self.block_m, self.block_n, self.num_warps, self.num_stages = block_m, block_n, num_warps, num_stages
        self.sample_indices = sample_indices
        self.cache = {}

    def _indices(self, heads, device):
        key = (heads, str(device))
        if key not in self.cache:
            ix = self.sample_indices if self.sample_indices is not None else make_indices(self.grid, self.layer, heads, self.r, self.seed)
            ix = window_order(ix.cpu(), self.grid)                          # same set, sorted by owner window
            cols = self.grid[1]
            self.cache[key] = (ix.to(device), (ix // cols).to(device=device, dtype=torch.int32).contiguous(),
                               (ix % cols).to(device=device, dtype=torch.int32).contiguous())
        return self.cache[key]

    def __call__(self, q, k, v, scale=None, rel_h=None, rel_w=None):
        """q, k, v: [B, H, T, D]. rel_h: [B*H, N, rows] and rel_w: [B*H, N, cols] decomposed relative bias (already
        projected with q, natural-log units, as returned by ViTDet's ``get_rel_pos`` path), or None."""
        b, h, t, d = q.shape
        rows, cols = self.grid
        n = rows * cols
        s = self.special
        if t != n + s or rows % self.window or cols % self.window:
            raise ValueError(f"geometry mismatch: T={t}, grid={self.grid}, special={s}")
        scale = d ** -0.5 if scale is None else scale
        ix, ky, kx = self._indices(h, q.device)
        q3 = q.reshape(b * h, t, d) if q.is_contiguous() else q.contiguous().reshape(b * h, t, d)
        k3 = k.contiguous().reshape(b * h, t, d)
        v3 = v.contiguous().reshape(b * h, t, d)
        idx = (ix + s)[None].expand(b, -1, -1).reshape(b * h, -1)
        pk = k3.gather(1, idx[..., None].expand(-1, -1, d))
        pv = v3.gather(1, idx[..., None].expand(-1, -1, d))
        out = torch.empty_like(q3)
        has_rel = rel_h is not None
        if has_rel:
            rel_h = rel_h.float().contiguous()
            rel_w = rel_w.float().contiguous()
        else:
            rel_h = rel_w = q3   # unused
        own = (self.window * self.window // 16) * (16 // self.r)     # samples per window per head
        windows = (rows // self.window) * (cols // self.window)
        grid = (windows * (self.window * self.window // self.block_m), b * h)
        _meros_fwd[grid](
            q3, k3, v3, pk, pv, ky, kx, rel_h, rel_w, out,
            q3.stride(0), q3.stride(1), k3.stride(0), k3.stride(1), v3.stride(0), v3.stride(1),
            pk.stride(0), pk.stride(1), out.stride(0), out.stride(1),
            rel_h.stride(0), rel_h.stride(1), rel_w.stride(0), rel_w.stride(1),
            h, cols, cols // self.window, pk.shape[1], s, own, scale * LOG2E, math.log2(self.r),
            D=d, DA=_split(d)[0], HAS_B=_split(d)[1], BLOCK_M=self.block_m, BLOCK_N=self.block_n, WIN=self.window,
            HAS_REL=has_rel, BLOCK_S=max(16, triton.next_power_of_2(max(s, 1))), num_warps=self.num_warps or 4,
            num_stages=self.num_stages)
        out = out.reshape(b, h, t, d)
        if s:   # special queries: exact over all keys
            out[:, :, :s] = F.scaled_dot_product_attention(q[:, :, :s], k, v, scale=scale)
        return out


__all__ = ["GenericMeros"]
