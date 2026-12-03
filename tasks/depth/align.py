"""Self-contained affine depth / disparity alignment and evaluation metrics.

* **Depth models (MoGe-3)**: affine-invariant depth ``a * d + b``, solved by exact weighted-L1 minimisation
  ``argmin sum_i (1 / g_i) |a * d_i + b - g_i|`` on up to 64 x 64 mask-aware nearest-sampled valid pixels.
* **Disparity models (Depth Anything V2)**: affine-invariant inverse depth ``a * x + b``, solved by closed-form float64
  least squares against ``1 / g`` over all valid pixels, clamped at ``1 / max(g)`` before inversion.
* **Metrics**: AbsRel, RMSE (metres) and delta1 (with aligned depth floored at 0.01 m for ratio stability).
"""
from __future__ import annotations

import math

import torch

LOG_FLOOR = 0.01


def _scatter_min(size: int, dim: int, index: torch.Tensor, src: torch.Tensor):
    shape = src.shape[:dim] + (size,) + src.shape[dim + 1:]
    minimum = torch.full(shape, float("inf"), dtype=src.dtype, device=src.device).scatter_reduce(
        dim=dim, index=index, src=src, reduce="amin", include_self=False
    )
    where = torch.where(src == torch.gather(minimum, dim=dim, index=index))
    indices = torch.full(shape, -1, dtype=torch.long, device=src.device)
    indices[(*where[:dim], index[where], *where[dim + 1:])] = where[dim]
    return minimum, indices


def _align_scale_l1(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, eps: float = 1e-7):
    """Exact minimiser of ``sum_i w_i |a * x_i - y_i|``."""
    x, y, w = torch.broadcast_tensors(x, y, w)
    sign = torch.sign(x)
    x, y = x * sign, y * sign
    y_div_x = y / x.clamp_min(eps)
    y_div_x, argsort = y_div_x.sort(dim=-1)
    wx = torch.gather(x * w, dim=-1, index=argsort)
    deriv = 2 * wx.cumsum(dim=-1) - wx.sum(dim=-1, keepdim=True)
    pos = torch.searchsorted(deriv, torch.zeros_like(deriv[..., :1]), side="left").clamp_max(deriv.shape[-1] - 1)
    a = y_div_x.gather(dim=-1, index=pos).squeeze(-1)
    index = argsort.gather(dim=-1, index=pos).squeeze(-1)
    loss = (w * (a[..., None] * x - y).abs()).sum(dim=-1)
    return a, loss, index


def align_depth_affine(depth_src: torch.Tensor, depth_tgt: torch.Tensor, weight: torch.Tensor):
    """Exact minimiser ``(scale, shift)`` of ``sum_i w_i |scale * src_i + shift - tgt_i|`` for 1-D tensors."""
    src, tgt, w = depth_src[None], depth_tgt[None], weight[None]
    anchors_b, anchors_n = torch.where(w > 0)
    src_anchor, tgt_anchor = src[anchors_b, anchors_n], tgt[anchors_b, anchors_n]
    src_anchored = src[anchors_b, :] - src_anchor[..., None]
    tgt_anchored = tgt[anchors_b, :] - tgt_anchor[..., None]
    _, loss, index = _align_scale_l1(src_anchored, tgt_anchored, w[anchors_b, :])
    _, index_anchor = _scatter_min(size=1, dim=0, index=anchors_b, src=loss)
    i1, i2 = anchors_n[index_anchor], index[index_anchor]
    t1, s1 = tgt[0, i1], src[0, i1]
    t2, s2 = tgt[0, i2], src[0, i2]
    scale = (t2 - t1) / torch.where(s2 != s1, s2 - s1, torch.full_like(s2, 1e-7))
    return scale[0], (t1 - scale * s1)[0]


def lowres_index(valid: torch.Tensor, size: int = 64) -> torch.Tensor:
    """Indices into ``valid.nonzero()`` of at most ``size x size`` valid pixels (nearest to each cell centre)."""
    h, w = valid.shape
    ys, xs = torch.nonzero(valid, as_tuple=True)
    cy, cx = ys * size // h, xs * size // w
    cell = cy * size + cx
    d = (ys + 0.5 - (cy + 0.5) * h / size) ** 2 + (xs + 0.5 - (cx + 0.5) * w / size) ** 2
    dmin = torch.full((size * size,), math.inf, device=valid.device).scatter_reduce(0, cell, d, "amin", include_self=True)
    is_min = d == dmin[cell]
    flat = torch.arange(len(ys), device=valid.device)
    pick = torch.full((size * size,), len(ys), device=valid.device).scatter_reduce(
        0, cell[is_min], flat[is_min], "amin", include_self=True
    )
    return pick[pick < len(ys)]


def align_depth(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Align a depth map ``pred`` to ``gt`` via weighted-L1 affine fitting (MoGe protocol)."""
    ok = valid & torch.isfinite(pred) & (pred > 1e-6)
    sub = lowres_index(ok)
    pv, gv = pred[ok].double(), gt[ok].double()
    a, b = align_depth_affine(pv[sub], gv[sub], 1.0 / gv[sub])
    return (pred.double() * a + b).float()


def align_disparity(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Align a relative inverse-depth map ``pred`` to ``1 / gt`` by float64 least squares (Depth Anything V2 protocol)."""
    ok = valid & torch.isfinite(pred)
    x, y = pred[ok].double(), 1.0 / gt[ok].double()
    n, sx, sy, sxx, sxy = x.numel(), x.sum(), y.sum(), (x * x).sum(), (x * y).sum()
    den = n * sxx - sx * sx
    a = (n * sxy - sx * sy) / den if den.abs() > 1e-12 else torch.ones_like(den)
    b = (sy - a * sx) / n
    disp = (pred.double() * a + b).clamp_min(1.0 / float(gt[valid].max()))
    return (1.0 / disp).float()


def depth_metrics(pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> dict:
    """AbsRel, RMSE (in the unit of ``gt``) and delta1 on the valid pixels."""
    q, g = pred[valid].double(), gt[valid].double()
    qc = q.clamp_min(LOG_FLOOR)
    ratio = torch.maximum(qc / g, g / qc)
    return dict(
        absrel=float(((q - g).abs() / g).mean()),
        rmse=float(((q - g) ** 2).mean().sqrt()),
        delta1=float((ratio < 1.25).double().mean()),
    )
