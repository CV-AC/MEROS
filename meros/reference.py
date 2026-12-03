"""Differentiable PyTorch reference of MEROS attention and a dense FP64 oracle.

The reference is the mathematical definition of MEROS written with plain PyTorch ops: one SDPA call per 16x16
window over [special keys | the window's 256 keys | the gathered far samples], with ``log r`` added to the far logits and
``-inf`` on the far samples owned by the window itself. It supports autograd (fine-tuning), any dtype / head dim, additive
or boolean attention biases in original token coordinates, and is used to check the fast kernels. It is slow; use
:class:`meros.MerosOp` for inference.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .indices import WINDOW, make_indices, owner_window

EXACT_SDPA = F.scaled_dot_product_attention    # captured at import: never a patched version


def _geometry(q: Tensor, k: Tensor, v: Tensor, grid, special: int):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be [B, H, T, D] (after the model's own position encoding)")
    rows, cols = map(int, grid)
    b, h, t, d = q.shape
    if min(rows, cols, b, h, d) <= 0 or rows % WINDOW or cols % WINDOW or special < 0:
        raise ValueError("the patch grid must be a multiple of 16 in both axes (pad the image)")
    if t != rows * cols + special or k.shape != q.shape or v.shape[:3] != q.shape[:3]:
        raise ValueError("bidirectional self-attention with T = special + rows * cols; special tokens are a prefix")
    if not (q.device == k.device == v.device and q.dtype == k.dtype == v.dtype and q.is_floating_point()):
        raise ValueError("q, k, v must share device and floating dtype")
    return b, h, t, d


def _bias_subset(bias, query_ids, key_ids, shape):
    """Gather an attention bias given in original token coordinates (bool True = may attend)."""
    if bias is None:
        return None
    b, h, t, _ = shape
    if bias.ndim < 2 or bias.shape[-1] not in (1, t) or bias.shape[-2] not in (1, t):
        raise ValueError("bias must broadcast to [B, H, T, T] in original token coordinates")
    mask = bias
    if mask.shape[-2] != 1:
        mask = mask.index_select(-2, query_ids)
    return mask.expand(b, h, len(query_ids), t).gather(-1, key_ids[None, :, None, :].expand(b, h, len(query_ids), -1))


def meros_attention_reference(q: Tensor, k: Tensor, v: Tensor, *, grid, num_special: int, r: int,
                              sample_indices: Optional[Tensor] = None, seed: int = 17, layer: int = 0,
                              attn_bias: Optional[Tensor] = None,
                              scale: Optional[float] = None, dropout_p: float = 0.0,
                              exact_attention: Callable = EXACT_SDPA) -> Tensor:
    """MEROS attention, differentiable. ``sample_indices``: int64 [H, N/r] patch positions (no special offset); by
    default the frozen sample of ``(layer, seed)``."""
    b, h, t, d = _geometry(q, k, v, grid, num_special)
    if r == 1:
        return exact_attention(q, k, v, attn_bias, dropout_p, False, scale=scale)
    if r not in (2, 4, 8):
        raise ValueError("r must be 1, 2, 4 or 8")
    n = int(grid[0]) * int(grid[1])
    if sample_indices is None:
        sample_indices = make_indices(grid, layer, h, r, seed)
    if sample_indices.dtype != torch.int64 or tuple(sample_indices.shape) != (h, n // r):
        raise ValueError("sample_indices must be int64 [H, N/r]")
    index = sample_indices.to(q.device) + num_special
    sk = k.gather(2, index[None, :, :, None].expand(b, h, -1, d))
    sv = v.gather(2, index[None, :, :, None].expand(b, h, -1, v.shape[-1]))
    patch = torch.arange(n, device=q.device).reshape(int(grid[0]), int(grid[1]))
    windows = patch.reshape(grid[0] // WINDOW, WINDOW, grid[1] // WINDOW, WINDOW).permute(0, 2, 1, 3).reshape(-1, WINDOW * WINDOW)
    owner = owner_window(index - num_special, int(grid[1]))
    specials = torch.arange(num_special, device=q.device)
    weight_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    outputs, destinations = [], []
    for window, patch_ids in enumerate(windows):
        query_ids = patch_ids + num_special
        exact_ids = torch.cat((specials, query_ids))
        keys = torch.cat((k[:, :, exact_ids], sk), 2)
        values = torch.cat((v[:, :, exact_ids], sv), 2)
        log_far = torch.full(index.shape, math.log(r), device=q.device, dtype=weight_dtype)
        log_far = log_far.masked_fill(owner == window, -torch.inf)       # the window's own samples are already exact
        log_weight = torch.cat((torch.zeros((h, len(exact_ids)), device=q.device, dtype=weight_dtype), log_far), 1)[None, :, None, :]
        original_ids = torch.cat((exact_ids[None].expand(h, -1), index), 1)
        bias = _bias_subset(attn_bias, query_ids, original_ids, q.shape)
        if bias is not None:
            if bias.dtype == torch.bool:
                bias = torch.zeros_like(bias, dtype=weight_dtype).masked_fill(~bias, -torch.inf)
            log_weight = log_weight + bias
        # one softmax over near + special + far (not three separately normalised outputs)
        outputs.append(exact_attention(q[:, :, query_ids], keys, values, log_weight, dropout_p, False, scale=scale))
        destinations.append(query_ids)
    if num_special:
        bias = attn_bias
        if bias is not None and bias.shape[-2] != 1:
            bias = bias[..., :num_special, :]
        outputs.append(exact_attention(q[:, :, :num_special], k, v, bias, dropout_p, False, scale=scale))
        destinations.append(specials)
    original_order = torch.cat(destinations).argsort()
    return torch.cat(outputs, 2).index_select(2, original_order)


def dense_fp64_reference(q: Tensor, k: Tensor, v: Tensor, *, grid, num_special: int, r: int, sample_indices: Tensor,
                         attn_bias: Optional[Tensor] = None, scale=None) -> Tensor:
    """Independent O(T^2) oracle for small inputs: per-key weights on all original keys, one softmax, FP64."""
    b, h, t, d = _geometry(q, k, v, grid, num_special)
    s = num_special
    n = grid[0] * grid[1]
    index = sample_indices.to(q.device) + s
    weight = torch.zeros((h, t, t), device=q.device, dtype=torch.float64)
    weight.scatter_(2, index[:, None, :].expand(h, t, -1), float(r))
    ids = torch.arange(n, device=q.device)
    owners = owner_window(ids, int(grid[1]))
    weight[:, s:, s:] = torch.where((owners[:, None] == owners[None, :])[None], 1.0, weight[:, s:, s:])
    weight[:, :, :s] = 1
    weight[:, :s, :] = 1
    if r == 1:
        weight.fill_(1)
    scores = (q.double() @ k.double().transpose(-1, -2)) * (d ** -0.5 if scale is None else scale)
    scores = scores + weight.log()[None]
    if attn_bias is not None:
        if attn_bias.dtype == torch.bool:
            scores = scores.masked_fill(~attn_bias, -torch.inf)
        else:
            scores = scores + attn_bias.double()
    return scores.softmax(-1).nan_to_num(nan=0.0) @ v.double()


__all__ = ["meros_attention_reference", "dense_fp64_reference", "EXACT_SDPA"]
