"""Fused RoPE for DINOv3: rotate the patch tokens of q and k in one launch (prefix tokens are copied unchanged).

Falls back to the model's own ``apply_rope`` when the fused kernel does not apply (dtype, head dim, autograd).
"""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

if triton is not None:

    @triton.jit
    def _rope_qk_kernel(
        q_ptr, k_ptr, sin_ptr, cos_ptr, qo_ptr, ko_ptr,
        sq_b, sq_h, sq_n, sk_b, sk_h, sk_n, so_b, so_h, so_n,
        H, N, PREFIX,
        D: tl.constexpr, HALF: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        bh = tl.program_id(1)
        b = (bh // H).to(tl.int64)
        h = (bh % H).to(tl.int64)
        t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        tmask = t < N
        patch = t >= PREFIX
        row = tl.where(patch, t - PREFIX, 0)
        d = tl.arange(0, HALF)
        pm = (tmask & patch)[:, None]
        sin1 = tl.load(sin_ptr + row[:, None] * D + d[None, :], mask=pm, other=0.0)
        sin2 = tl.load(sin_ptr + row[:, None] * D + HALF + d[None, :], mask=pm, other=0.0)
        cos1 = tl.load(cos_ptr + row[:, None] * D + d[None, :], mask=pm, other=0.0)
        cos2 = tl.load(cos_ptr + row[:, None] * D + HALF + d[None, :], mask=pm, other=0.0)
        m2 = tmask[:, None]
        t64 = t.to(tl.int64)
        # q
        qb = q_ptr + b * sq_b + h * sq_h + t64[:, None] * sq_n
        x1 = tl.load(qb + d[None, :], mask=m2, other=0.0)
        x2 = tl.load(qb + HALF + d[None, :], mask=m2, other=0.0)
        a1, a2 = x1.to(sin1.dtype), x2.to(sin1.dtype)
        r1 = tl.where(patch[:, None], a1 * cos1 + (-a2) * sin1, a1)
        r2 = tl.where(patch[:, None], a2 * cos2 + a1 * sin2, a2)
        ob = qo_ptr + b * so_b + h * so_h + t64[:, None] * so_n
        tl.store(ob + d[None, :], r1.to(x1.dtype), mask=m2)
        tl.store(ob + HALF + d[None, :], r2.to(x1.dtype), mask=m2)
        # k
        kb = k_ptr + b * sk_b + h * sk_h + t64[:, None] * sk_n
        y1 = tl.load(kb + d[None, :], mask=m2, other=0.0)
        y2 = tl.load(kb + HALF + d[None, :], mask=m2, other=0.0)
        c1, c2 = y1.to(sin1.dtype), y2.to(sin1.dtype)
        s1 = tl.where(patch[:, None], c1 * cos1 + (-c2) * sin1, c1)
        s2 = tl.where(patch[:, None], c2 * cos2 + c1 * sin2, c2)
        kob = ko_ptr + b * so_b + h * so_h + t64[:, None] * so_n
        tl.store(kob + d[None, :], s1.to(y1.dtype), mask=m2)
        tl.store(kob + HALF + d[None, :], s2.to(y1.dtype), mask=m2)


def _token_major_like(x: Tensor) -> Tensor:
    b, h, n, d = x.shape
    buf = torch.empty((b, n, h, d), device=x.device, dtype=x.dtype)
    return buf.permute(0, 2, 1, 3)


def rope_qk_fused(q: Tensor, k: Tensor, sin: Tensor, cos: Tensor) -> tuple[Tensor, Tensor]:
    """Rotate the patch tokens of q and k (prefix tokens copied) in one launch -> two ``[B,H,N,D]`` token-major views."""
    b, h, n, d = q.shape
    qo, ko = _token_major_like(q), _token_major_like(k)
    sin, cos = sin.reshape(-1, d).contiguous(), cos.reshape(-1, d).contiguous()
    prefix = n - sin.shape[0]
    block_t = 32 if d >= 128 else 64
    _rope_qk_kernel[(triton.cdiv(n, block_t), b * h)](
        q, k, sin, cos, qo, ko,
        q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
        qo.stride(0), qo.stride(1), qo.stride(2), h, n, prefix, D=d, HALF=d // 2, BLOCK_T=block_t, num_warps=4,
    )
    return qo, ko


def rope_qk(attn, q: Tensor, k: Tensor, rope) -> tuple[Tensor, Tensor]:
    """Rotate q and k with the fused kernel; fall back to ``attn.apply_rope`` when it does not apply."""
    sin, cos = rope
    usable = (
        triton is not None and q.is_cuda and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and q.dtype == k.dtype and q.shape[-1] % 2 == 0 and q.shape[-1] in (32, 64, 128) and sin.shape == cos.shape
        and sin.shape[-1] == q.shape[-1] and sin.dtype == cos.dtype and q.stride(-1) == 1 and k.stride(-1) == 1
        and 0 <= q.shape[2] - sin.numel() // sin.shape[-1] <= 16
        and not (torch.is_grad_enabled() and (q.requires_grad or k.requires_grad))
    )
    if not usable:
        return attn.apply_rope(q, k, rope)
    return rope_qk_fused(q, k, sin, cos)
