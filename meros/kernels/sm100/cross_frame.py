"""Cross-frame MEROS on Blackwell: the operator of :mod:`meros.kernels.cross_frame`, computed with the CuTe DSL kernel
of this package, one launch per cached frame, merged exactly.

The softmax runs over [S prefix keys | F cached frames], and its key set splits by frame: for frame f, the 256 keys of
the query's own window (exact) and the far samples of that frame's slot (weight r). That is what the kernel computes for
(the newest frame's queries, frame f's keys and values, the slot's sample ids). The kernel can write the log-sum-exp of
each row (log2 units); with per-frame outputs o_f and normalisers Z_f = 2^lse_f, the merged result is

    out = (A_s + sum_f Z_f o_f) / (Z_s + sum_f Z_f),        A_s, Z_s: the S prefix keys, computed in FP32.

Every launch gets SPECIAL0 all-zero special keys and values (the pack writes zeros when the input has no special
tokens), which add exactly SPECIAL0 to each Z_f and nothing to the numerator; that constant is subtracted in the merge.
The packed keys and values of a frame are kept per slot, so a step costs one pack, F launches and one merge.
"""
from __future__ import annotations

import importlib.util
import math

import torch
import triton
import triton.language as tl
from torch import Tensor

from ...indices import make_indices, window_order
from .launcher import pad_index
from .pack import pack, scatter

LOG2E = 1.4426950408889634
SPECIAL0 = 5
_COMPILED: dict = {}
_SHARED: dict = {}


def supported(query: Tensor) -> str | None:
    """None if this path can run for queries like ``query`` ([1, H, N, D]), else the reason."""
    if not query.is_cuda or torch.cuda.get_device_capability(query.device)[0] != 10:
        return "needs a Blackwell data-center GPU (compute capability 10.x)"
    if importlib.util.find_spec("cutlass") is None or importlib.util.find_spec("cuda") is None:
        return "nvidia-cutlass-dsl is not installed (pip install -e '.[blackwell]')"
    if query.dtype != torch.bfloat16 or query.shape[-1] != 64:
        return "needs bf16 and head_dim 64"
    return None


@triton.jit
def _merge(PO, W, AS, DEN, OUT, FRAMES, ROWS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    """OUT[row] = (AS[row] + sum_f W[f, row] * PO[f, row]) / DEN[row] in FP32; rows are (token, head) pairs."""
    rows = (tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    m = rows < ROWS
    off = rows[:, None] * D + tl.arange(0, D)[None, :]
    acc = tl.load(AS + off, mask=m[:, None], other=0.0)
    for f in tl.range(0, FRAMES):
        w = tl.load(W + f * ROWS + rows, mask=m, other=0.0)
        o = tl.load(PO + f * ROWS * D + off, mask=m[:, None], other=0.0).to(tl.float32)
        acc += w[:, None] * o
    den = tl.load(DEN + rows, mask=m, other=1.0)
    tl.store(OUT + off, (acc / den[:, None]).to(OUT.dtype.element_ty), mask=m[:, None])


def _compile(pq, pk, pv, po, lse, r: int, tile):
    """The kernel of :func:`meros.kernels.sm100.launcher.compile_native` with the log-sum-exp output enabled."""
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from . import fmha as module

    b, n, h, d = pq.shape
    p = pk.shape[1] - n - tile[1]
    real = n // r
    if p % tile[1] or p < real or p - real >= tile[1]:
        raise ValueError((p, real, tile))
    shape = (b, n, n, p + 256 + SPECIAL0, h, h, d, d)
    scales = (cutlass.Float32(math.log2(math.e) / math.sqrt(d)), cutlass.Float32(1 / math.sqrt(d)), cutlass.Float32(1))
    key = (tuple(pq.shape), tuple(pk.shape), r, tuple(tile), real, str(pq.device))
    if key not in _COMPILED:
        fmha = module.SpatialSampleBlackwellFullAttention(cutlass.Float32, cutlass.Float32, tile, d, True,
                                                           module.fmha_utils.MaskEnum.RESIDUAL_MASK, False, False)
        fmha.sample_count = p
        fmha.real_sample_count = real
        fmha.window_count = n // 256
        fmha.special_count = SPECIAL0
        fmha.r = r
        fmha.log_weight_raw = math.log(r) * math.sqrt(d)
        tensors = [from_dlpack(x.unsqueeze(3), assumed_align=16) for x in (pq, pk, pv, po)]
        args = (*tensors, shape, None, None, from_dlpack(lse, assumed_align=16), None, *scales, None, None, None, None,
                None, cuda.CUstream(torch.cuda.current_stream().cuda_stream), False)
        _COMPILED[key] = cute.compile(fmha, *args, options="--opt-level=2")
    return _COMPILED[key], shape, scales


class CrossFrameSm100:
    """Blackwell path of :class:`meros.kernels.cross_frame.CrossFrameMeros` (same call and result)."""

    def __init__(self, grid, window: int, heads: int, layer: int, r: int = 8, seed: int = 17, tile=(128, 128)):
        self.grid, self.window, self.heads, self.layer = tuple(grid), int(window), heads, layer
        self.r, self.seed = r, seed
        self.tile = (int(tile[0]), int(tile[1]))
        self.pk = None

    def _setup(self, q: Tensor):
        from cutlass.cute.runtime import from_dlpack
        rows, cols = self.grid
        n, h, d, w, tk = rows * cols, self.heads, q.shape[-1], self.window, self.tile[1]
        orders = [window_order(make_indices(self.grid, self.layer + 1000 * f, h, self.r, self.seed), self.grid)
                  for f in range(w)]
        self.index = [pad_index(order, n, self.r, tk).to(q.device) for order in orders]
        p = self.index[0].shape[-1]
        self.pk = torch.zeros((w, 1, p + n + tk, h, d), device=q.device, dtype=q.dtype)      # packed keys of every slot
        self.pv = torch.zeros_like(self.pk)
        key = (n, h, d, w, str(q.device))
        if key not in _SHARED:                                     # shared by all blocks (they run one after another)
            s = dict(pq=torch.zeros((1, n, h, d), device=q.device, dtype=q.dtype),
                     po=torch.zeros((w, 1, n, h, d), device=q.device, dtype=q.dtype),
                     lse=torch.zeros((w, 1, n, h), device=q.device, dtype=torch.float32),
                     out=torch.zeros((1, n, h, d), device=q.device, dtype=q.dtype))
            s["tq"] = from_dlpack(s["pq"].unsqueeze(3), assumed_align=16)
            s["to"] = [from_dlpack(s["po"][f].unsqueeze(3), assumed_align=16) for f in range(w)]
            s["tl"] = [from_dlpack(s["lse"][f], assumed_align=16) for f in range(w)]
            _SHARED[key] = s
        self.s = _SHARED[key]
        self.tk = [from_dlpack(self.pk[f].unsqueeze(3), assumed_align=16) for f in range(w)]
        self.tv = [from_dlpack(self.pv[f].unsqueeze(3), assumed_align=16) for f in range(w)]
        self.compiled, self.shape, self.scales = _compile(self.s["pq"], self.pk[0], self.pv[0], self.s["po"][0],
                                                          self.s["lse"][0], self.r, self.tile)

    def __call__(self, query: Tensor, key: Tensor, value: Tensor, keys: Tensor, values: Tensor, slot: int,
                 frames: int) -> Tensor:
        import cuda.bindings.driver as cuda
        _, h, n, d = query.shape
        special = keys.shape[2] - frames * n
        if self.pk is None:
            self._setup(query)
        s = self.s
        # the newest frame's queries and its slot's keys / values, window-major (no special tokens: zeros are packed)
        buffers = (s["pq"], self.pk[slot], self.pv[slot], None)
        pack(query, key, value, self.index[slot], self.grid, buffers, self.tile[1])
        stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
        for f in range(frames):
            self.compiled(s["tq"], self.tk[f], self.tv[f], s["to"][f], self.shape, None, None, s["tl"][f], None,
                          *self.scales, None, None, None, None, None, stream, False)
        with torch.autocast(device_type="cuda", enabled=False):              # the merge runs in FP32
            lse = s["lse"][:frames, 0]                                         # [F, N, H], log2 units
            ks, vs = keys[0, :, :special].float(), values[0, :, :special].float()
            ls = torch.einsum("nhd,hsd->nhs", s["pq"][0].float(), ks) * (LOG2E / math.sqrt(d))
            m = torch.maximum(lse.amax(0), ls.amax(-1))                       # [N, H]
            w = torch.exp2(lse - m)
            ws = torch.exp2(ls - m[..., None])
            den = (w.sum(0) - frames * SPECIAL0 * torch.exp2(-m) + ws.sum(-1)).contiguous()
            a_s = torch.einsum("nhs,hsd->nhd", ws, vs).contiguous()
            _merge[(triton.cdiv(n * h, 64),)](s["po"], w.contiguous(), a_s, den, s["out"], int(frames),
                                              ROWS=n * h, D=d, BLOCK=64, num_warps=4)
        out = torch.empty((1, h, n, d), device=query.device, dtype=query.dtype)
        scatter(s["out"], out, self.grid)
        return out


def clear() -> None:
    """Free the buffers shared by the blocks (e.g. before switching models or frame sizes)."""
    _SHARED.clear()


__all__ = ["CrossFrameSm100", "supported", "clear"]
