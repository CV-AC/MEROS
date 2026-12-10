"""MEROS for cross-frame attention over a key-value cache (Depth Pro 2 video streaming).

In a cross-frame block, the N patch queries of the newest frame attend to

    [S pooled prefix keys | the patch keys of the F cached frames]        (F <= window, the newest frame included)

MEROS extends to this key set frame by frame, under one softmax per query:

* exact: the S prefix keys and, in every cached frame, the 256 keys of the query's own 16 x 16 window;
* sampled: in every cached frame, the static far samples of that frame's cache slot, 16 / r keys per 4 x 4 cell drawn by
  :func:`meros.make_indices` with the stream ``layer + 1000 * slot`` and weighted by r; samples inside the query's own
  window are skipped, because that window is already exact.

With one cached frame this is the MEROS operator of the layer restricted to the patch queries. The samples do not depend
on the input, so a frame is packed once, when it enters the cache, and its packed keys stay valid until its slot is
overwritten.

Kernels (same operator and samples; they differ in data movement):

=============  =========================  ===========================================================================
path           hardware                   implementation
=============  =========================  ===========================================================================
``sm100``      Blackwell (sm_100 / 103)   the CuTe DSL kernel of ``meros.kernels.sm100``, one launch per cached frame,
                                          merged with the per-frame log-sum-exp (``meros/kernels/sm100/cross_frame.py``)
``tma``        Hopper and newer (sm_90+)  Triton with TMA descriptors
``generic``    any CUDA GPU (sm_80+)      Triton with pointer loads
``reference``  anywhere                   dense PyTorch definition in FP64 (small shapes only)
=============  =========================  ===========================================================================
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from ..indices import make_indices

WINDOW = 16
PATHS = ("sm100", "tma", "generic", "reference")


def slot_indices(grid, window: int, layer: int, heads: int, r: int, seed: int = 17) -> Tensor:
    """CPU int64 ``[window, heads, N / r]``: the far samples of every cache slot, cell-major inside the frame."""
    rows, cols = grid
    out = torch.stack([make_indices(grid, layer + 1000 * slot, heads, r, seed) for slot in range(window)])
    cell = (out // cols // 4) * (cols // 4) + (out % cols) // 4
    if not bool((cell == torch.arange(out.shape[-1]) // (16 // r)).all()):
        raise RuntimeError("far samples are not cell-major")
    return out


def cross_frame_reference(query: Tensor, keys: Tensor, values: Tensor, grid, window: int, layer: int, slot: int,
                          frames: int, *, r: int = 8, seed: int = 17, special: int = 5) -> Tensor:
    """Dense FP64 definition of the operator (small shapes only).

    query: ``[1, H, N, D]``; keys / values: ``[1, H, S + frames * N, D]`` (prefix first, then the frames in slot order).
    ``slot`` is the cache slot of the newest frame; the result does not depend on it.
    """
    rows, cols = grid
    _, h, n, d = query.shape
    index = slot_indices(grid, window, layer, h, r, seed).to(query.device)
    logit = query.double() @ keys.double().transpose(-1, -2) * d ** -0.5         # [1, H, N, S + F N]
    pos = torch.arange(n, device=query.device)
    win = (pos // cols // WINDOW) * (cols // WINDOW) + (pos % cols) // WINDOW
    same = win[:, None] == win[None, :]                                          # [N, N]: same 16 x 16 window
    bias = torch.full((h, n, special + frames * n), float("-inf"), dtype=torch.float64, device=query.device)
    bias[:, :, :special] = 0.0
    for f in range(frames):
        block = bias[:, :, special + f * n: special + (f + 1) * n]
        far = torch.zeros((h, n), dtype=torch.bool, device=query.device)
        far.scatter_(1, index[f], True)                                          # sampled keys of the slot
        block[far[:, None, :].expand(h, n, n)] = math.log(r)
        block[same[None].expand(h, n, n)] = 0.0                                  # own window: exact, weight 1
    p = torch.softmax(logit + bias[None], dim=-1)
    return (p @ values.double()).to(query.dtype)


try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None

if triton is not None:

    @triton.jit
    def _online_softmax(q, k, v, bias, m_i, l_i, acc, qk_scale):
        """One key block: k [D, BLOCK_N], v [BLOCK_N, D], bias [BLOCK_N] in log2 units (-inf drops a key)."""
        s = tl.dot(q, k) * qk_scale + bias[None, :]
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = tl.dot(p.to(v.dtype), v, acc * alpha[:, None])
        return m_new, l_i, acc

    @triton.jit
    def _cross_frame_tma(desc_q, desc_k, desc_v, desc_ks, desc_vs, desc_fk, desc_fv, desc_o, qk_scale, far_log2, FRAMES,
                         WCOLS: tl.constexpr, ROWS: tl.constexpr, SPECIAL: tl.constexpr, PF: tl.constexpr,
                         D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_S: tl.constexpr,
                         SAMPLES_PER_CELL: tl.constexpr, CELL_COLS: tl.constexpr):
        TILES: tl.constexpr = 256 // BLOCK_M
        RBQ: tl.constexpr = BLOCK_M // 16
        BLOCK_NL: tl.constexpr = BLOCK_N if BLOCK_N <= 256 else 256
        TPW: tl.constexpr = 256 // BLOCK_NL                      # key tiles per window
        TPF: tl.constexpr = (PF + BLOCK_N - 1) // BLOCK_N         # far tiles per frame
        pid = tl.program_id(0)
        h = tl.program_id(1)
        win = pid // TILES
        win_r = win // WCOLS
        win_c = win % WCOLS
        row0 = win_r * 16 + (pid % TILES) * RBQ
        col0 = win_c * 16

        q = tl.reshape(desc_q.load([0, h, row0, col0, 0]), [BLOCK_M, D])
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        # (1) exact: the query's window in every cached frame (frames are stacked along the rows of the descriptor)
        zero_n = tl.zeros((BLOCK_NL,), dtype=tl.float32)
        for t in tl.range(0, FRAMES * TPW):
            r = (t // TPW) * ROWS + win_r * 16 + (t % TPW) * (BLOCK_NL // 16)
            k = tl.reshape(desc_k.load([0, h, r, col0, 0]), [BLOCK_NL, D])
            v = tl.reshape(desc_v.load([0, h, r, col0, 0]), [BLOCK_NL, D])
            m_i, l_i, acc = _online_softmax(q, tl.trans(k), v, zero_n, m_i, l_i, acc, qk_scale)

        # (2) exact: the pooled prefix keys
        if SPECIAL > 0:
            ks = tl.reshape(desc_ks.load([0, h, 0, 0]), [BLOCK_S, D])
            vs = tl.reshape(desc_vs.load([0, h, 0, 0]), [BLOCK_S, D])
            sb = tl.where(tl.arange(0, BLOCK_S) < SPECIAL, 0.0, float("-inf"))
            m_i, l_i, acc = _online_softmax(q, tl.trans(ks), vs, sb, m_i, l_i, acc, qk_scale)

        # (3) sampled: the far samples of every cached frame, weight r; samples inside the query's window are skipped
        for t in tl.range(0, FRAMES * TPF):
            n0 = (t % TPF) * BLOCK_N
            k = tl.reshape(desc_fk.load([t // TPF, h, n0, 0]), [BLOCK_N, D])
            v = tl.reshape(desc_fv.load([t // TPF, h, n0, 0]), [BLOCK_N, D])
            j = n0 + tl.arange(0, BLOCK_N)
            cell = j // SAMPLES_PER_CELL
            inside = ((cell // CELL_COLS) // 4 == win_r) & ((cell % CELL_COLS) // 4 == win_c)
            fb = tl.where((j < PF) & (inside == 0), far_log2, float("-inf"))
            m_i, l_i, acc = _online_softmax(q, tl.trans(k), v, fb, m_i, l_i, acc, qk_scale)

        out = (acc / l_i[:, None]).to(desc_o.dtype)
        desc_o.store([0, h, row0, col0, 0], tl.reshape(out, [1, 1, RBQ, 16, D]))

    @triton.jit
    def _cross_frame_generic(Q, KP, VP, KS, VS, FK, FV, O, sq_h, sq_n, sk_h, sk_n, sv_h, sv_n, ss_h, ss_n, sf_f, sf_h,
                             so_h, so_n, qk_scale, far_log2, FRAMES,
                             COLS: tl.constexpr, WCOLS: tl.constexpr, N: tl.constexpr, SPECIAL: tl.constexpr,
                             PF: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                             BLOCK_S: tl.constexpr, SAMPLES_PER_CELL: tl.constexpr, CELL_COLS: tl.constexpr):
        TILES: tl.constexpr = 256 // BLOCK_M
        pid = tl.program_id(0)
        h = tl.program_id(1).to(tl.int64)
        win = pid // TILES
        win_r = win // WCOLS
        win_c = win % WCOLS
        dd = tl.arange(0, D)
        loc = (pid % TILES) * BLOCK_M + tl.arange(0, BLOCK_M)
        q_tok = ((win_r * 16 + loc // 16) * COLS + win_c * 16 + loc % 16).to(tl.int64)
        q = tl.load(Q + h * sq_h + q_tok[:, None] * sq_n + dd[None, :])
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, D), dtype=tl.float32)

        # (1) exact: the query's window in every cached frame
        zero_n = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for f in range(0, FRAMES):
            for n0 in range(0, 256, BLOCK_N):
                kl = n0 + tl.arange(0, BLOCK_N)
                tok = (f * N + (win_r * 16 + kl // 16) * COLS + win_c * 16 + kl % 16).to(tl.int64)
                k = tl.load(KP + h * sk_h + tok[None, :] * sk_n + dd[:, None])
                v = tl.load(VP + h * sv_h + tok[:, None] * sv_n + dd[None, :])
                m_i, l_i, acc = _online_softmax(q, k, v, zero_n, m_i, l_i, acc, qk_scale)

        # (2) exact: the pooled prefix keys
        if SPECIAL > 0:
            js = tl.arange(0, BLOCK_S)
            real = js < SPECIAL
            ks = tl.load(KS + h * ss_h + js[None, :] * ss_n + dd[:, None], mask=real[None, :], other=0.0)
            vs = tl.load(VS + h * ss_h + js[:, None] * ss_n + dd[None, :], mask=real[:, None], other=0.0)
            m_i, l_i, acc = _online_softmax(q, ks, vs, tl.where(real, 0.0, float("-inf")), m_i, l_i, acc, qk_scale)

        # (3) sampled: the far samples of every cached frame, weight r; samples inside the query's window are skipped
        for f in range(0, FRAMES):
            for n0 in range(0, PF, BLOCK_N):
                j = n0 + tl.arange(0, BLOCK_N)
                ok = j < PF
                base = f * sf_f + h * sf_h
                k = tl.load(FK + base + j[None, :] * D + dd[:, None], mask=ok[None, :], other=0.0)
                v = tl.load(FV + base + j[:, None] * D + dd[None, :], mask=ok[:, None], other=0.0)
                cell = j // SAMPLES_PER_CELL
                inside = ((cell // CELL_COLS) // 4 == win_r) & ((cell % CELL_COLS) // 4 == win_c)
                fb = tl.where(ok & (inside == 0), far_log2, float("-inf"))
                m_i, l_i, acc = _online_softmax(q, k, v, fb, m_i, l_i, acc, qk_scale)

        out = (acc / l_i[:, None]).to(O.dtype.element_ty)
        tl.store(O + h * so_h + q_tok[:, None] * so_n + dd[None, :], out)


def available_paths(query: Tensor) -> list:
    """Kernel paths that can run for queries like ``query`` ([1, H, N, D]), fastest first."""
    if not query.is_cuda:
        return ["reference"]
    out = []
    from .sm100.cross_frame import supported as sm100_supported
    if sm100_supported(query) is None:
        out.append("sm100")
    cap = torch.cuda.get_device_capability(query.device)
    if cap >= (9, 0) and query.dtype in (torch.bfloat16, torch.float16) and query.shape[-1] in (64, 128):
        out.append("tma")
    if triton is not None and query.shape[-1] in (16, 32, 64, 128):
        out.append("generic")
    return out + ["reference"]


class CrossFrameMeros:
    """Cross-frame MEROS of one block: ``op(query, key, value, keys, values, slot, frames) -> [1, H, N, D]``.

    query / key / value: the newest frame's patch q, k, v ``[1, H, N, D]``. keys / values: the cache's live tensors
    ``[1, H, S + frames * N, D]``: the pooled prefix, then the cached frames in slot order (the newest one at ``slot``).

    Args:
        grid: patch grid (rows, cols) of a frame; both multiples of 16.
        window: cache size in frames.
        layer: block index (selects the samples).
        r: budget 2 / 4 / 8.
        seed: sampling seed.
        path: ``"auto"`` (the first of :func:`available_paths`) or one of :data:`PATHS`.
        tile: (BLOCK_M, BLOCK_N, num_warps, num_stages) of the Triton kernels.
    """

    def __init__(self, grid, window: int, layer: int, r: int = 8, seed: int = 17, path: str = "auto",
                 tile=(128, 128, 4, 3)):
        rows, cols = map(int, grid)
        if rows % WINDOW or cols % WINDOW:
            raise ValueError(f"patch grid {grid} must be a multiple of 16 in both axes")
        if r not in (2, 4, 8):
            raise ValueError("r must be 2, 4 or 8")
        if path != "auto" and path not in PATHS:
            raise ValueError(f"unknown path {path!r}; choose 'auto' or one of {PATHS}")
        self.grid, self.window, self.layer = (rows, cols), int(window), int(layer)
        self.r, self.seed, self.path = r, seed, path
        self.tile = tuple(tile)
        self.last_path = None
        self._far = None              # Triton paths: packed far samples of every slot, [window, H, N / r, D] each
        self._sm100 = None

    def __call__(self, query: Tensor, key: Tensor, value: Tensor, keys: Tensor, values: Tensor, slot: int,
                 frames: int) -> Tensor:
        b, h, n, d = query.shape
        rows, cols = self.grid
        special = keys.shape[2] - frames * n
        if b != 1 or n != rows * cols or special < 0 or not 1 <= frames <= self.window or not 0 <= slot < self.window:
            raise ValueError(f"cross-frame MEROS: batch 1, {rows * cols} patch queries, 1..{self.window} cached frames")
        path = self.path if self.path != "auto" else available_paths(query)[0]
        self.last_path = "cross_frame_" + path
        if path == "reference":
            return cross_frame_reference(query, keys, values, self.grid, self.window, self.layer, slot, frames,
                                         r=self.r, seed=self.seed, special=special)
        if path == "sm100":
            if self._sm100 is None:
                from .sm100.cross_frame import CrossFrameSm100
                self._sm100 = CrossFrameSm100(self.grid, self.window, h, self.layer, self.r, self.seed)
            return self._sm100(query, key, value, keys, values, slot, frames)
        return self._triton(path, query.contiguous(), key, value, keys, values, slot, frames, special)

    def _triton(self, path, query, key, value, keys, values, slot, frames, special):
        from .pack import pack_pair
        _, h, n, d = query.shape
        rows, cols = self.grid
        m = 16 // self.r
        if self._far is None or self._far[0].shape[1:] != (h, n // self.r, d) or self._far[0].dtype != query.dtype:
            index = slot_indices(self.grid, self.window, self.layer, h, self.r, self.seed).to(query.device)
            far_k = torch.zeros((self.window, h, n // self.r, d), device=query.device, dtype=query.dtype)
            self._far = (far_k, torch.zeros_like(far_k), index)
        far_k, far_v, index = self._far
        pack_pair(key, value, index[slot], 512, 4 if n <= 4096 else 2, samples_per_cell=m,
                  out=(far_k[slot:slot + 1], far_v[slot:slot + 1]))
        out = torch.empty((1, h, n, d), device=query.device, dtype=query.dtype)
        bm, bn, warps, stages = self.tile
        block_s = max(16, triton.next_power_of_2(max(special, 1)))
        kp, vp = keys[:, :, special:], values[:, :, special:]
        ks, vs = keys[:, :, :special], values[:, :, :special]
        windows = (rows // WINDOW) * (cols // WINDOW)
        common = dict(SPECIAL=special, PF=n // self.r, D=d, BLOCK_M=bm, BLOCK_N=bn, BLOCK_S=block_s,
                      SAMPLES_PER_CELL=m, CELL_COLS=cols // 4, num_warps=warps, num_stages=stages)
        scale = (d ** -0.5) * 1.4426950408889634
        if path == "tma":
            from ._tma import desc4, desc5
            bnl = min(bn, 256)
            _cross_frame_tma[(windows * (256 // bm), h)](
                desc5(query, rows, cols, [1, 1, bm // 16, 16, d]),
                desc5(kp, frames * rows, cols, [1, 1, bnl // 16, 16, d]),
                desc5(vp, frames * rows, cols, [1, 1, bnl // 16, 16, d]), desc4(ks, [1, 1, block_s, d]),
                desc4(vs, [1, 1, block_s, d]), desc4(far_k, [1, 1, bn, d]), desc4(far_v, [1, 1, bn, d]),
                desc5(out, rows, cols, [1, 1, bm // 16, 16, d]), scale, math.log2(self.r), int(frames),
                WCOLS=cols // WINDOW, ROWS=rows, **common)
            return out
        if kp.stride(-1) != 1 or vp.stride(-1) != 1:
            raise ValueError("cross-frame MEROS: keys / values need a unit stride in the head dimension")
        _cross_frame_generic[(windows * (256 // bm), h)](
            query, kp, vp, ks, vs, far_k, far_v, out, query.stride(1), query.stride(2), kp.stride(1), kp.stride(2),
            vp.stride(1), vp.stride(2), ks.stride(1), ks.stride(2), far_k.stride(0), far_k.stride(1), out.stride(1),
            out.stride(2), scale, math.log2(self.r), int(frames), COLS=cols, WCOLS=cols // WINDOW, N=n, **common)
        return out


__all__ = ["CrossFrameMeros", "cross_frame_reference", "slot_indices", "available_paths", "PATHS"]
