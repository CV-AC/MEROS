"""MerosOp: the deployed MEROS attention operator for one layer (inference).

Input: post-position-encoding q, k, v ``[B, H, S + N, D]`` (any strides; S special tokens first, then the N = rows * cols
patch tokens in raster order). Output ``[B, H, S + N, D]`` (a token-major buffer viewed as [B, H, T, D]).

Execution:

1. the S special queries attend to all keys exactly (Triton, on a side stream, concurrent with step 2);
2. the patch queries run one MEROS kernel: exact 16x16 window + exact special keys + the layer's static far samples
   weighted by r, under one softmax. The far samples are gathered ("packed") from the current K / V on every call.

Implementation paths (same operator, same samples; they differ only in data movement and tiling):

=================  =====================================  =================================================
path               hardware                               notes
=================  =====================================  =================================================
``sm100_128``      Blackwell, compute capability 10.x     CuTe DSL tcgen05 kernel, KV tile 128 (B300-validated)
``sm100_64``       Blackwell, compute capability 10.x     same kernel, KV tile 64
``tma_multislot``  Hopper and newer (sm_90+)              Triton + TMA, any r
``tma_r8``         Hopper and newer (sm_90+)              Triton + TMA, r = 8 only
``generic``        any CUDA GPU                           Triton, any head dim / dtype / softmax scale
``reference``      anywhere                               PyTorch, differentiable (used under autograd)
=================  =====================================  =================================================

``path="auto"`` (default) times every applicable fast path once per input shape (CUDA-graph replay, median of 10 calls),
checks that all paths agree, and keeps the fastest -- the selection rule used for every speed number in the paper.
"""
from __future__ import annotations

import math
import os
import statistics
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .indices import make_indices, validate_indices, window_order
from .reference import EXACT_SDPA, meros_attention_reference

FAST_PATHS = ("sm100_128", "sm100_64", "tma_multislot", "tma_r8")
ALL_PATHS = FAST_PATHS + ("generic", "reference")

_CHOICE: dict = {}          # shape key -> chosen path (shared by all layers with that shape)
_REPORTS: dict = {}         # shape key -> timing table of the selection


def _shape_key(q, k, v, grid, r, special):
    return (str(q.device), torch.cuda.get_device_capability(q.device) if q.is_cuda else None, tuple(q.shape), q.dtype,
            q.stride(), k.stride(), v.stride(), tuple(grid), r, special)


def candidate_paths(q: Tensor, r: int, special: int) -> list[str]:
    """Fast paths that can run this call, in the selection order (``tma_multislot`` first: it is the cross-check)."""
    if not q.is_cuda:
        return []
    cap = torch.cuda.get_device_capability(q.device)
    d = q.shape[-1]
    out = []
    if cap >= (9, 0) and q.dtype in (torch.bfloat16, torch.float16) and d in (64, 128):
        out.append("tma_multislot")
        if r == 8:
            out.append("tma_r8")
    if cap[0] == 10:
        from .kernels.sm100 import supported
        for tile in (128, 64):
            if supported(q, r, tile, special) is None:
                out.append(f"sm100_{tile}")
    order = {"tma_multislot": 0, "sm100_128": 1, "sm100_64": 2, "tma_r8": 3}
    return sorted(out, key=order.get)


class MerosOp:
    """MEROS attention of one layer.

    Args:
        grid: patch grid (rows, cols); both multiples of 16.
        num_special: number of special (CLS / register) tokens placed before the patch tokens.
        layer: layer index (selects the layer's frozen sample).
        r: budget, 2 / 4 / 8 (each far key is sampled with probability 1/r and weighted by r). r = 1 is exact attention.
        seed: sampling seed.
        path: ``"auto"`` or one of :data:`ALL_PATHS`. The environment variable ``MEROS_PATH`` overrides ``"auto"``.
        sample_indices: optional frozen int64 [H, N/r] sample (default: :func:`meros.indices.make_indices`).
    """

    def __init__(self, grid, num_special: int, layer: int, r: int = 8, seed: int = 17, path: str = "auto",
                 sample_indices: Optional[Tensor] = None):
        if r not in (1, 2, 4, 8):
            raise ValueError("r must be 1, 2, 4 or 8")
        if path != "auto" and path not in ALL_PATHS:
            raise ValueError(f"unknown path {path!r}; choose 'auto' or one of {ALL_PATHS}")
        self.grid = tuple(map(int, grid))
        if self.grid[0] % 16 or self.grid[1] % 16:
            raise ValueError(f"patch grid {self.grid} must be a multiple of 16 in both axes (pad the image)")
        self.special, self.layer, self.r, self.seed = int(num_special), int(layer), int(r), int(seed)
        self.path = os.environ.get("MEROS_PATH", path) if path == "auto" else path
        self._indices = sample_indices
        self._runners: dict = {}
        self.last_path: Optional[str] = None

    # ------------------------------------------------------------------ samples
    def indices(self, heads: int) -> Tensor:
        if self._indices is None:
            self._indices = make_indices(self.grid, self.layer, heads, self.r, self.seed)
        validate_indices(self._indices, self.grid, heads, self.r)
        return self._indices

    # ------------------------------------------------------------------ public call
    def __call__(self, q: Tensor, k: Tensor, v: Tensor, scale: Optional[float] = None) -> Tensor:
        b, h, t, d = q.shape
        n = self.grid[0] * self.grid[1]
        if t != n + self.special:
            raise ValueError(f"T = {t} tokens, expected {self.special} special + {n} patch tokens for grid {self.grid}")
        if self.r == 1:
            self.last_path = "exact"
            return EXACT_SDPA(q, k, v, scale=scale)
        default_scale = scale is None or abs(scale - d ** -0.5) <= 1e-6 * d ** -0.5
        if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad):
            return self._reference(q, k, v, scale)
        path = self.path
        if path == "auto":
            key = _shape_key(q, k, v, self.grid, self.r, self.special)
            if not default_scale or not candidate_paths(q, self.r, self.special):
                path = "generic" if q.is_cuda else "reference"
            else:
                if key not in _CHOICE:
                    _CHOICE[key] = self._select(q, k, v, key)
                path = _CHOICE[key]
        if path in FAST_PATHS and not default_scale:
            raise ValueError("fast MEROS paths use the default softmax scale head_dim ** -0.5")
        self.last_path = path
        if path == "reference":
            return self._reference(q, k, v, scale)
        if path == "generic":
            return self._generic(q, k, v, scale)
        return self._fast(path, q, k, v)

    # ------------------------------------------------------------------ paths
    def _reference(self, q, k, v, scale):
        self.last_path = "reference"
        return meros_attention_reference(q, k, v, grid=self.grid, num_special=self.special, r=self.r,
                                         sample_indices=self.indices(q.shape[1]), scale=scale)

    def _generic(self, q, k, v, scale):
        key = ("generic", q.shape[1], str(q.device))
        if key not in self._runners:
            from .kernels.generic import GenericMeros
            self._runners[key] = GenericMeros(self.grid, self.special, self.layer, self.r, self.seed,
                                              sample_indices=self.indices(q.shape[1]))
        return self._runners[key](q, k, v, scale=scale)

    def _fast(self, path, q, k, v):
        from .kernels._utils import side_stream
        from .kernels.special import special_attention_into
        b, h, t, d = q.shape
        s = self.special
        key = (path, tuple(q.shape), q.stride(), k.stride(), v.stride(), str(q.device))
        if key not in self._runners:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("MEROS: run the model once eagerly with this input shape before CUDA-graph capture")
            self._runners[key] = self._build(path, q, k, v)
        run = self._runners[key]
        out = torch.empty((b, t, h, d), device=q.device, dtype=q.dtype).transpose(1, 2)
        if s == 0:                                  # e.g. SigLIP: no special token, no side-stream branch
            run(q, k, v, out)
            return out
        current = torch.cuda.current_stream()
        side = side_stream(q.device)
        side.wait_stream(current)
        with torch.cuda.stream(side):
            special_attention_into(q[:, :, :s], k, v, out[:, :, :s])
        run(q, k, v, out)
        current.wait_stream(side)
        return out

    def _build(self, path, q, k, v):
        from .kernels._utils import restore_tuned_configs
        restore_tuned_configs()
        h = q.shape[1]
        index = self.indices(h)
        m = 16 // self.r
        rows, cols = self.grid
        s = self.special
        if path.startswith("sm100"):
            from .kernels import sm100
            tile_k = int(path.split("_")[1])
            reason = sm100.supported(q, self.r, tile_k, s)
            if reason:
                raise NotImplementedError(f"{path}: {reason}")
            return sm100.make_runner(q, k, v, window_order(index, self.grid).to(q.device), self.grid, self.r, s, tile_k)
        if path not in ("tma_multislot", "tma_r8"):
            raise ValueError(path)
        if path == "tma_r8" and self.r != 8:
            raise NotImplementedError("tma_r8 is the r = 8 kernel")
        from .kernels.pack import pack_pair
        from .kernels.tma_multislot import attention_multislot
        from .kernels.tma_r8 import attention_r8
        index = index.to(q.device)
        block, warps = 512, (4 if rows * cols <= 4096 else 2)

        def run(q, k, v, out):
            kp, vp = k[:, :, s:], v[:, :, s:]
            k_far, v_far = pack_pair(kp, vp, index, block, warps, samples_per_cell=m)
            if path == "tma_r8":
                attention_r8(q[:, :, s:], kp, vp, k[:, :, :s], v[:, :, :s], k_far, v_far, self.grid, out=out[:, :, s:])
            else:
                attention_multislot(q[:, :, s:], kp, vp, k[:, :, :s], v[:, :, :s], k_far, v_far, self.grid,
                                    samples_per_cell=m, far_weight=self.r, out=out[:, :, s:])
        return run

    # ------------------------------------------------------------------ path selection
    def _select(self, q, k, v, key):
        """Time every applicable fast path (CUDA-graph replay, median of 10 calls after 3 warm-up replays) on this input.
        A path whose output differs from ``tma_multislot`` by more than 5 % (relative L2) is excluded as broken."""
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("MEROS: run the model once eagerly with this input shape before CUDA-graph capture")
        table, first = {}, None
        for path in candidate_paths(q, self.r, self.special):
            try:
                for _ in range(3):                              # builds, compiles and autotunes eagerly
                    out = self._fast(path, q, k, v)
                torch.cuda.synchronize()
                result = out.float()
                entry = {}
                if first is None:
                    first = (path, result.clone())
                else:
                    diff = ((result - first[1]).norm() / first[1].norm()).item()
                    entry["rel_diff_vs_" + first[0]] = diff
                    if not torch.isfinite(result).all() or diff > 0.05:
                        table[path] = dict(entry, status="excluded: output differs from the other paths")
                        continue
                entry["median_ms"] = _graph_median_ms(lambda: self._fast(path, q, k, v))
                table[path] = entry
            except torch.cuda.OutOfMemoryError as e:
                table[path] = dict(status="oom", error=str(e)[:200])
            except Exception as e:                              # path not available for this shape / device
                table[path] = dict(status="unavailable", error=repr(e)[:200])
            torch.cuda.empty_cache()
        ok = {p: e["median_ms"] for p, e in table.items() if "median_ms" in e}
        _REPORTS[key] = table
        best = min(ok, key=ok.get) if ok else "generic"
        self._release_losers(best, q, k, v)
        return best

    def _release_losers(self, best, q, k, v):
        """Free what the paths that were not chosen allocated during selection (packed Blackwell buffers, runners)."""
        for rk in [rk for rk in self._runners if isinstance(rk[0], str) and rk[0] in FAST_PATHS and rk[0] != best]:
            del self._runners[rk]
        if q.is_cuda and torch.cuda.get_device_capability(q.device)[0] == 10:
            from .kernels.sm100 import Sm100Buffers
            for tile in (128, 64):
                if best != f"sm100_{tile}":
                    Sm100Buffers.discard(q, k, v, self.grid, self.r, self.special, tile)
        torch.cuda.empty_cache()


def _graph_median_ms(fn, warm: int = 3, n: int = 10) -> float:
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    for _ in range(warm):
        graph.replay()
    times = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    del graph
    return statistics.median(times)


def path_selection_report() -> dict:
    """Timing tables of every automatic path selection made in this process (shape key -> {path: result})."""
    return {str(k): v for k, v in _REPORTS.items()}


def chosen_paths() -> dict:
    return {str(k): v for k, v in _CHOICE.items()}


def reset() -> None:
    """Forget path choices and free the shared Blackwell buffers (e.g. before switching models)."""
    _CHOICE.clear()
    _REPORTS.clear()
    try:
        from .kernels.sm100 import Sm100Buffers
        Sm100Buffers.clear()
    except Exception:
        pass


def meros_attention(q: Tensor, k: Tensor, v: Tensor, *, grid, num_special: int, layer: int = 0, r: int = 8,
                    seed: int = 17, path: str = "auto", scale: Optional[float] = None) -> Tensor:
    """Functional MEROS attention (builds or reuses a cached :class:`MerosOp` for (grid, num_special, layer, r, seed, path))."""
    key = (tuple(map(int, grid)), num_special, layer, r, seed, path)
    op = _FUNCTIONAL.get(key)
    if op is None:
        op = _FUNCTIONAL[key] = MerosOp(grid, num_special, layer, r, seed, path)
    return op(q, k, v, scale=scale)


_FUNCTIONAL: dict = {}

__all__ = ["MerosOp", "meros_attention", "candidate_paths", "path_selection_report", "chosen_paths", "reset",
           "FAST_PATHS", "ALL_PATHS"]
