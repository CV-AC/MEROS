"""Whole-forward CUDA graphs: the way MEROS was timed in the paper.

MEROS replaces each attention call by a few short kernels (pack, special queries on a side stream, the MEROS kernel,
scatter). At small inputs the launch overhead is visible; replaying the whole backbone as one CUDA graph removes it.

    runner = meros.CUDAGraphRunner(lambda: model(x))   # warms up eagerly (path choice, compile, autotune), then captures
    y = runner()                                        # replay; y is a static output tensor, overwritten on every replay

To run a new image of the same shape, copy it into the captured input tensor (``x.copy_(new)``) before ``runner()``.
"""
from __future__ import annotations

from typing import Callable

import torch


class CUDAGraphRunner:
    def __init__(self, fn: Callable[[], object], warmup: int = 3):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(warmup):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = fn()
        torch.cuda.synchronize()

    def __call__(self):
        self.graph.replay()
        return self.output


def capture(fn: Callable[[], object], warmup: int = 3) -> CUDAGraphRunner:
    return CUDAGraphRunner(fn, warmup)


__all__ = ["CUDAGraphRunner", "capture"]
