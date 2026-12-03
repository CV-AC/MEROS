"""Small helpers shared by the MEROS kernels."""
from __future__ import annotations

import importlib
import json
from pathlib import Path

import torch

LOG2E = 1.4426950408889634

_TUNED_EAGERLY: set = set()
_SIDE: dict = {}


def num_sms(device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


def autotune_ok(kernel: str, key: tuple) -> bool:
    """May this launch go through Triton's autotuner?

    Autotuning benchmarks (events + synchronisation), which is illegal while a CUDA graph is being captured. Eager calls tune
    as usual and remember the key; a capturing call uses the autotuned kernel only for a key already tuned eagerly (cache hit,
    no benchmarking) and otherwise a fixed heuristic tile. Warm up every shape eagerly before capturing a graph.
    """
    if not torch.cuda.is_current_stream_capturing():
        _TUNED_EAGERLY.add((kernel, key))
        return True
    return (kernel, key) in _TUNED_EAGERLY


def side_stream(device) -> "torch.cuda.Stream":
    """One side stream per device; the special-token queries run on it concurrently with the patch kernel."""
    key = device.index if device.index is not None else torch.cuda.current_device()
    if key not in _SIDE:
        _SIDE[key] = torch.cuda.Stream(device=device)
    return _SIDE[key]


_RESTORED = False


def restore_tuned_configs(path: str | Path | None = None) -> None:
    """Seed Triton's autotune caches with tuned configurations for the DINOv3 shapes (from H100 / H200 / B300 sweeps).
    Other shapes are autotuned on their first eager call."""
    global _RESTORED
    if _RESTORED and path is None:
        return
    path = Path(path) if path is not None else Path(__file__).with_name("tuned_configs.json")
    for record in json.loads(path.read_text()):
        tuner = getattr(importlib.import_module(record["module"]), record["name"])
        if list(tuner.keys) != record["keys"]:
            raise RuntimeError(f"autotune key schema of {record['module']}.{record['name']} changed")
        for row in record["rows"]:
            candidates = [c for c in tuner.configs if c.kwargs == row["kwargs"] and c.num_warps == row["num_warps"]
                          and c.num_stages == row["num_stages"]]
            if len(candidates) != 1:
                raise RuntimeError("tuned configuration not among the kernel's candidates")
            tuner.cache[tuple(row["key"])] = candidates[0]
    _RESTORED = True
