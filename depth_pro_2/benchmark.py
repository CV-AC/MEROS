"""Per-frame latency of Depth Pro 2 with FlashAttention-2 and with MEROS (the speed numbers of depth_pro_2/README.md).

    python depth_pro_2/benchmark.py                                   # H+, 4096x2304, streaming window 16
    python depth_pro_2/benchmark.py --model l --size 2304 4096 --window 16 --video clip.mp4 --output bench.json

Each method runs the official unbuffered stream on one frame: 2 * window + 2 warm-up steps (the cache is full and every
kernel is compiled and selected), then 15 timed steps with CUDA events. The time of a step covers the GPU pre-processing
of a uint8 frame and the whole model (encoder, decoder, head); video decoding is not included. Batch 1, BF16.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NAMES, DepthPro2Video, gpu_facts, load_model, read_video, steady_state_latency  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="h", choices=list(NAMES), help="Depth Pro 2 size (default: h = H+)")
    ap.add_argument("--size", type=int, nargs=2, default=(2304, 4096), metavar=("H", "W"),
                    help="frame size, multiples of 256 (default: 2304 4096)")
    ap.add_argument("--window", type=int, default=16, help="frames in the key-value cache (default 16)")
    ap.add_argument("--r", type=int, default=8, choices=(2, 4, 8), help="MEROS budget (default 8)")
    ap.add_argument("--methods", nargs="+", default=["fa2", "meros"], choices=["fa2", "meros"])
    ap.add_argument("--video", default=None, help="time on the first frame of this video (default: a synthetic frame)")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--output", default=None, help="write the results to this JSON file")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False

    h, w = a.size
    if a.video:
        frame = torch.from_numpy(next(read_video(a.video, a.size, max_frames=1)).copy()).cuda()
    else:                                                      # a smooth colour image: the timing does not depend on it
        yy, xx = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
        frame = (torch.stack([yy, xx, 1 - yy * xx], -1) * 255).to(torch.uint8).cuda()

    model = load_model(a.model)
    results = dict(model=NAMES[a.model], size=[h, w], window=a.window, r=a.r, dtype="bf16", batch=1, **gpu_facts(),
                   methods={})
    print(f"{NAMES[a.model]}  {w}x{h}  window {a.window}  {results['gpu']}  BF16  batch 1", flush=True)
    for method in a.methods:
        runner = DepthPro2Video(model, method, window=a.window, r=a.r)
        rec = steady_state_latency(runner, frame, iters=a.iters)
        rec["kernel_paths"] = runner.kernel_paths()
        results["methods"][method] = rec
        runner.close()
        print(f"  {runner.label:18s} {rec['median_ms']:9.1f} ms/frame  {1000 / rec['median_ms']:6.2f} FPS  "
              f"peak {rec['peak_gb']:5.1f} GB  {', '.join(rec['kernel_paths'])}", flush=True)
    if {"fa2", "meros"} <= set(results["methods"]):
        speedup = results["methods"]["fa2"]["median_ms"] / results["methods"]["meros"]["median_ms"]
        results["speedup"] = speedup
        print(f"  speed-up of MEROS over FlashAttention-2: {speedup:.2f}x", flush=True)
    if a.output:
        Path(a.output).write_text(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
