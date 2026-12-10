"""Depth video with Depth Pro 2 and MEROS (or FlashAttention-2): colour depth MP4 and per-frame speed.

    python depth_pro_2/run_video.py --video clip.mp4 --output out/                      # MEROS, H+, 4096x2304
    python depth_pro_2/run_video.py --video clip.mp4 --output out/ --method fa2         # the exact baseline
    python depth_pro_2/run_video.py --video clip.mp4 --output out/ --model s --size 1024 1792 --save-inverse-depth

Frames are centre-cropped to the aspect ratio of --size and resized (ffmpeg, Lanczos), then go through the official
unbuffered stream (each frame attends to the cached keys of the frames before it, --window frames in all). Writes
<name>_<method>_depth.mp4 (colours log-spaced over the clip, near = red, far = blue), <name>_<method>.json (per-frame
times, steady-state latency, kernel paths) and, with --save-inverse-depth, <name>_<method>_inverse_depth.npy (float16
[frames, H, W] at the output width; inverse depth normalised by the focal length, as Depth Pro 2 outputs it).
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (NAMES, DepthPro2Video, VideoWriter, colour_map, colourize, display_range, gpu_facts,  # noqa: E402
                    load_model, probe, read_video, resize, steady_state_latency)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--output", required=True, help="output folder")
    ap.add_argument("--method", default="meros", choices=["meros", "fa2"])
    ap.add_argument("--model", default="h", choices=list(NAMES), help="Depth Pro 2 size (default: h = H+)")
    ap.add_argument("--size", type=int, nargs=2, default=(2304, 4096), metavar=("H", "W"),
                    help="model input size, multiples of 256 (default: 2304 4096)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in the video (s)")
    ap.add_argument("--duration", type=float, default=None, help="length to process (s; default: to the end)")
    ap.add_argument("--window", type=int, default=16, help="frames in the key-value cache (default 16)")
    ap.add_argument("--r", type=int, default=8, choices=(2, 4, 8), help="MEROS budget (default 8)")
    ap.add_argument("--width", type=int, default=1920, help="width of the output video (default 1920)")
    ap.add_argument("--save-inverse-depth", action="store_true")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False

    out_dir = Path(a.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{Path(a.video).stem}_{a.method}"
    fps = probe(a.video)["fps"]
    h, w = a.size
    disp = (round(a.width * h / w / 2) * 2, a.width)

    model = load_model(a.model)
    runner = DepthPro2Video(model, a.method, window=a.window, r=a.r)
    frames = read_video(a.video, a.size, a.start, a.duration)
    first = next(frames)
    latency = steady_state_latency(runner, torch.from_numpy(first.copy()).cuda())
    print(f"{NAMES[a.model]} + {runner.label}  {w}x{h}  window {a.window}  {torch.cuda.get_device_name()}: "
          f"{latency['median_ms']:.1f} ms per frame ({1000 / latency['median_ms']:.2f} FPS)", flush=True)

    depth, times = [], []
    for i, f in enumerate(itertools.chain([first], frames)):
        frame = torch.from_numpy(f.copy()).cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inv = runner.step(frame)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        depth.append(resize(inv, disp).half().cpu())
        print(f"\r  frame {i + 1}: {times[-1]:.0f} ms", end="", flush=True)
    print(flush=True)
    paths = runner.kernel_paths()
    runner.close()

    lo, hi = display_range([d.float()[::4, ::4] for d in depth])
    lut = colour_map()
    writer = VideoWriter(out_dir / f"{stem}_depth.mp4", disp, fps)
    for d in depth:
        writer.write(colourize(d, lo, hi, lut))
    writer.close()
    if a.save_inverse_depth:
        np.save(out_dir / f"{stem}_inverse_depth.npy", torch.stack(depth).numpy())
    info = dict(model=NAMES[a.model], method=runner.label, size=[h, w], window=a.window, video=Path(a.video).name,
                start=a.start, frames=len(depth), **gpu_facts(), kernel_paths=paths, latency=latency,
                run_ms=[round(t, 1) for t in times])
    (out_dir / f"{stem}.json").write_text(json.dumps(info, indent=1))
    print(f"{len(depth)} frames, median {np.median(times[a.window:] or times):.1f} ms per frame in the run "
          f"-> {out_dir / (stem + '_depth.mp4')}", flush=True)


if __name__ == "__main__":
    main()
