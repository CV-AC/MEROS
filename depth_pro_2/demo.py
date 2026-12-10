"""Side-by-side video: Depth Pro 2 with FlashAttention-2 (top row) and with MEROS (bottom row), each row input | depth.

    python depth_pro_2/demo.py --video clip.mp4 --output demo.mp4                  # H+, 4096x2304, first 8 s
    python depth_pro_2/demo.py --video clip.mp4 --output demo.mp4 --model l --start 2 --duration 5

Both methods run the official unbuffered stream (window 16) on every frame of the clip, so they see the same frames
and the same history. The video then replays the clip on one clock for both rows, slowed down just enough that MEROS
finishes every frame before the next one arrives: the MEROS row updates with every input frame. On that clock,
FlashAttention-2 takes the newest frame whenever it is free and shows its depth one latency later, so its row updates
only every few frames. Latencies are the steady-state medians of depth_pro_2/benchmark.py, measured here first.
Both depth maps share one colour scale (from the FlashAttention-2 output). A JSON file next to the video holds the
numbers: per-method latency, the per-frame times of the run, and the depth difference between the two methods.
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
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (NAMES, DepthPro2Video, VideoWriter, colour_map, colourize, display_range, gpu_facts,  # noqa: E402
                    load_model, probe, read_video, resize, steady_state_latency)

BACKGROUND = (12, 12, 16)


def schedule(n_frames: int, fps: float, latency_s: float, slow: float) -> list:
    """Frames a method shows when the clip plays ``slow`` times slower than real time and the method takes the newest
    frame whenever it is free: [(frame, time shown)] in seconds of the slowed clip."""
    dt, out, t, last = slow / fps, [], 0.0, -1
    while True:
        i = min(int(t / dt + 1e-9), n_frames - 1)
        if i <= last:
            i = last + 1
            if i >= n_frames:
                break
            t = i * dt
        out.append((i, (t + latency_s) / slow))
        last, t = i, t + latency_s
    return out


def run(model, method, path, size, start, duration, window, r, panel, keep_inputs):
    """Every frame through one method. Returns latency, per-frame times, depth at panel size, inputs at panel size."""
    runner = DepthPro2Video(model, method, window=window, r=r)
    frames = read_video(path, size, start, duration)
    first = next(frames)
    latency = steady_state_latency(runner, torch.from_numpy(first.copy()).cuda())
    latency["kernel_paths"] = runner.kernel_paths()
    depth, inputs, times = [], [], []
    for i, f in enumerate(itertools.chain([first], frames)):
        frame = torch.from_numpy(f.copy()).cuda()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        inv = runner.step(frame)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
        depth.append(resize(inv, panel).half().cpu())
        if keep_inputs:
            inputs.append(np.asarray(Image.fromarray(f).resize(panel[::-1], Image.LANCZOS)))
        print(f"\r  {runner.label}: frame {i + 1}, {times[-1]:.0f} ms", end="", flush=True)
    print(flush=True)
    runner.close()
    return latency, times, depth, inputs


def font(size):
    import matplotlib.font_manager as fm
    return ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans")), size)


def text_band(width, height, left, right, size, colour=(235, 235, 240)):
    band = Image.new("RGB", (width, height), BACKGROUND)
    d = ImageDraw.Draw(band)
    f = font(size)
    d.text((16, height // 2), left, font=f, fill=colour, anchor="lm")
    if right:
        d.text((width - 16, height // 2), right, font=f, fill=colour, anchor="rm")
    return np.asarray(band)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--output", required=True, help="output .mp4 (a .json with the numbers is written next to it)")
    ap.add_argument("--model", default="h", choices=list(NAMES), help="Depth Pro 2 size (default: h = H+)")
    ap.add_argument("--size", type=int, nargs=2, default=(2304, 4096), metavar=("H", "W"),
                    help="model input size, multiples of 256 (default: 2304 4096)")
    ap.add_argument("--start", type=float, default=0.0, help="start time in the video (s)")
    ap.add_argument("--duration", type=float, default=8.0, help="length of the clip (s, default 8)")
    ap.add_argument("--window", type=int, default=16, help="frames in the key-value cache (default 16)")
    ap.add_argument("--r", type=int, default=8, choices=(2, 4, 8), help="MEROS budget (default 8)")
    ap.add_argument("--panel-width", type=int, default=1280, help="width of each panel in the output video")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False

    fps = probe(a.video)["fps"]
    h, w = a.size
    panel = (round(a.panel_width * h / w / 2) * 2, a.panel_width)
    model = load_model(a.model)
    print(f"{NAMES[a.model]}  {w}x{h}  window {a.window}  {torch.cuda.get_device_name()}", flush=True)
    res = {m: run(model, m, a.video, a.size, a.start, a.duration, a.window, a.r, panel, keep_inputs=m == "fa2")
           for m in ("fa2", "meros")}
    (lat_e, times_e, depth_e, inputs), (lat_m, times_m, depth_m, _) = res["fa2"], res["meros"]
    n = min(len(depth_e), len(depth_m))
    s_e, s_m = lat_e["median_ms"] / 1000, lat_m["median_ms"] / 1000
    speedup = s_e / s_m
    slow = max(1.0, s_m * fps * 1.03)                          # MEROS finishes each frame before the next one arrives

    # depth difference of MEROS to FlashAttention-2: AbsRel of depth (1 / inverse depth), far pixels (sky) left out
    absrel = []
    for e, m in zip(depth_e[:n], depth_m[:n]):
        e, m = e.float(), m.float()
        far = torch.quantile(e.flatten()[::16], 0.02)
        keep = (e > far) & (m > far)                         # both methods see a finite depth
        absrel.append(float((e[keep] / m[keep] - 1).abs().mean()))

    lo, hi = display_range([d.float()[::4, ::4] for d in depth_e[:n]])
    lut = colour_map()
    shown = schedule(n, fps, s_e, slow)
    ph, pw = panel
    gap, band, foot = 8, 56, 44
    title_e = text_band(2 * pw + gap, band, "FlashAttention-2 (exact attention)",
                        f"{s_e:.2f} s per frame  ·  {1 / s_e:.2f} FPS", 26)
    title_m = text_band(2 * pw + gap, band, f"MEROS r={a.r}",
                        f"{s_m:.2f} s per frame  ·  {1 / s_m:.2f} FPS  ·  {speedup:.1f}x faster", 26, (255, 120, 100))
    footer = text_band(2 * pw + gap, foot,
                       f"{NAMES[a.model]}  ·  {w}x{h} input  ·  {torch.cuda.get_device_name()}  ·  BF16  ·  "
                       f"streaming, window {a.window}",
                       f"played {slow:.1f}x slower than real time, so that MEROS keeps up with every input frame",
                       18, (170, 170, 180))
    waiting = np.asarray(Image.new("RGB", (pw, ph), BACKGROUND))
    height = 2 * (band + ph) + gap + foot
    out = VideoWriter(a.output, (height + height % 2, 2 * pw + gap), fps)
    canvas = np.zeros((height + height % 2, 2 * pw + gap, 3), np.uint8)
    canvas[:] = BACKGROUND
    canvas[:band], canvas[band + ph + gap: 2 * band + ph + gap] = title_e, title_m
    canvas[height - foot:height] = footer
    k = 0
    for i in range(n):
        t = i / fps
        while k + 1 < len(shown) and shown[k + 1][1] <= t:
            k += 1
        fa2 = colourize(depth_e[shown[k][0]], lo, hi, lut) if shown[0][1] <= t else waiting
        y0, y1 = band, 2 * band + ph + gap
        canvas[y0:y0 + ph, :pw] = inputs[i]
        canvas[y0:y0 + ph, pw + gap:] = fa2
        canvas[y1:y1 + ph, :pw] = inputs[i]
        canvas[y1:y1 + ph, pw + gap:] = colourize(depth_m[i], lo, hi, lut)
        out.write(canvas)
    out.close()

    numbers = dict(model=NAMES[a.model], size=[h, w], window=a.window, r=a.r, video=Path(a.video).name, start=a.start,
                   frames=n, fps=fps, slowdown=slow, **gpu_facts(), speedup=speedup,
                   depth_absrel_meros_vs_fa2=dict(median=float(np.median(absrel)), max=float(np.max(absrel))),
                   fa2=dict(lat_e, run_ms=[round(x, 1) for x in times_e]),
                   meros=dict(lat_m, run_ms=[round(x, 1) for x in times_m]))
    Path(a.output).with_suffix(".json").write_text(json.dumps(numbers, indent=1))
    print(f"FlashAttention-2 {s_e:.2f} s/frame, MEROS {s_m:.2f} s/frame: {speedup:.2f}x faster; "
          f"depth AbsRel of MEROS vs FA2 {np.median(absrel) * 100:.2f} % (median over frames) -> {a.output}",
          flush=True)


if __name__ == "__main__":
    main()
