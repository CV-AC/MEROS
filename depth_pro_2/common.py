"""Shared pieces of the Depth Pro 2 scripts: the model, video input and output, the per-frame step, timing, colours."""
from __future__ import annotations

import dataclasses
import json
import subprocess

import numpy as np
import torch

import meros

MODELS = {"s": "depthpro2-s", "b": "depthpro2-b", "l": "depthpro2-l", "h": "depthpro2-h"}
NAMES = {"s": "Depth Pro 2-S", "b": "Depth Pro 2-B", "l": "Depth Pro 2-L", "h": "Depth Pro 2-H+"}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


# ----------------------------------------------------------------------------------------------- model
def load_model(size: str = "h", device: str = "cuda") -> torch.nn.Module:
    """Official Depth Pro 2 at BF16 (encoder and decoder under BF16 autocast, head in FP32), without the focal-length
    estimator: the scripts work with inverse depth. The official checkpoint is downloaded once (torch.hub cache)."""
    from depth_pro_2 import PRESETS, create_model_and_transforms
    config = dataclasses.replace(PRESETS[MODELS[size]], fov_checkpoint_uri=None)
    model, _ = create_model_and_transforms(config, device=device, precision=torch.bfloat16)
    return model.eval().requires_grad_(False)


class DepthPro2Video:
    """Depth Pro 2 on a video, one frame per call, as the official unbuffered stream: each frame also attends to the
    cached keys of the frames before it, ``window`` frames in all (``window=1``: every frame alone).

    ``method="fa2"``: the official model, PyTorch SDPA restricted to its FlashAttention-2 backend.
    ``method="meros"``: the same model with MEROS in every encoder block, cross-frame blocks included.
    """

    def __init__(self, model: torch.nn.Module, method: str, window: int = 16, r: int = 8):
        if method not in ("fa2", "meros"):
            raise ValueError("method must be 'fa2' or 'meros'")
        self.model, self.method, self.window, self.r = model, method, int(window), int(r)
        self.handle = meros.apply_meros(model, r=r) if method == "meros" else None
        device = next(model.parameters()).device
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
        self.reset()

    @property
    def label(self) -> str:
        return f"MEROS r={self.r}" if self.method == "meros" else "FlashAttention-2"

    def reset(self) -> None:
        """Start a new video (empty key-value cache)."""
        from depth_pro_2.network.encoder import KVCache
        self.cache = KVCache(self.window) if self.window > 1 else None

    @torch.no_grad()
    def step(self, frame: torch.Tensor) -> torch.Tensor:
        """One uint8 frame [H, W, 3] on the GPU -> inverse depth [H, W] (float32, normalised by the focal length)."""
        x = frame.permute(2, 0, 1).contiguous().to(torch.float32).div_(255.0)[None]    # as the official transform
        x = x.sub_(self.mean).div_(self.std)
        if self.method == "meros":
            return self.model.predict_inverse_depth(x, self.cache)[0]
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            return self.model.predict_inverse_depth(x, self.cache)[0]

    def kernel_paths(self) -> list:
        return self.handle.last_paths() if self.handle is not None else []

    def close(self) -> None:
        """Remove MEROS from the model (it can then run as the FA2 baseline again)."""
        if self.handle is not None:
            self.handle.remove()
            meros.reset()
            self.handle = None
        self.cache = None
        torch.cuda.empty_cache()


def measure(step, warmup: int, iters: int = 15) -> dict:
    """Latency of ``step()`` from CUDA events, synchronised around every call: median, 10th and 90th percentile."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        step()
    times = []
    for _ in range(iters):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start.record()
        step()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    p10, median, p90 = np.percentile(times, [10, 50, 90])
    return dict(median_ms=float(median), p10_ms=float(p10), p90_ms=float(p90), samples_ms=[round(t, 3) for t in times],
                warmup=warmup, iters=iters, peak_gb=torch.cuda.max_memory_allocated() / 2 ** 30)


def steady_state_latency(runner: DepthPro2Video, frame: torch.Tensor, iters: int = 15) -> dict:
    """Per-frame latency with a full cache and every kernel compiled: 2 * window + 2 warm-up steps on one frame, then
    ``iters`` timed steps (GPU pre-processing of the uint8 frame + the whole model)."""
    runner.reset()
    result = measure(lambda: runner.step(frame), warmup=2 * runner.window + 2, iters=iters)
    runner.reset()
    return result


def gpu_facts() -> dict:
    return dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, meros_version=meros.__version__)


# ----------------------------------------------------------------------------------------------- video
def probe(path: str) -> dict:
    """Width, height and frame rate of the first video stream (ffprobe)."""
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,avg_frame_rate,r_frame_rate", "-of", "json", str(path)],
                         check=True, capture_output=True, text=True).stdout
    s = json.loads(out)["streams"][0]
    num, den = (s.get("avg_frame_rate") or s["r_frame_rate"]).split("/")
    return dict(width=int(s["width"]), height=int(s["height"]), fps=float(num) / float(den))


def read_video(path: str, size, start: float = 0.0, duration: float | None = None, max_frames: int | None = None):
    """Yield the frames of a video as uint8 [H, W, 3] arrays at ``size = (H, W)``: centre-cropped to that aspect ratio,
    then Lanczos-resized by ffmpeg (how the frames of the paper's videos were made, e.g. 3840x2160 -> 4096x2304)."""
    h, w = size
    vf = f"crop='min(iw,ih*{w}/{h})':'min(ih,iw*{h}/{w})',scale={w}:{h}:flags=lanczos+accurate_rnd+full_chroma_int"
    cmd = ["ffmpeg", "-v", "error", "-nostdin"] + (["-ss", f"{start:.3f}"] if start else []) + ["-i", str(path)]
    cmd += (["-t", f"{duration:.3f}"] if duration else []) + (["-frames:v", str(max_frames)] if max_frames else [])
    cmd += ["-vf", vf, "-an", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    nbytes = h * w * 3
    try:
        while True:
            buf = proc.stdout.read(nbytes)
            if len(buf) < nbytes:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        proc.wait()


class VideoWriter:
    """RGB frames -> H.264 MP4 through ffmpeg."""

    def __init__(self, path: str, size, fps: float, crf: int = 18):
        h, w = size
        self.proc = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", f"{fps:.6f}", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        self.proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())

    def close(self) -> None:
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError("ffmpeg failed to write the video")


# ----------------------------------------------------------------------------------------------- colours
def display_range(inverse_depths) -> tuple:
    """Colour range of a clip, (lo, hi) in inverse depth: from the 2nd percentile of the near pixels to the 99.8th
    percentile, with a 12 % margin. Pixels with inverse depth below hi / 1000 (sky, infinitely far) are left out."""
    v = torch.cat([torch.as_tensor(x).flatten().float() for x in inverse_depths]).clamp_min(1e-6)
    if v.numel() > 4_000_000:
        v = v[:: v.numel() // 4_000_000 + 1]
    hi = float(torch.quantile(v, 0.998))
    lo = max(float(torch.quantile(v[v > hi / 1000], 0.02)), hi / 300)
    return lo / 1.12, hi * 1.12


def colour_map(name: str = "Spectral_r", levels: int = 2048) -> torch.Tensor:
    import matplotlib
    return torch.from_numpy(matplotlib.colormaps[name](np.linspace(0, 1, levels))[:, :3].astype(np.float32))


def colourize(inverse_depth: torch.Tensor, lo: float, hi: float, lut: torch.Tensor) -> np.ndarray:
    """Inverse depth [h, w] -> uint8 RGB, log-spaced between lo (far, blue) and hi (near, red)."""
    t = (torch.log(inverse_depth.float().clamp_min(lo * 0.5)) - np.log(lo)) / (np.log(hi) - np.log(lo))
    index = (t.clamp(0, 1) * (lut.shape[0] - 1)).long().to(lut.device)
    return (lut[index] * 255).round().to(torch.uint8).cpu().numpy()


def resize(inverse_depth: torch.Tensor, size) -> torch.Tensor:
    return torch.nn.functional.interpolate(inverse_depth[None, None].float(), size=tuple(size), mode="bilinear",
                                           align_corners=False)[0, 0]
