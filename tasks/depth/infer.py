"""Monocular depth at native resolution with exact attention and MEROS (Depth Anything V2 or MoGe, official code).

    python tasks/depth/infer.py --model dav2 --repo /path/Depth-Anything-V2 \
        --weights /path/depth_anything_v2_vitl.pth --image photo.jpg --r 8
    python tasks/depth/infer.py --model moge --repo /path/MoGe --weights Ruicheng/moge-3-vitg --image photo.jpg --r 8

Precision matches the paper:
* **Depth Anything V2**: ViT encoder runs under BF16 autocast (exact attention via SDPA to avoid OOM on large inputs);
  DPT head runs in FP32.
* **MoGe-3**: ViT encoder runs in BF16 (``enable_mixed_precision(torch.bfloat16)``), neck and heads in FP32, with
  ``refine_steps=3`` and strip-wise evaluation of large replicate-padded 3x3 convolutions so 6K inputs stay within
  PyTorch's 32-bit index limit.

Encoder timing wraps the encoder call inside the full forward with CUDA events (1 warm-up + 3 timed calls, median),
using a single-entry CUDA graph for MEROS.
"""
from __future__ import annotations

import argparse
import statistics
import sys
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import meros
from meros.integrations.dinov2 import moge_num_tokens

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DAV2 = {
    "vits": dict(features=64, out_channels=[48, 96, 192, 384]),
    "vitb": dict(features=128, out_channels=[96, 192, 384, 768]),
    "vitl": dict(features=256, out_channels=[256, 512, 1024, 1024]),
    "vitg": dict(features=384, out_channels=[1536] * 4),
}
_INT32 = 2 ** 31 - 1


def _strip_replicate_conv(conv: torch.nn.Conv2d) -> None:
    """Evaluate 3x3 stride-1 replicate-padded Conv2d in row strips when the padded tensor exceeds 2^30 elements."""
    original = conv.forward

    def forward(x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if b * c * (h + 2) * (w + 2) <= _INT32 // 2:
            return original(x)
        rows = max(1, (_INT32 // 4) // (b * c * (w + 2)))
        parts = []
        for h0 in range(0, h, rows):
            h1 = min(h, h0 + rows)
            chunk = x[:, :, max(h0 - 1, 0):min(h1 + 1, h)].contiguous()
            chunk = F.pad(chunk, (1, 1, 1 if h0 == 0 else 0, 1 if h1 == h else 0), mode="replicate")
            parts.append(F.conv2d(chunk, conv.weight, conv.bias, stride=1, padding=0))
        return torch.cat(parts, dim=2)

    conv.forward = forward


def patch_large_convs(model: torch.nn.Module) -> int:
    """Patch replicate-padded 3x3 Conv2d layers so 6K feature maps do not hit PyTorch's 32-bit F.pad limit."""
    n = 0
    for m in model.modules():
        if (isinstance(m, torch.nn.Conv2d) and m.padding_mode == "replicate" and m.kernel_size == (3, 3)
                and m.stride == (1, 1) and m.padding == (1, 1) and m.dilation == (1, 1) and m.groups == 1):
            _strip_replicate_conv(m)
            n += 1
    return n


def _sdpa_attention(self, x, attn_bias=None):
    b, n, c = x.shape
    q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4).unbind(0)
    x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
    return self.proj_drop(self.proj(x))


def use_sdpa(vit: torch.nn.Module) -> None:
    """Replace explicit ``q @ k^T`` attention in Depth Anything V2 with mathematically equivalent PyTorch SDPA."""
    for module in vit.modules():
        if hasattr(module, "qkv") and hasattr(module, "num_heads"):
            module.forward = types.MethodType(_sdpa_attention, module)


class EncoderTimer:
    """Wraps the ViT encoder callable to record CUDA-event time inside a full model forward."""

    def __init__(self, fn):
        self.fn, self.events, self.on = fn, [], False

    def __call__(self, *args, **kwargs):
        if not self.on:
            return self.fn(*args, **kwargs)
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        out = self.fn(*args, **kwargs)
        e.record()
        self.events.append((s, e))
        return out

    def take(self) -> float:
        torch.cuda.synchronize()
        ms = sum(s.elapsed_time(e) for s, e in self.events)
        self.events = []
        return ms


class GraphedCall:
    """Single-entry CUDA-graph cache for the ViT encoder call (drops the previous graph when input shape changes)."""

    def __init__(self, fn):
        self.fn = fn
        self.graphs: dict = {}

    @staticmethod
    def _key(args, kwargs):
        def k(a):
            return ("T", tuple(a.shape), str(a.dtype)) if torch.is_tensor(a) else ("V", repr(a))
        return tuple(k(a) for a in args) + tuple((n, k(v)) for n, v in sorted(kwargs.items()))

    def __call__(self, *args, **kwargs):
        key = self._key(args, kwargs)
        if key not in self.graphs:
            self.graphs.clear()
            torch.cuda.synchronize()
            s_args = [a.clone() if torch.is_tensor(a) else a for a in args]
            s_kw = {n: (v.clone() if torch.is_tensor(v) else v) for n, v in kwargs.items()}
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self.fn(*s_args, **s_kw)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                s_out = self.fn(*s_args, **s_kw)
            torch.cuda.synchronize()
            self.graphs[key] = (graph, s_args, s_kw, s_out)
        graph, s_args, s_kw, s_out = self.graphs[key]
        for dst, src in zip(s_args, args):
            if torch.is_tensor(src):
                dst.copy_(src)
        for n, v in kwargs.items():
            if torch.is_tensor(v):
                s_kw[n].copy_(v)
        graph.replay()
        return s_out


def encoder_handle(model, kind: str):
    """Returns ``(object, attr_name)`` of the ViT encoder callable invoked inside ``run(x)``."""
    if kind == "dav2":
        return model.pretrained, "get_intermediate_layers"
    return model.encoder, "forward"


def add_model_args(ap) -> None:
    ap.add_argument("--model", choices=["dav2", "moge"], required=True)
    ap.add_argument("--repo", help="local clone of Depth-Anything-V2 or MoGe (if not installed)")
    ap.add_argument("--weights", required=True, help="DAv2 .pth file, or MoGe checkpoint path / Hugging Face repo")
    ap.add_argument("--encoder", default="vitl", choices=sorted(DAV2), help="Depth Anything V2 encoder size")
    ap.add_argument("--moge-version", default="v3", choices=["v1", "v2", "v3"])
    ap.add_argument("--warmup", type=int, default=1, help="warm-up calls per image")
    ap.add_argument("--reps", type=int, default=3, help="timed calls per image (median is reported)")


def load(a, apply_mask: bool = True):
    """Load Depth Anything V2 or MoGe with the exact precision recipe of the paper.

    Returns ``(model, run)`` where ``run(x)`` maps RGB ``[1, 3, H, W]`` in ``[0, 1]`` (sides multiples of 224 px) to
    a ``[H, W]`` depth or relative inverse-depth tensor in FP32.
    """
    if a.repo:
        sys.path.insert(0, str(Path(a.repo).resolve()))
    if a.model == "dav2":
        from depth_anything_v2.dpt import DepthAnythingV2
        model = DepthAnythingV2(encoder=a.encoder, **DAV2[a.encoder])
        model.load_state_dict(torch.load(a.weights, map_location="cpu"))
        model = model.cuda().eval().requires_grad_(False)
        use_sdpa(model.pretrained)
        orig_enc = model.pretrained.get_intermediate_layers

        def bf16_layers(*args, **kwargs):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = orig_enc(*args, **kwargs)
            return tuple((p.float(), c.float()) if isinstance(p, torch.Tensor) else p for p, c in out)

        model.pretrained.get_intermediate_layers = bf16_layers
        mean, std = MEAN.cuda(), STD.cuda()

        def run(x: torch.Tensor, fov_x: float | None = None) -> torch.Tensor:
            return model((x - mean) / std)[0].float()

        return model, run

    from moge.model import import_model_class_by_version
    model = import_model_class_by_version(a.moge_version).from_pretrained(a.weights).cuda().eval().requires_grad_(False)
    patch_large_convs(model)
    has_bf16 = hasattr(model, "enable_mixed_precision")
    if has_bf16:
        model.enable_mixed_precision(torch.bfloat16)

    def run(x: torch.Tensor, fov_x: float | None = None) -> torch.Tensor:
        kw = dict(num_tokens=moge_num_tokens(x), apply_mask=apply_mask, use_fp16=not has_bf16)
        if fov_x is not None:
            kw["fov_x"] = fov_x
        if a.moge_version == "v3":
            kw["refine_steps"] = 3
        return model.infer(x[0], **kw)["depth"].float()

    return model, run


def load_image(path: str | Path, size: tuple[int, int] | None = None) -> tuple[torch.Tensor, tuple[int, int]]:
    """RGB image as ``[1, 3, H, W]`` in ``[0, 1]`` on GPU, resized (antialiased bilinear) to multiples of 224 px."""
    img = Image.open(path).convert("RGB")
    orig_hw = (img.height, img.width)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None].float().div(255.0).cuda()
    unit = 16 * 14
    h, w = size if size is not None else orig_hw
    th, tw = max(unit, round(h / unit) * unit), max(unit, round(w / unit) * unit)
    if (th, tw) != orig_hw:
        x = F.interpolate(x, (th, tw), mode="bilinear", align_corners=False, antialias=True).clamp(0.0, 1.0)
    return x, orig_hw


def time_forward(model, kind: str, call_fn, *, graph: bool = False, warmup: int = 1, reps: int = 3) -> tuple[torch.Tensor, float, float]:
    """Run ``call_fn()`` with warm-up and CUDA-event timing of both encoder and end-to-end forward.

    Returns ``(output, encoder_ms_median, e2e_ms_median)``.
    """
    obj, attr = encoder_handle(model, kind)
    orig = getattr(obj, attr)
    wrapped = GraphedCall(orig) if graph else orig
    timer = EncoderTimer(wrapped)
    setattr(obj, attr, timer)
    try:
        out = None
        for _ in range(max(1, warmup)):
            out = call_fn()
            timer.take()
        torch.cuda.synchronize()
        enc_times, e2e_times = [], []
        timer.on = True
        for _ in range(reps):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            out = call_fn()
            e.record()
            torch.cuda.synchronize()
            e2e_times.append(s.elapsed_time(e))
            enc_times.append(timer.take())
        timer.on = False
    finally:
        setattr(obj, attr, orig)
    return out, statistics.median(enc_times), statistics.median(e2e_times)


def to_gray(d: torch.Tensor) -> torch.Tensor:
    d = d.nan_to_num(0.0, 0.0, 0.0)
    v = d[d > 0].flatten()
    v = v[::max(1, v.numel() // 1_000_000)] if v.numel() else d.flatten()
    lo, hi = v.quantile(0.02), v.quantile(0.98)
    return ((d - lo) / (hi - lo + 1e-6)).clamp(0.0, 1.0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--image", required=True)
    ap.add_argument("--long-side", type=int, default=None, help="resize the long side first (default: native size)")
    ap.add_argument("--r", type=int, default=8, choices=[2, 4, 8])
    a = ap.parse_args()

    with Image.open(a.image) as img:
        width, height = img.size
    size = None
    if a.long_side:
        s = a.long_side / max(width, height)
        size = (round(height * s), round(width * s))
    x, _ = load_image(a.image, size)
    print(f"image {width}x{height} -> {x.shape[-1]}x{x.shape[-2]} px, "
          f"{(x.shape[-2] // 14) * (x.shape[-1] // 14)} encoder tokens")

    torch.backends.cuda.matmul.allow_tf32 = True
    model, run = load(a)
    with torch.inference_mode():
        exact, t_exact, e2e_exact = time_forward(model, a.model, lambda: run(x), graph=False, warmup=a.warmup, reps=a.reps)
        with meros.apply_meros(model, r=a.r) as handle:
            out, t_meros, e2e_meros = time_forward(model, a.model, lambda: run(x), graph=True, warmup=a.warmup, reps=a.reps)
            paths = handle.last_paths()
    valid = torch.isfinite(exact) & torch.isfinite(out)
    rel = ((out - exact).abs()[valid] / exact.abs()[valid].clamp_min(1e-6)).mean().item()
    print(f"encoder: exact {t_exact:.1f} ms | MEROS r={a.r} {t_meros:.1f} ms ({t_exact / t_meros:.2f}x, path {paths})")
    print(f"end-to-end: exact {e2e_exact:.1f} ms | MEROS r={a.r} {e2e_meros:.1f} ms ({e2e_exact / e2e_meros:.2f}x)")
    print(f"mean relative depth difference to exact attention: {100 * rel:.2f}%")

    both = torch.cat([to_gray(exact), to_gray(out)], 1).cpu().numpy()
    path = Path(a.image).with_suffix(f".{a.model}_meros_r{a.r}.png")
    Image.fromarray((both * 255).astype(np.uint8)).save(path)
    print("saved", path, "(left: exact, right: MEROS)")


if __name__ == "__main__":
    main()
