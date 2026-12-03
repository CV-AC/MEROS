"""Native-resolution image matting with ViTMatte-B and MEROS (single image demo).

    python tasks/matting/infer.py --image photo.jpg --trimap trimap.png --r 8

Replaces only the four global blocks (2, 5, 8, 11) of ViTMatte-B while keeping exact decomposed relative-position
biases in-kernel, runs exact chunked SDPA and MEROS side by side, reports latency and peak memory, and saves the
predicted alpha mattes.
"""
from __future__ import annotations

import argparse
import statistics
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import VitMatteForImageMatting, VitMatteImageProcessor

import meros
from meros.integrations.vitdet import SIZE_DIVISOR, apply_exact_chunked_vitdet

Image.MAX_IMAGE_PIXELS = None


def load_trimap(path: str | Path) -> np.ndarray:
    tri = np.array(Image.open(path).convert("L"))
    return np.where(tri >= 255, 255, np.where(tri <= 0, 0, 128)).astype(np.uint8)


def predict_alpha(model, processor, image: Image.Image, trimap: np.ndarray) -> torch.Tensor:
    inputs = processor(images=image, trimaps=trimap, size_divisor=SIZE_DIVISOR, return_tensors="pt").to("cuda")
    h, w = trimap.shape
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        alpha = model(**inputs).alphas
    return alpha[0, 0, :h, :w].float()


def time_ms(fn, reps: int = 3) -> float:
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--trimap", required=True)
    ap.add_argument("--model", default="hustvl/vitmatte-base-composition-1k")
    ap.add_argument("--r", type=int, default=8, choices=[2, 4, 8])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None, help="output PNG path (default: <image>.vitmatte_meros_r<r>.png)")
    a = ap.parse_args()

    model = VitMatteForImageMatting.from_pretrained(a.model).cuda().eval()
    processor = VitMatteImageProcessor.from_pretrained(a.model)
    image = Image.open(a.image).convert("RGB")
    trimap = load_trimap(a.trimap)

    def run_once(ctx):
        with ctx:
            torch.cuda.reset_peak_memory_stats()
            alpha = predict_alpha(model, processor, image, trimap)
            torch.cuda.synchronize()
            ms = time_ms(lambda: predict_alpha(model, processor, image, trimap), reps=a.reps)
            peak_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
        pred = alpha.clamp(0.0, 1.0).cpu().numpy() * 255.0
        pred[trimap == 0] = 0.0
        pred[trimap == 255] = 255.0
        return pred, ms, peak_gb

    exact, t_exact, mem_exact = run_once(apply_exact_chunked_vitdet(model))
    approx, t_meros, mem_meros = run_once(meros.apply_meros(model, r=a.r, seed=a.seed))
    diff_sad = float(np.sum(np.abs(approx - exact) / 255.0 * (trimap == 128)) / 1000.0)
    print(f"image {image.width}x{image.height} px")
    print(f"exact (chunked): {t_exact:.1f} ms  peak {mem_exact:.2f} GB")
    print(f"MEROS r={a.r}:      {t_meros:.1f} ms ({t_exact / t_meros:.2f}x)  peak {mem_meros:.2f} GB  |SAD vs exact| {diff_sad:.2f}")

    out_path = Path(a.out) if a.out else Path(a.image).with_suffix(f".vitmatte_meros_r{a.r}.png")
    both = np.concatenate([exact, approx], axis=1).round().clip(0, 255).astype(np.uint8)
    Image.fromarray(both).save(out_path)
    print("saved", out_path, "(left: exact, right: MEROS)")


if __name__ == "__main__":
    main()
