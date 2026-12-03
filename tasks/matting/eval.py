"""Evaluate native-resolution image matting with ViTMatte-B: exact attention vs MEROS (PPM-100, AIM-500, Transparent-460).

    python tasks/matting/eval.py --data /path/PPM-100 --r 2 4 8 --out ppm100.json
    python tasks/matting/eval.py --data /path/AIM-500 --r 2 4 8 --out aim500.json

Protocol (matching Table 5 and Appendix Section 4.4 of the paper):
* Official ``VitMatteForImageMatting`` (FP32 weights under BF16 autocast, ``inference_mode``) and
  ``VitMatteImageProcessor`` with ``size_divisor=256`` (16 x 16-patch windows); alpha cropped back to native size.
* Only the four global attention blocks (2, 5, 8, 11) are replaced; window blocks, detail branch and decoder are untouched.
* ``exact`` uses query-chunked exact SDPA (mathematically identical to the original model without OOMing on 4K+ images).
* Metrics (SAD, MSE in 10^-3, Grad, Conn) are computed inside the trimap unknown region (``trimap == 128``).
* Latency per image: 1 warm-up call followed by 3 CUDA-event timed calls (median); peak reserved memory in GB.
"""
from __future__ import annotations

import argparse
import contextlib
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import VitMatteForImageMatting, VitMatteImageProcessor

import meros
from infer import load_trimap, predict_alpha, time_ms
from meros.integrations.vitdet import apply_exact_chunked_vitdet
from metrics import all_metrics

Image.MAX_IMAGE_PIXELS = None
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _find_dir(root: Path, candidates: tuple[str, ...]) -> Path:
    for name in candidates:
        p = root / name
        if p.is_dir():
            return p
    raise FileNotFoundError(f"none of {candidates} found under {root}")


def list_triplets(root: str | Path, image_dir: str | None = None, alpha_dir: str | None = None,
                  trimap_dir: str | None = None) -> list[tuple[str, Path, Path, Path]]:
    """Discover ``(id, image, alpha, trimap)`` triplets matched by file stem."""
    root = Path(root)
    im_d = root / image_dir if image_dir else _find_dir(root, ("image", "original", "merged", "images"))
    al_d = root / alpha_dir if alpha_dir else _find_dir(root, ("alpha", "matte", "mask", "alphas"))
    tr_d = root / trimap_dir if trimap_dir else _find_dir(root, ("trimap", "trimaps"))

    alphas = {p.stem: p for p in al_d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS}
    trimaps = {p.stem: p for p in tr_d.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS}
    items = []
    for p in sorted(im_d.iterdir()):
        if p.is_file() and p.suffix.lower() in IMG_EXTS and p.stem in alphas and p.stem in trimaps:
            items.append((p.stem, p, alphas[p.stem], trimaps[p.stem]))
    if not items:
        raise SystemExit(f"no matched (image, alpha, trimap) triplets found under {root}")
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="dataset directory containing image/, alpha/ and trimap/ folders")
    ap.add_argument("--image-dir", default=None)
    ap.add_argument("--alpha-dir", default=None)
    ap.add_argument("--trimap-dir", default=None)
    ap.add_argument("--model", default="hustvl/vitmatte-base-composition-1k")
    ap.add_argument("--r", type=int, nargs="+", default=[2, 4, 8], choices=[2, 4, 8])
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--include-orig", action="store_true", help="also test unmodified original ViTMatte (may OOM on 4K+)")
    ap.add_argument("--no-conn", action="store_true", help="skip the connectivity metric (faster evaluation)")
    ap.add_argument("--reps", type=int, default=3, help="timed calls per image")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N images")
    ap.add_argument("--save-dir", default=None, help="optional directory to save 16-bit predicted alpha PNGs")
    ap.add_argument("--out", default=None, help="optional JSON summary output")
    a = ap.parse_args()

    items = list_triplets(a.data, a.image_dir, a.alpha_dir, a.trimap_dir)
    if a.limit:
        items = items[:a.limit]
    model = VitMatteForImageMatting.from_pretrained(a.model).cuda().eval()
    processor = VitMatteImageProcessor.from_pretrained(a.model)

    methods = (["exact_orig"] if a.include_orig else []) + ["exact"] + [f"meros_r{r}" for r in a.r]
    records: dict[str, list[dict]] = {m: [] for m in methods}

    for idx, (stem, img_p, alpha_p, tri_p) in enumerate(items, 1):
        img = Image.open(img_p).convert("RGB")
        gt = np.array(Image.open(alpha_p).convert("L"), dtype=np.float64)
        tri = load_trimap(tri_p)
        for m in methods:
            if m == "exact_orig":
                ctx = contextlib.nullcontext()
            elif m == "exact":
                ctx = apply_exact_chunked_vitdet(model)
            else:
                ctx = meros.apply_meros(model, r=int(m.split("_r")[1]), seed=a.seed)
            try:
                with ctx:
                    torch.cuda.reset_peak_memory_stats()
                    alpha = predict_alpha(model, processor, img, tri)
                    torch.cuda.synchronize()
                    ms = time_ms(lambda: predict_alpha(model, processor, img, tri), reps=a.reps)
                    peak_gb = torch.cuda.max_memory_reserved() / (1024 ** 3)
                pred = alpha.clamp(0.0, 1.0).cpu().numpy() * 255.0
                pred[tri == 0] = 0.0
                pred[tri == 255] = 255.0
                row = dict(id=stem, H=tri.shape[0], W=tri.shape[1], status="ok",
                           latency_ms=ms, peak_gb=peak_gb, **all_metrics(pred, gt, tri, with_conn=not a.no_conn))
                if a.save_dir:
                    out_dir = Path(a.save_dir) / m
                    out_dir.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(np.round(pred / 255.0 * 65535.0).astype(np.uint16)).save(out_dir / f"{stem}.png")
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                row = dict(id=stem, H=tri.shape[0], W=tri.shape[1], status="oom")
            records[m].append(row)
        if idx % 10 == 0 or idx == len(items):
            print(f"  {idx}/{len(items)} images done", flush=True)

    exact_ok = [r for r in records["exact"] if r["status"] == "ok"]
    t_exact_total = sum(r["latency_ms"] for r in exact_ok)

    print(f"\nViTMatte on {Path(a.data).name} ({len(items)} images)")
    hdr = f"{'method':<12} {'SAD':>7} {'MSE(e-3)':>9} {'Grad':>7}" + ("" if a.no_conn else f" {'Conn':>7}") + f" {'ms':>8} {'speed':>7} {'peak GB':>8}"
    print(hdr)
    summary = {}
    for m in methods:
        ok = [r for r in records[m] if r["status"] == "ok"]
        oom = len(records[m]) - len(ok)
        if oom:
            print(f"{m:<12} OOM on {oom}/{len(records[m])} images")
            summary[m] = dict(oom=oom, total=len(records[m]))
            continue
        mean_sad = float(np.mean([r["SAD"] for r in ok]))
        mean_mse = float(np.mean([r["MSE"] for r in ok])) * 1000.0
        mean_grad = float(np.mean([r["Grad"] for r in ok]))
        mean_ms = float(np.mean([r["latency_ms"] for r in ok]))
        speed = t_exact_total / sum(r["latency_ms"] for r in ok)
        max_gb = float(max(r["peak_gb"] for r in ok))
        entry = dict(SAD=mean_sad, MSE_1e3=mean_mse, Grad=mean_grad, mean_ms=mean_ms, speed=speed, peak_gb=max_gb)
        conn_str = ""
        if not a.no_conn:
            mean_conn = float(np.mean([r["Conn"] for r in ok]))
            entry["Conn"] = mean_conn
            conn_str = f" {mean_conn:7.1f}"
        summary[m] = entry
        print(f"{m:<12} {mean_sad:7.1f} {mean_mse:9.2f} {mean_grad:7.1f}{conn_str} {mean_ms:8.1f} {speed:6.2f}x {max_gb:8.1f}")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(summary=summary, per_image=records), indent=1))


if __name__ == "__main__":
    main()
