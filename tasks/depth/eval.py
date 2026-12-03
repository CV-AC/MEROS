"""Depth accuracy and encoder latency on Middlebury 2014 and ETH3D: exact attention and MEROS at native resolution.

    python tasks/depth/eval.py --model dav2 --repo /path/Depth-Anything-V2 --weights /path/depth_anything_v2_vitl.pth \
        --dataset middlebury --data /path/middlebury2014 --r 2 4 8
    python tasks/depth/eval.py --model moge --repo /path/MoGe --weights Ruicheng/moge-3-vitg \
        --dataset eth3d --data /path/eth3d --limit 10 --r 2 4 8

Each prediction is bilinearly resized to the ground-truth grid and aligned per image (Depth Anything V2: least-squares
affine inverse depth; MoGe: weighted-L1 affine depth on up to 64 x 64 valid anchors). Reported: AbsRel (%), RMSE (m),
delta1 (%) and mean encoder time per image (1 warm-up + 3 timed calls, median per image).
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import meros
from align import align_depth, align_disparity, depth_metrics
from infer import EncoderTimer, GraphedCall, add_model_args, encoder_handle, load, load_image

MIN_DEPTH = 0.01
DATASETS = {
    "middlebury": dict(max_depth=10.0, native_grid=None),
    # Fixed 288 x 448 = 129,024-token grid (4032 x 6272 px) across both ETH3D DSLR sizes (landscape / portrait).
    "eth3d": dict(max_depth=80.0, native_grid=(288, 448)),
}


# ---------------------------------------------------------------------------------------------- datasets
def read_pfm(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        if f.readline().strip() != b"Pf":
            raise ValueError(f"{path}: not a single-channel PFM file")
        w, h = map(int, f.readline().split())
        scale = float(f.readline())
        data = np.fromfile(f, "<f4" if scale < 0 else ">f4", count=w * h)
    return np.flipud(data.reshape(h, w)).astype(np.float32)


def read_calib(path: Path) -> dict:
    calib = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if value.startswith("["):
            calib[key] = np.array([row.split() for row in value.strip("[] ").split(";")], dtype=np.float64)
        else:
            calib[key] = float(value)
    return calib


def middlebury_depth(scene: Path) -> tuple[np.ndarray, np.ndarray]:
    calib = read_calib(scene / "calib.txt")
    disp = read_pfm(scene / "disp0.pfm")
    K = calib["cam0"]
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = calib["baseline"] * K[0, 0] / (disp + calib["doffs"]) / 1000.0
    depth[~np.isfinite(disp) | ~np.isfinite(depth)] = 0.0
    return depth.astype(np.float32), K


def eth3d_depth(path: Path, image_hw: tuple[int, int]) -> np.ndarray:
    raw = np.fromfile(path, "<f4")
    hw = image_hw if raw.size == image_hw[0] * image_hw[1] else (4032, 6048)
    if raw.size != hw[0] * hw[1]:
        raise ValueError(f"{path}: {raw.size} values do not match {image_hw} or (4032, 6048)")
    depth = raw.reshape(hw).copy()
    depth[~np.isfinite(depth)] = 0.0
    return depth


def list_images(dataset: str, root: str | Path, eth3d_images: str) -> list[tuple[str, Path, Path]]:
    root = Path(root)
    items = []
    if dataset == "middlebury":
        for scene in sorted(p for p in root.iterdir() if (p / "disp0.pfm").exists()):
            items.append((scene.name, scene / "im0.png", scene))
    else:
        for scene in sorted(p for p in root.iterdir() if (p / "ground_truth_depth").is_dir()):
            for image in sorted((scene / "images" / eth3d_images).glob("*.JPG")):
                gt = scene / "ground_truth_depth" / "dslr_images" / image.name
                if gt.exists():
                    items.append((f"{scene.name}_{image.stem}", image, gt))
    return items


def load_gt(dataset: str, source: Path, image_path: Path) -> tuple[np.ndarray, np.ndarray | None]:
    if dataset == "middlebury":
        return middlebury_depth(source)
    with Image.open(image_path) as img:
        return eth3d_depth(source, (img.height, img.width)), None


def target_size(a, orig_hw: tuple[int, int]) -> tuple[int, int] | None:
    if a.size:
        return tuple(a.size)
    ng = DATASETS[a.dataset]["native_grid"]
    if ng is None:
        return None
    h, w = orig_hw
    rows, cols = ng if w >= h else (ng[1], ng[0])
    return (rows * 14, cols * 14)


# ---------------------------------------------------------------------------------------------- evaluation
def evaluate(a, items, model, run, *, graph: bool, save_tag: str | None = None) -> list[dict]:
    spec = DATASETS[a.dataset]
    align = align_disparity if a.model == "dav2" else align_depth
    obj, attr = encoder_handle(model, a.model)
    orig = getattr(obj, attr)
    wrapped = GraphedCall(orig) if graph else orig
    timer = EncoderTimer(wrapped)
    setattr(obj, attr, timer)
    rows = []
    try:
        for key, image, source in items:
            with Image.open(image) as im:
                orig_hw = (im.height, im.width)
            x, _ = load_image(image, target_size(a, orig_hw))
            depth_gt, K = load_gt(a.dataset, source, image)
            fov_x = math.degrees(2 * math.atan(orig_hw[1] / (2 * K[0, 0]))) if K is not None else None

            # Warm-up (also captures/recaptures the encoder CUDA graph when the shape changes) + accuracy pass.
            out = None
            for _ in range(max(1, a.warmup)):
                out = run(x, fov_x=fov_x)
                timer.take()
            torch.cuda.synchronize()

            enc_times, e2e_times = [], []
            timer.on = True
            for _ in range(a.reps):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                out = run(x, fov_x=fov_x)
                e.record()
                torch.cuda.synchronize()
                e2e_times.append(s.elapsed_time(e))
                enc_times.append(timer.take())
            timer.on = False

            gt = torch.from_numpy(depth_gt).cuda()
            valid = (gt >= MIN_DEPTH) & (gt <= spec["max_depth"])
            pred = F.interpolate(out[None, None].float(), gt.shape, mode="bilinear", align_corners=False)[0, 0]
            bad = ~torch.isfinite(pred)
            if bad.any():
                pred = torch.where(bad, pred[~bad].median(), pred)
            aligned = align(pred, gt, valid)
            row = dict(
                image=key,
                tokens=(x.shape[-2] // 14) * (x.shape[-1] // 14),
                encoder_ms=statistics.median(enc_times),
                e2e_ms=statistics.median(e2e_times),
                **depth_metrics(aligned, gt, valid),
            )
            if a.save and save_tag:
                arrays = dict(depth=aligned.half().cpu().numpy())
                if K is not None:
                    arrays["K"] = K
                np.savez_compressed(Path(a.save) / f"{key}_{save_tag}.npz", **arrays)
            rows.append(row)
            print(f"  {key}: AbsRel {100 * row['absrel']:.2f}%  RMSE {row['rmse']:.3f} m  "
                  f"delta1 {100 * row['delta1']:.2f}%  encoder {row['encoder_ms']:.1f} ms", flush=True)
    finally:
        setattr(obj, attr, orig)
    return rows


def mean(rows: list[dict], key: str) -> float:
    return sum(r[key] for r in rows) / len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    ap.add_argument("--data", required=True, help="dataset root (see README.md for the layout)")
    ap.add_argument("--eth3d-images", default="dslr_images_undistorted", help="image folder inside <scene>/images")
    ap.add_argument("--limit", type=int, default=0, help="use only the first N images")
    ap.add_argument("--size", type=int, nargs=2, metavar=("H", "W"), help="override network input size (multiples of 224 px)")
    ap.add_argument("--r", type=int, nargs="+", default=[2, 4, 8], choices=[2, 4, 8])
    ap.add_argument("--seed", type=int, default=17, help="MEROS sampling seed")
    ap.add_argument("--no-graph", action="store_true", help="disable CUDA-graph replay of the MEROS encoder")
    ap.add_argument("--save", help="folder for aligned depth maps (float16 .npz, with intrinsics when known)")
    ap.add_argument("--out", help="JSON file for per-image results")
    a = ap.parse_args()

    items = list_images(a.dataset, a.data, a.eth3d_images)
    if a.limit:
        items = items[:a.limit]
    if not items:
        raise SystemExit(f"no images with ground truth found in {a.data}")
    if a.save:
        Path(a.save).mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    model, run = load(a, apply_mask=False)

    results = {}
    with torch.inference_mode():
        print(f"exact attention, {len(items)} images", flush=True)
        results["exact"] = evaluate(a, items, model, run, graph=False, save_tag="exact")
        for r in a.r:
            print(f"MEROS r={r}", flush=True)
            with meros.apply_meros(model, r=r, seed=a.seed):
                results[f"meros_r{r}"] = evaluate(a, items, model, run, graph=not a.no_graph, save_tag=f"meros_r{r}")

    t_exact = mean(results["exact"], "encoder_ms")
    print(f"\n{a.model} on {a.dataset}, {len(items)} images")
    print(f"{'setting':<10} {'AbsRel %':>9} {'RMSE m':>8} {'delta1 %':>9} {'encoder ms':>11} {'speed':>7}")
    for name, rows in results.items():
        t = mean(rows, "encoder_ms")
        print(f"{name:<10} {100 * mean(rows, 'absrel'):9.2f} {mean(rows, 'rmse'):8.3f} "
              f"{100 * mean(rows, 'delta1'):9.2f} {t:11.1f} {t_exact / t:6.2f}x")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
