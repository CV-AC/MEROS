"""Evaluate semantic segmentation with exact attention and MEROS (training-free, shared frozen linear head).

    python tasks/segmentation/eval.py --protocol uavid_tiles2048 --data /path/UAVid \
        --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
        --head heads/dinov3_b_uavid.pt --r 2 4 8 --seeds 17 29 43
    python tasks/segmentation/eval.py --protocol urur_native --data /path/URUR \
        --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
        --head heads/dinov3_b_urur.pt --r 2 4 8

Input modes (matching Table 3 of the paper):
* ``tiles``  — overlapping square tiles with a flush final window; logits averaged across overlapping tiles (at patch
               resolution for patch-16 aligned grids, bilinearly at pixel resolution otherwise).
* ``canvas`` — whole image zero-padded on the bottom/right to a fixed square canvas.
* ``rect``   — whole image at native aspect ratio, padded to the next multiple of ``16 * patch``.
"""
from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from datasets import DATASET_SPECS, PROTOCOLS, SegmentationDataset, tensorize, tile_starts
from models import SegBackbone, add_backbone_args


def compute_metrics(cm: torch.Tensor) -> dict:
    """mIoU (over classes with non-zero union), mAcc, aAcc and per-class IoU from a ``[K, K]`` confusion matrix."""
    cm = cm.double()
    sup = cm.sum(1)
    union = sup + cm.sum(0) - cm.diag()
    valid = union > 0
    return dict(
        miou=float((cm.diag()[valid] / union[valid]).mean() * 100.0),
        macc=float((cm.diag()[sup > 0] / sup[sup > 0]).mean() * 100.0),
        aacc=float(cm.diag().sum() / cm.sum().clamp_min(1) * 100.0),
        per_class_iou=[float(x) if ok else None for x, ok in zip(cm.diag() / union.clamp_min(1) * 100.0, valid)],
    )


def load_head(path: str | Path, dim: int, classes: int) -> nn.Conv2d:
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("probe", state.get("head", state))
    state = {k.removeprefix("classifier."): v for k, v in state.items()}
    head = nn.Conv2d(dim, classes, 1).cuda()
    head.load_state_dict(state, strict=True)
    return head.eval()


@torch.no_grad()
def evaluate_once(backbone: SegBackbone, head: nn.Conv2d, ds: SegmentationDataset, proto: dict,
                  classes: int, limit: int = 0) -> dict:
    p = backbone.patch
    mode = proto["mode"]
    aggregate = torch.zeros(classes, classes, device="cuda", dtype=torch.float64)
    n_images = 0
    for idx in range(len(ds)):
        if limit and n_images >= limit:
            break
        img, target_np, _ = ds[idx]
        image, target = tensorize(img, target_np, backbone.mean, backbone.std)
        image, target = image.cuda(non_blocking=True), target.cuda(non_blocking=True)
        h, w = target.shape
        if mode == "tiles":
            tile, stride = proto["tile"], proto["stride"]
            coords = [(top, left) for top in tile_starts(h, tile, stride) for left in tile_starts(w, tile, stride)]
            patch_fusion = (p == 16 and h % p == 0 and w % p == 0
                            and all(t % p == 0 and l % p == 0 for t, l in coords))
        else:
            coords = [(0, 0)]
            tile = proto.get("canvas", max(h, w))
            patch_fusion = False
        shape = (h // p, w // p) if patch_fusion else (h, w)
        accum = torch.zeros(1, classes, *shape, device="cuda")
        count = torch.zeros(1, 1, *shape, device="cuda")
        for top, left in coords:
            if mode == "rect":
                x = image[None]
            else:
                x = image[:, top:top + tile, left:left + tile][None]
                ph, pw = tile - x.shape[-2], tile - x.shape[-1]
                if ph > 0 or pw > 0:
                    x = F.pad(x, (0, pw, 0, ph), value=0.0)
            feat = backbone(x)
            logits = head(feat).float()
            gh, gw = backbone.actual_grid
            if not torch.isfinite(feat).all() or not torch.isfinite(logits).all():
                raise FloatingPointError("non-finite features or logits")
            if patch_fusion:
                eh, ew = min(tile // p, h // p - top // p), min(tile // p, w // p - left // p)
                accum[:, :, top // p:top // p + eh, left // p:left // p + ew] += logits[:, :, :eh, :ew]
                count[:, :, top // p:top // p + eh, left // p:left // p + ew] += 1
            else:
                full = F.interpolate(logits, size=(gh * p, gw * p), mode="bilinear", align_corners=False)
                eh, ew = (h, w) if mode == "rect" else (min(tile, h - top), min(tile, w - left))
                accum[:, :, top:top + eh, left:left + ew] += full[:, :, :eh, :ew]
                count[:, :, top:top + eh, left:left + ew] += 1
        logits = accum / count
        if patch_fusion:
            logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        pred = logits.argmax(1)[0]
        valid = (target >= 0) & (target < classes)
        cm = torch.bincount((target[valid] * classes + pred[valid]).long(), minlength=classes ** 2).reshape(classes, classes)
        aggregate += cm
        n_images += 1
    out = compute_metrics(aggregate)
    out["images"] = n_images
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", choices=sorted(PROTOCOLS), required=True)
    ap.add_argument("--data", required=True, help="dataset root directory")
    add_backbone_args(ap)
    ap.add_argument("--head", required=True, help="trained linear head checkpoint (.pt)")
    ap.add_argument("--r", type=int, nargs="+", default=[2, 4, 8], choices=[2, 4, 8])
    ap.add_argument("--seeds", type=int, nargs="+", default=[17], help="MEROS sampling seeds (paper: 17 29 43)")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N validation images")
    ap.add_argument("--out", default=None, help="optional JSON output path")
    a = ap.parse_args()

    proto = PROTOCOLS[a.protocol]
    dataset = proto["dataset"]
    classes = DATASET_SPECS[dataset]["classes"]
    backbone = SegBackbone(a.model, weights=a.weights, dinov3_repo=a.dinov3_repo, model_path=a.model_path)
    head = load_head(a.head, backbone.dim, classes)
    ds = SegmentationDataset(dataset, a.data, "val", transform=None)

    print(f"{a.model} | {a.protocol} ({len(ds) if not a.limit else min(len(ds), a.limit)} val images)", flush=True)
    exact = evaluate_once(backbone, head, ds, proto, classes, limit=a.limit)
    print(f"  exact         mIoU {exact['miou']:6.2f}  mAcc {exact['macc']:6.2f}  aAcc {exact['aacc']:6.2f}", flush=True)

    results = {"protocol": a.protocol, "model": a.model, "exact": exact, "meros": {}}
    for r in a.r:
        per_seed = {}
        for seed in a.seeds:
            with backbone.apply_meros(r=r, seed=seed):
                per_seed[str(seed)] = evaluate_once(backbone, head, ds, proto, classes, limit=a.limit)
        mious = [v["miou"] for v in per_seed.values()]
        mean_miou = statistics.mean(mious)
        sd_miou = statistics.stdev(mious) if len(mious) > 1 else 0.0
        delta = mean_miou - exact["miou"]
        results["meros"][f"r{r}"] = dict(mean_miou=mean_miou, sd_miou=sd_miou, delta_miou=delta, seeds=per_seed)
        sd_str = f" ± {sd_miou:.2f}" if len(mious) > 1 else ""
        print(f"  MEROS r={r:<4d}  mIoU {mean_miou:6.2f}{sd_str}  (Δ {delta:+.2f})", flush=True)

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
