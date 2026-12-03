"""Train a frozen-backbone 1x1 linear segmentation head on exact-attention features.

    python tasks/segmentation/train_head.py --dataset uavid --data /path/UAVid \
        --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth --out heads/dinov3_b_uavid.pt
    python tasks/segmentation/train_head.py --dataset cityscapes --data /path/cityscapes \
        --model mae_l --out heads/mae_l_cityscapes.pt

Protocol (identical across backbones):
* Frozen pretrained ViT with exact attention (FP32 weights, BF16 autocast).
* Native-scale random square crops (no image resizing): 2048 px (UAVid, DeepGlobe), 1024 px (Cityscapes), 4096 px (URUR),
  with random horizontal flip and mild colour jitter.
* Single 1x1 convolution head trained with cross-entropy on bilinearly upsampled logits, AdamW (lr 1e-3, wd 0),
  cosine decay to 1 % of base lr, gradient norm clipped to 1.0.
* One head per (backbone, dataset) is evaluated unchanged with exact attention and MEROS r = 2 / 4 / 8 in ``eval.py``.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from datasets import DATASET_SPECS, IGNORE_INDEX, NativeTrainTransform, SegmentationDataset
from models import SegBackbone, add_backbone_args


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", choices=sorted(DATASET_SPECS), required=True)
    ap.add_argument("--data", required=True, help="dataset root directory")
    add_backbone_args(ap)
    ap.add_argument("--out", required=True, help="output checkpoint file (.pt)")
    ap.add_argument("--crop", type=int, default=None, help="training crop size in px (default: dataset protocol)")
    ap.add_argument("--epochs", type=int, default=None, help="epochs over train split (default: dataset protocol)")
    ap.add_argument("--batch", type=int, default=None, help="effective batch size via gradient accumulation")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    spec = DATASET_SPECS[a.dataset]
    crop = a.crop or spec["crop"]
    epochs = a.epochs or spec["epochs"]
    effective_batch = a.batch or spec["head_batch"]
    classes = spec["classes"]

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)

    backbone = SegBackbone(a.model, weights=a.weights, dinov3_repo=a.dinov3_repo, model_path=a.model_path)
    transform = NativeTrainTransform(crop, backbone.mean, backbone.std)
    ds = SegmentationDataset(a.dataset, a.data, "train", transform=transform)
    total_steps = math.ceil(len(ds) * epochs * spec["repeat"] / effective_batch)

    head = nn.Conv2d(backbone.dim, classes, 1).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=a.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)

    def stream_loader():
        g = torch.Generator().manual_seed(a.seed)
        return iter(DataLoader(ds, batch_size=1, shuffle=True, num_workers=a.workers, generator=g))

    stream = stream_loader()
    head.train()
    start = time.monotonic()
    print(f"training {a.model} linear head on {a.dataset}: {len(ds)} images, crop {crop}, "
          f"batch {effective_batch}, {total_steps} steps", flush=True)

    for step in range(total_steps):
        factor = 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * step / max(1, total_steps)))
        for group in optimizer.param_groups:
            group["lr"] = a.lr * factor
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for _ in range(effective_batch):
            try:
                x, y = next(stream)
            except StopIteration:
                stream = stream_loader()
                x, y = next(stream)
            x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            with torch.no_grad():
                features = backbone(x)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = head(features)
                gh, gw = backbone.actual_grid
                logits = F.interpolate(logits.float(), size=(gh * backbone.patch, gw * backbone.patch),
                                       mode="bilinear", align_corners=False)
                loss = F.cross_entropy(logits[:, :, :crop, :crop], y, ignore_index=IGNORE_INDEX) / effective_batch
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at step {step + 1}")
            loss.backward()
            loss_sum += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 25 == 0 or step + 1 == total_steps:
            print(f"  step {step + 1:4d}/{total_steps}  loss {loss_sum:.4f}  "
                  f"lr {optimizer.param_groups[0]['lr']:.2e}  ({time.monotonic() - start:.1f}s)", flush=True)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        head=head.state_dict(),
        model=a.model,
        dataset=a.dataset,
        dim=backbone.dim,
        classes=classes,
        crop=crop,
        steps=total_steps,
        seed=a.seed,
    )
    torch.save(payload, out)
    out.with_suffix(".json").write_text(json.dumps(
        dict(model=a.model, dataset=a.dataset, crop=crop, epochs=epochs, batch=effective_batch,
             steps=total_steps, seed=a.seed, seconds=round(time.monotonic() - start, 1)), indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
