"""Box-prompted SAM masks at high resolution: exact attention and MEROS in the global encoder blocks.

    python tasks/sam/box_prompt.py --data /path/DIS5K/DIS-VD --size 2048 --r 8
    python tasks/sam/box_prompt.py --data /path/DIS5K/DIS-VD --model vit_l --size 4096 --r 8 --limit 50

``--data`` is a folder with images in ``im/`` and binary masks of the same file stem in ``gt/`` (the DIS5K layout).

Protocol, the same for exact attention and MEROS:

* SAM is built from the official checkpoint and adapted to a ``--size`` x ``--size`` encoder input with
  ``set_resolution``. Resizing, padding and mask post-processing are the official ``SamPredictor`` code.
* The prompt is one box per image: the tight box of all ground-truth pixels (> 128), with inclusive maxima.
* The encoder runs with FP32 weights under BF16 autocast; prompt encoder and mask decoder run in FP32 with
  ``multimask_output=False``. The mask is logits > 0 at the original image size.
* Metrics at the original resolution: IoU and boundary IoU (dilation ratio 0.02 of the image diagonal), averaged over
  the images and reported x 100.

The script also prints the image-encoder time per call in ms (median, CUDA events, BF16 weights): the official forward
with exact attention, and MEROS replayed with ``SamEncoderGraph``. At a 4096 px input the official forward needs a
16 x 65,536 x 65,536 score tensor, so the exact chunked reference is used for exact attention there.
"""
import argparse
import math
import os
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from meros.integrations.sam import SamEncoderGraph, apply_exact_chunked_sam, apply_meros_sam, global_blocks, set_resolution

CHECKPOINTS = {"vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
               "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
               "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"}
DILATION_RATIO = 0.02
Image.MAX_IMAGE_PIXELS = None            # DIS5K has images of about 100 MP


def checkpoint(args):
    if args.checkpoint:
        return args.checkpoint
    path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(CHECKPOINTS[args.model]))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINTS[args.model], path)
    return path


def list_pairs(root):
    """(id, image path, mask path) for every image of ``root/im`` with a mask in ``root/gt``, sorted by id."""
    gts = {p.stem: p for p in (Path(root) / "gt").iterdir() if p.suffix.lower() == ".png"}
    return [(p.stem, p, gts[p.stem]) for p in sorted((Path(root) / "im").iterdir()) if p.stem in gts]


def gt_box(gt):
    """Tight box [x_min, y_min, x_max, y_max] of a boolean mask (inclusive maxima); None for an empty mask."""
    ys = np.flatnonzero(gt.any(1))
    xs = np.flatnonzero(gt.any(0))
    if not len(ys):
        return None
    return np.array([xs[0], ys[0], xs[-1], ys[-1]], dtype=np.float64)


# --------------------------------------------------------------------------------------------------------- metrics
def dilation_px(h, w, ratio=DILATION_RATIO):
    return max(1, int(round(ratio * math.sqrt(h ** 2 + w ** 2))))


def erode(mask, d):
    """Boolean mask [H, W] -> its erosion by a (2d+1) x (2d+1) square, with zeros outside the image."""
    bg = (~mask).to(torch.float16 if mask.is_cuda else torch.float32)[None, None]
    bg = F.pad(bg, (d, d, d, d), value=1.0)
    bg = F.max_pool2d(bg, (1, 2 * d + 1), stride=1)
    bg = F.max_pool2d(bg, (2 * d + 1, 1), stride=1)
    return bg[0, 0] == 0


def boundary(mask, d):
    """The band of mask pixels within d pixels of the mask contour."""
    return mask & ~erode(mask, d)


def iou(pred, gt):
    union = (pred | gt).sum().item()
    return (pred & gt).sum().item() / union if union else 1.0


def scores(pred, gt):
    """pred, gt: boolean [H, W] on the same device. Returns (IoU, boundary IoU) in [0, 1]."""
    d = dilation_px(*gt.shape)
    return iou(pred, gt), iou(boundary(pred, d), boundary(gt, d))


# ---------------------------------------------------------------------------------------------------------- timing
def cuda_ms(fn, warmup=3, calls=20):
    """Median time of ``fn`` in ms over ``calls`` calls after ``warmup`` calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(calls):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b))
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder with im/ and gt/")
    ap.add_argument("--model", default="vit_h", choices=sorted(CHECKPOINTS))
    ap.add_argument("--checkpoint", help="local official checkpoint (default: download the official file)")
    ap.add_argument("--size", type=int, default=2048, help="encoder input in px (multiple of 256)")
    ap.add_argument("--r", type=int, default=8, choices=(2, 4, 8))
    ap.add_argument("--seed", type=int, default=17, help="MEROS sampling seed")
    ap.add_argument("--limit", type=int, help="use only the first N images")
    args = ap.parse_args()
    from segment_anything import SamPredictor, sam_model_registry
    torch.backends.cuda.matmul.allow_tf32 = False                    # decoder in true FP32
    torch.backends.cudnn.allow_tf32 = False

    sam = sam_model_registry[args.model](checkpoint=checkpoint(args)).to("cuda").eval()
    set_resolution(sam, args.size)                                   # before creating the predictor
    predictor = SamPredictor(sam)
    pairs = list_pairs(args.data)[: args.limit]
    big = args.size >= 4096
    print(f"{args.model} at {args.size} px, global blocks {global_blocks(sam)}, {len(pairs)} images, {torch.cuda.get_device_name()}")

    # ---- masks from ground-truth boxes
    meros_name = f"MEROS r={args.r}"
    results, inp = {}, None
    for method in ("exact", meros_name):
        if method == "exact":
            handle = apply_exact_chunked_sam(sam) if big else apply_meros_sam(sam, r=1)
        else:
            handle = apply_meros_sam(sam, r=args.r, seed=args.seed)
        ious, bious = [], []
        with torch.no_grad():
            for n, (name, image_path, gt_path) in enumerate(pairs):
                image = np.asarray(Image.open(image_path).convert("RGB"))
                gt = np.asarray(Image.open(gt_path).convert("L")) > 128
                box = gt_box(gt)
                if box is None or image.shape[:2] != gt.shape:
                    print(f"skip {name}: " + ("empty mask" if box is None else "image and mask sizes differ"))
                    continue
                hw = gt.shape
                inp = torch.as_tensor(predictor.transform.apply_image(image), device="cuda").permute(2, 0, 1).contiguous()[None]
                box_t = predictor.transform.apply_boxes_torch(torch.as_tensor(box, dtype=torch.float, device="cuda")[None], hw)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    predictor.set_torch_image(inp, hw)
                predictor.features = predictor.features.float()
                masks, _, _ = predictor.predict_torch(None, None, boxes=box_t, multimask_output=False)
                i, b = scores(masks[0, 0], torch.from_numpy(np.ascontiguousarray(gt)).cuda())
                ious.append(i)
                bious.append(b)
                predictor.reset_image()
                if (n + 1) % 50 == 0 or n + 1 == len(pairs):
                    print(f"{method}: {n + 1}/{len(pairs)}  mIoU {100 * np.mean(ious):.2f}  boundary IoU {100 * np.mean(bious):.2f}",
                          flush=True)
        handle.remove()
        if not ious:
            raise SystemExit(f"no usable image / mask pair under {args.data}")
        results[method] = (100 * float(np.mean(ious)), 100 * float(np.mean(bious)), len(ious))

    # ---- encoder time per call: exact attention and MEROS, BF16 encoder weights
    enc = sam.image_encoder.to(torch.bfloat16)
    x = sam.preprocess(inp.float()).to(torch.bfloat16)               # [1, 3, S, S] normalised + padded
    with torch.no_grad(), (apply_exact_chunked_sam(sam) if big else apply_meros_sam(sam, r=1)):
        t_exact = cuda_ms(lambda: enc(x))
    handle = apply_meros_sam(sam, r=args.r, seed=args.seed)
    t_meros = cuda_ms(SamEncoderGraph(sam, x))
    handle.remove()

    for method, ms in (("exact", t_exact), (meros_name, t_meros)):
        miou, mbiou, count = results[method]
        chunked = " (chunked)" if big and method == "exact" else ""
        print(f"{method + chunked:18s} mIoU {miou:.2f}  boundary IoU {mbiou:.2f}  ({count} images)  encoder {ms:.1f} ms")
    print(f"encoder speed-up {t_exact / t_meros:.2f}x")


if __name__ == "__main__":
    main()
