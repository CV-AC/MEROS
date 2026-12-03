"""SAM "segment everything" at high resolution with MEROS in the global encoder blocks.

    python tasks/sam/segment_everything.py --image photo.jpg                 # ViT-H, 2048 px per crop, r = 8
    python tasks/sam/segment_everything.py --image photo.jpg --model vit_l --size 2048 --crop-layers 2

The photo is resized to a long side of 4096 px and run through the official ``SamAutomaticMaskGenerator`` with its crop
pyramid (crop_n_layers=2: 1 + 4 + 16 crops). Every crop is fed to the encoder at ``--size`` = 2048 px, so the finest
crops are seen at an effective 8192 px. Each crop gets a 32 x 32 point grid, pred_iou_thresh 0.86 and
stability_score_thresh 0.92 (the values of the official SAM README). The mask decoder was trained on 64 x 64
embeddings and degrades for point prompts at a 4096 px encoder input, with exact attention and MEROS alike, hence
2048 px per crop. Precision: FP32 weights, encoder under BF16 autocast, decoder in FP32. The mask overlay is saved to
``--out``.

The script also prints the image-encoder time per call at ``--size`` in ms (median, CUDA events, BF16 weights): the
official forward with exact attention, and MEROS replayed with ``SamEncoderGraph``. At a 4096 px input the official
forward needs a 16 x 65,536 x 65,536 score tensor, so the exact chunked reference is timed there.
"""
import argparse
import os
import statistics
import time

import numpy as np
import torch
from PIL import Image

from meros.integrations.sam import SamEncoderGraph, apply_exact_chunked_sam, apply_meros_sam, global_blocks, set_resolution

CHECKPOINTS = {"vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
               "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
               "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"}
SAMPLE = "https://raw.githubusercontent.com/facebookresearch/segment-anything/main/notebooks/images/truck.jpg"


def checkpoint(args):
    if args.checkpoint:
        return args.checkpoint
    path = os.path.join(torch.hub.get_dir(), "checkpoints", os.path.basename(CHECKPOINTS[args.model]))
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.hub.download_url_to_file(CHECKPOINTS[args.model], path)
    return path


def load_image(args):
    Image.MAX_IMAGE_PIXELS = None
    if args.image:
        img = Image.open(args.image).convert("RGB")
    else:
        path = os.path.join(torch.hub.get_dir(), "sam_sample_truck.jpg")
        if not os.path.exists(path):
            torch.hub.download_url_to_file(SAMPLE, path)
        img = Image.open(path).convert("RGB")
    if args.long_side and max(img.size) > args.long_side:
        s = args.long_side / max(img.size)
        img = img.resize((round(img.width * s), round(img.height * s)), Image.BICUBIC)
    return np.asarray(img)


def cuda_ms(fn, warmup=2, calls=5):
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


def autocast_set_image(predictor):
    """Encoder under BF16 autocast, embedding back to FP32 for the decoder."""
    original = predictor.set_image

    def set_image(image, image_format="RGB"):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            original(image, image_format)
        predictor.features = predictor.features.float()
    predictor.set_image = set_image


def render(img, masks, path):
    rng = np.random.default_rng(0)
    out = img.astype(np.float32).copy()
    for m in sorted(masks, key=lambda d: -d["area"]):                 # large first, small on top
        seg = m["segmentation"]
        out[seg] = 0.45 * out[seg] + 0.55 * rng.integers(40, 256, 3)
    Image.fromarray(out.clip(0, 255).astype(np.uint8)).save(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", help="input photo (default: the segment-anything sample truck.jpg)")
    ap.add_argument("--model", default="vit_h", choices=sorted(CHECKPOINTS))
    ap.add_argument("--checkpoint", help="local official checkpoint (default: download the official file)")
    ap.add_argument("--size", type=int, default=2048, help="encoder input per crop (multiple of 256)")
    ap.add_argument("--long-side", type=int, default=4096, help="resize the photo to this long side if larger (0 = keep)")
    ap.add_argument("--r", type=int, default=8, choices=(2, 4, 8))
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--crop-layers", type=int, default=2)
    ap.add_argument("--points", type=int, default=32)
    ap.add_argument("--out", default="sam_meros_masks.png")
    args = ap.parse_args()
    from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry

    sam = sam_model_registry[args.model](checkpoint=checkpoint(args)).to("cuda").eval()
    set_resolution(sam, args.size)                                   # before creating predictors
    img = load_image(args)
    print(f"{args.model} at {args.size} px per crop, global blocks {global_blocks(sam)}, photo {img.shape[1]}x{img.shape[0]}, "
          f"{torch.cuda.get_device_name()}")

    predictor = SamPredictor(sam)
    inp = torch.as_tensor(predictor.transform.apply_image(img), device="cuda").permute(2, 0, 1).contiguous()[None]
    big = args.size >= 4096

    # ---- segment everything with MEROS (official AMG, crop pyramid)
    handle = apply_meros_sam(sam, r=args.r, seed=args.seed)
    amg = SamAutomaticMaskGenerator(sam, points_per_side=args.points, pred_iou_thresh=0.86, stability_score_thresh=0.92,
                                    crop_n_layers=args.crop_layers, crop_n_points_downscale_factor=1, min_mask_region_area=100)
    autocast_set_image(amg.predictor)
    t0 = time.time()
    with torch.no_grad():
        masks = amg.generate(img)
    torch.cuda.synchronize()
    print(f"segment everything (MEROS r={args.r}): {len(masks)} masks in {time.time() - t0:.1f} s")
    render(img, masks, args.out)
    print("saved", args.out)

    # ---- encoder time per call: exact attention and MEROS, BF16 encoder weights
    enc = sam.image_encoder.to(torch.bfloat16)
    x = sam.preprocess(inp.float()).to(torch.bfloat16)              # [1, 3, S, S] normalised + padded
    handle.remove()
    with torch.no_grad(), (apply_exact_chunked_sam(sam) if big else apply_meros_sam(sam, r=1)):
        t_exact = cuda_ms(lambda: enc(x), warmup=3, calls=20)
    handle = apply_meros_sam(sam, r=args.r, seed=args.seed)
    graph = SamEncoderGraph(sam, x)
    t_graph = cuda_ms(graph, warmup=3, calls=20)
    print(f"encoder at {args.size} px: exact{' (chunked)' if big else ''} {t_exact:.1f} ms -> MEROS r={args.r} "
          f"{t_graph:.1f} ms ({t_exact / t_graph:.2f}x)")
    handle.remove()


if __name__ == "__main__":
    main()
