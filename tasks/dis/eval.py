"""Dichotomous image segmentation on DIS5K with a frozen backbone and one linear head: exact attention and MEROS.

    python tasks/dis/eval.py --data /path/DIS5K --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
        --head heads/dinov3_b/head.pt --size 2048 --r 8 --hce-script /path/DIS/IS-Net/hce_metric_main.py
    python tasks/dis/eval.py --data /path/DIS5K --model mae_l --head heads/mae_l/head.pt --size 1024 --r 2 4 8

Protocol, the same for every method:

* The long side is resized to ``--size`` (PIL bicubic, aspect ratio kept), the image is normalised and zero-padded at
  the bottom / right to a multiple of 256 px, and the whole image goes through the backbone in one forward (batch 1,
  FP32 weights, BF16 autocast).
* The head is a 1x1 convolution on the standardised final patch features. Its logits are upsampled bilinearly by the
  patch size and cropped to the resized image. It is trained once per backbone on exact-attention features at 2048 px
  (train_head.py) and used unchanged for every method, budget and input size.
* Prediction: sigmoid, bilinear resize to the original image size, uint8. Metrics are computed at the original
  resolution against the official ground truth (metrics.py), per test split and averaged over DIS-TE1..4.

The backbone time is measured with CUDA events around each backbone call and reported as the median in ms. Exact
attention is the model's own forward; MEROS is replayed from a CUDA graph (one graph per padded input shape; the
images are processed in the order of their padded shape).
"""
import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

import meros
import metrics

Image.MAX_IMAGE_PIXELS = None            # DIS5K has images of about 100 MP

MODELS = {"dinov3_b": 768, "mae_l": 1024}          # feature dimension
PATCH = 16
TILE = 16 * PATCH                                  # inputs are padded to a multiple of 256 px
TEST = ["DIS-TE1", "DIS-TE2", "DIS-TE3", "DIS-TE4"]
KEYS = ["maxF", "wF", "MAE", "Sm", "Em_mean", "HCE"]


# ------------------------------------------------------------------------------------------------------------ data
def resized_hw(h, w, s):
    """Size of an h x w image after resizing its long side to s."""
    k = s / max(h, w)
    return (s, max(1, round(w * k))) if h >= w else (max(1, round(h * k)), s)


def list_split(root, split, size):
    """Images of ``root/split/im`` with their masks in ``root/split/gt``, ordered by padded input shape."""
    gts = {p.stem: p for p in (Path(root) / split / "gt").iterdir() if p.suffix.lower() == ".png"}
    items = []
    for p in sorted((Path(root) / split / "im").iterdir()):
        if p.stem not in gts:
            continue
        with Image.open(p) as im:
            w, h = im.size
        hs, ws = resized_hw(h, w, size)
        items.append(dict(id=p.stem, image=p, gt=gts[p.stem], H=h, W=w, hs=hs, ws=ws,
                          padded=(math.ceil(hs / TILE) * TILE, math.ceil(ws / TILE) * TILE)))
    if not items:
        raise SystemExit(f"no image / mask pairs under {Path(root) / split}")
    return sorted(items, key=lambda it: (it["padded"], it["id"]))


def load_image(item):
    """The resized image as a uint8 tensor [3, hs, ws]."""
    im = Image.open(item["image"]).convert("RGB").resize((item["ws"], item["hs"]), Image.BICUBIC)
    return torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)


def to_input(image, mean, std):
    """uint8 [3, hs, ws] -> normalised, zero-padded float input [1, 3, H, W] on the GPU."""
    x = (image.cuda(non_blocking=True)[None].float() / 255 - mean) / std
    return meros.pad_to_multiple(x, TILE)


# -------------------------------------------------------------------------------------------------------- backbone
def add_backbone_args(ap):
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--weights", help="DINOv3 ViT-B/16 checkpoint (dinov3_b)")
    ap.add_argument("--dinov3-repo", default="facebookresearch/dinov3", help="local clone or GitHub repository")
    ap.add_argument("--hf", default="facebook/vit-mae-large", help="Hugging Face model id or folder (mae_l)")


def load_backbone(a):
    """Returns (model, tokens, mean, std); ``tokens(model, x)`` gives the final patch tokens [B, N, C]."""
    if a.model == "dinov3_b":
        if not a.weights:
            raise SystemExit("--weights is required for dinov3_b")
        source = "local" if Path(a.dinov3_repo).exists() else "github"
        model = torch.hub.load(a.dinov3_repo, "dinov3_vitb16", source=source, weights=a.weights)
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

        def tokens(m, x):
            return m.forward_features(x)["x_norm_patchtokens"]
    else:
        from transformers import AutoImageProcessor, AutoModel
        model = AutoModel.from_pretrained(a.hf, attn_implementation="sdpa", mask_ratio=0.0)
        proc = AutoImageProcessor.from_pretrained(a.hf)
        mean, std = proc.image_mean, proc.image_std

        def tokens(m, x):
            # MAE shuffles the tokens with random noise even without masking; increasing noise keeps the raster order.
            # The features are the output of the last block, without the class token.
            n = (x.shape[-2] // PATCH) * (x.shape[-1] // PATCH)
            noise = (torch.arange(n, device=x.device).float() / n)[None].expand(x.shape[0], -1)
            out = m(pixel_values=x, noise=noise, interpolate_pos_encoding=True, output_hidden_states=True)
            return out.hidden_states[-1][:, 1:]
    model = model.cuda().eval().requires_grad_(False)
    mean = torch.tensor(mean, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(std, device="cuda").view(1, 3, 1, 1)
    return model, tokens, mean, std


def features(model, tokens, x):
    """Padded input [B, 3, H, W] -> final patch features [B, C, H / 16, W / 16] in FP32."""
    rows, cols = x.shape[-2] // PATCH, x.shape[-1] // PATCH
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t = tokens(model, x)
        return t.transpose(1, 2).reshape(x.shape[0], -1, rows, cols).float()


def timed(fn):
    """Call ``fn`` once; returns (output, time in ms)."""
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    t0.record()
    out = fn()
    t1.record()
    torch.cuda.synchronize()
    return out, t0.elapsed_time(t1)


# ------------------------------------------------------------------------------------------------------------ head
class Head(nn.Module):
    """1x1 linear classifier on standardised features: conv((f - mean) / std)."""

    def __init__(self, dim, mean=None, std=None):
        super().__init__()
        self.conv = nn.Conv2d(dim, 1, 1)
        self.register_buffer("mean", torch.zeros(1, dim, 1, 1) if mean is None else torch.as_tensor(mean).view(1, dim, 1, 1).float())
        self.register_buffer("std", torch.ones(1, dim, 1, 1) if std is None else torch.as_tensor(std).view(1, dim, 1, 1).float())

    def forward(self, f):
        return self.conv((f.float() - self.mean) / self.std)


def head_logits(head, feat, hs, ws):
    """Features [1, C, rows, cols] -> logits [1, 1, hs, ws]: bilinear to the padded pixel size, then crop."""
    lg = head(feat).float()
    up = F.interpolate(lg, size=(lg.shape[-2] * PATCH, lg.shape[-1] * PATCH), mode="bilinear", align_corners=False)
    return up[..., :hs, :ws]


def load_head(path, model):
    ckpt = torch.load(path, map_location="cpu")
    if ckpt.get("model", model) != model:
        raise SystemExit(f"{path} was trained for {ckpt['model']}, not {model}")
    head = Head(MODELS[model])
    head.load_state_dict(ckpt["state_dict"])
    return head.cuda().eval()


def predict(head, feat, item):
    """uint8 prediction [H, W] at the original image size."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = head_logits(head, feat, item["hs"], item["ws"])
    prob = torch.sigmoid(lg.float())
    prob = F.interpolate(prob, size=(item["H"], item["W"]), mode="bilinear", align_corners=False)[0, 0]
    return (prob * 255).round().to(torch.uint8).cpu().numpy()


# ------------------------------------------------------------------------------------------------------------ eval
def run_split(a, items, backbone, head, graph, pool, save_dir):
    """Predict every image of one split. Returns (dataset metrics, backbone times in ms)."""
    model, tokens, mean, std = backbone
    x, call, times, pending = None, None, [], {}
    for n, item in enumerate(items):
        new = to_input(load_image(item), mean, std)
        first = x is None or new.shape != x.shape
        if first:                                    # new padded shape: new static input, new graph
            x, call = new.clone(), None
            torch.cuda.empty_cache()
            call = (lambda x=x: features(model, tokens, x))
            if graph:
                call = meros.CUDAGraphRunner(call)
        else:
            x.copy_(new)
        feat, ms = timed(call)
        if not first:
            times.append(ms)
        pred = predict(head, feat, item)
        if save_dir:
            save_dir.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pred).save(save_dir / f"{item['id']}.png")
        pending[item["id"]] = pool.submit(metrics.worker, pred, item["gt"], a.hce_script)
        while sum(not f.done() for f in pending.values()) > 4 * a.workers:
            time.sleep(0.05)
        if (n + 1) % 100 == 0 or n + 1 == len(items):
            print(f"  {n + 1}/{len(items)}", flush=True)
    results = {i: f.result() for i, f in pending.items()}
    per_image = {i: r[0] for i, r in results.items()}
    return metrics.dataset_metrics(per_image, {i: r[1] for i, r in results.items()}, {i: r[2] for i, r in results.items()}), times


def fmt(m):
    return "  ".join(f"{k} {m[k]:.4f}" if k != "HCE" else f"HCE {m[k]:.1f}" for k in KEYS if k in m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="DIS5K root with DIS-TE1..4, each holding im/ and gt/")
    add_backbone_args(ap)
    ap.add_argument("--head", required=True, help="head.pt written by train_head.py")
    ap.add_argument("--size", type=int, default=2048, help="long side in px")
    ap.add_argument("--splits", nargs="+", default=TEST)
    ap.add_argument("--r", type=int, nargs="+", default=[8], choices=(2, 4, 8), help="MEROS budgets")
    ap.add_argument("--seed", type=int, default=17, help="MEROS sampling seed")
    ap.add_argument("--no-exact", action="store_true", help="skip the exact-attention run")
    ap.add_argument("--hce-script", help="IS-Net/hce_metric_main.py of the official DIS repository (HCE is skipped without it)")
    ap.add_argument("--workers", type=int, default=8, help="metric processes")
    ap.add_argument("--save-dir", help="write the uint8 predictions here")
    ap.add_argument("--out", help="write the results to this JSON file")
    a = ap.parse_args()

    backbone = load_backbone(a)
    head = load_head(a.head, a.model)
    splits = {s: list_split(a.data, s, a.size) for s in a.splits}
    methods = ([] if a.no_exact else ["exact"]) + [f"meros_r{r}" for r in a.r]
    pool = cf.ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("spawn"))
    results = {}
    with torch.inference_mode():
        for method in methods:
            handle = meros.apply_meros(backbone[0], r=int(method[7:]), seed=a.seed) if method != "exact" else None
            per_split, times = {}, []
            for split, items in splits.items():
                print(f"{method} {split} ({len(items)} images)", flush=True)
                save_dir = Path(a.save_dir) / method / split if a.save_dir else None
                per_split[split], t = run_split(a, items, backbone, head, handle is not None, pool, save_dir)
                times += t
            if handle is not None:
                handle.remove()
            mean = {k: float(np.mean([m[k] for m in per_split.values()])) for k in KEYS if all(k in m for m in per_split.values())}
            results[method] = dict(per_split=per_split, mean=mean, backbone_ms=statistics.median(times) if times else None)
    pool.shutdown()

    print(f"\n{a.model}, long side {a.size} px")
    for method, res in results.items():
        for split, m in res["per_split"].items():
            print(f"{method:9s} {split:8s} {fmt(m)}")
        ms = "n/a" if res["backbone_ms"] is None else f"{res['backbone_ms']:.1f} ms"
        print(f"{method:9s} {'mean':8s} {fmt(res['mean'])}  backbone {ms}")
    if a.out:
        Path(a.out).write_text(json.dumps(dict(model=a.model, size=a.size, seed=a.seed, head=a.head, results=results), indent=1))


if __name__ == "__main__":
    main()
