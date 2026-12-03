"""Train the linear DIS5K head of a frozen backbone on exact-attention features.

    python tasks/dis/train_head.py --data /path/DIS5K --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
        --cache /path/to/dis_cache/dinov3_b --out heads/dinov3_b
    python tasks/dis/train_head.py --data /path/DIS5K --model mae_l --cache /path/to/dis_cache/mae_l --out heads/mae_l

Two steps:

1. Cache. DIS-TR and DIS-VD go through the backbone with exact attention at a 2048 px long side (same geometry and
   precision as eval.py). The final patch features are stored in FP16 together with the ground truth resized
   bilinearly to the 2048 px image and binarised at 127. The channel mean and standard deviation over the non-padded
   patches of DIS-TR become the buffers of the head. The cache takes about 25 MB (ViT-B) or 34 MB (ViT-L) per image.
2. Training. A 1x1 convolution on the standardised features, binary cross-entropy on the upsampled logits, AdamW
   (lr 1e-3, no weight decay), cosine schedule to 0, 8 images per step, 20 epochs, seed 0. After every epoch the head
   is scored on DIS-VD by the max F-measure at the training geometry; the best epoch is written to ``<out>/head.pt``.

The head is trained once per backbone and used by eval.py for exact attention and MEROS at every budget and size.
"""
import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from eval import MODELS, PATCH, Head, add_backbone_args, features, head_logits, list_split, load_backbone, load_image, to_input


# ----------------------------------------------------------------------------------------------------------- cache
def cache_split(a, split, backbone):
    """Store the exact features and the resized ground truth of one split, and the channel statistics of its features."""
    model, tokens, mean, std = backbone
    dim = MODELS[a.model]
    root = Path(a.cache) / split
    root.mkdir(parents=True, exist_ok=True)
    items = sorted(list_split(a.data, split, a.size), key=lambda it: it["id"])
    s1 = torch.zeros(dim, dtype=torch.float64, device="cuda")
    s2 = torch.zeros(dim, dtype=torch.float64, device="cuda")
    count, meta = 0, []
    with torch.inference_mode():
        for n, item in enumerate(items):
            hs, ws = item["hs"], item["ws"]
            f = features(model, tokens, to_input(load_image(item), mean, std))
            if not torch.isfinite(f).all():
                raise FloatingPointError(item["id"])
            gt = Image.open(item["gt"]).convert("L").resize((ws, hs), Image.BILINEAR)
            np.save(root / f"{item['id']}.npy", f[0].half().cpu().numpy())
            np.save(root / f"{item['id']}.gt.npy", np.packbits(np.asarray(gt) > 127))
            v = f[0, :, :math.ceil(hs / PATCH), :math.ceil(ws / PATCH)].double().reshape(dim, -1)
            s1 += v.sum(1)
            s2 += (v * v).sum(1)
            count += v.shape[1]
            meta.append(dict(id=item["id"], hs=hs, ws=ws))
            if (n + 1) % 100 == 0 or n + 1 == len(items):
                print(f"cache {split} {n + 1}/{len(items)}", flush=True)
    m = (s1 / count).cpu().numpy()
    sd = np.sqrt(np.maximum((s2 / count).cpu().numpy() - m ** 2, 1e-12))
    (Path(a.cache) / f"{split}.json").write_text(json.dumps(dict(images=meta, mean=m.tolist(), std=sd.tolist())))


class CacheSet(torch.utils.data.Dataset):
    """Cached features [C, rows, cols] (FP16) and binary ground truth [hs, ws] of one split."""

    def __init__(self, cache, split):
        self.root = Path(cache) / split
        info = json.loads((Path(cache) / f"{split}.json").read_text())
        self.meta, self.mean, self.std = info["images"], info["mean"], info["std"]

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        m = self.meta[i]
        f = torch.from_numpy(np.load(self.root / f"{m['id']}.npy"))
        g = np.unpackbits(np.load(self.root / f"{m['id']}.gt.npy"))[: m["hs"] * m["ws"]].reshape(m["hs"], m["ws"])
        return dict(f=f, gt=torch.from_numpy(g), hs=m["hs"], ws=m["ws"])


def loader(ds, workers, sampler=None):
    return torch.utils.data.DataLoader(ds, batch_size=None, sampler=sampler, num_workers=workers, pin_memory=True,
                                       prefetch_factor=4 if workers else None)


# ----------------------------------------------------------------------------------------------------------- train
def validate(head, ds, workers):
    """DIS-VD at the training geometry: max F-measure of round(255 p) against the resized binary ground truth."""
    import py_sod_metrics as sod
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fm = sod.Fmeasure()
    bce = []
    with torch.inference_mode():
        for b in loader(ds, workers):
            f = b["f"].cuda(non_blocking=True)[None]
            gt = b["gt"].cuda(non_blocking=True)[None, None].float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = head_logits(head, f, b["hs"], b["ws"])
            bce.append(float(F.binary_cross_entropy_with_logits(lg.float(), gt)))
            p = (torch.sigmoid(lg.float())[0, 0] * 255).round().to(torch.uint8).cpu().numpy()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fm.step(pred=p, gt=(b["gt"].numpy() * 255).astype(np.uint8))
    return dict(vd_maxF=float(np.max(fm.get_results()["fm"]["curve"])), vd_bce=float(np.mean(bce)))


def train(a):
    torch.manual_seed(a.seed)
    tr, vd = CacheSet(a.cache, "DIS-TR"), CacheSet(a.cache, "DIS-VD")
    head = Head(MODELS[a.model], tr.mean, tr.std).cuda()
    steps = math.ceil(len(tr) / a.batch) * a.epochs
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    g = torch.Generator().manual_seed(a.seed)
    log, best, best_state = [], None, None
    for ep in range(1, a.epochs + 1):
        head.train()
        losses, k = [], 0
        opt.zero_grad(set_to_none=True)
        for b in loader(tr, a.workers, torch.utils.data.RandomSampler(tr, generator=g)):
            f = b["f"].cuda(non_blocking=True)[None]
            gt = b["gt"].cuda(non_blocking=True)[None, None].float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg = head_logits(head, f, b["hs"], b["ws"])
            loss = F.binary_cross_entropy_with_logits(lg.float(), gt)
            (loss / a.batch).backward()
            losses.append(loss.item())
            k += 1
            if k % a.batch == 0 or k == len(tr):
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        head.eval()
        row = dict(epoch=ep, train_bce=float(np.mean(losses)), **validate(head, vd, a.workers))
        log.append(row)
        print(json.dumps(row), flush=True)
        if best is None or row["vd_maxF"] > best["vd_maxF"]:
            best, best_state = row, {name: t.detach().cpu().clone() for name, t in head.state_dict().items()}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state_dict=best_state, model=a.model, dim=MODELS[a.model], epoch=best["epoch"]), out / "head.pt")
    (out / "head.json").write_text(json.dumps(dict(
        model=a.model, size=a.size, epochs=a.epochs, lr=a.lr, weight_decay=a.wd, images_per_step=a.batch, seed=a.seed,
        chosen_epoch=best["epoch"], log=log), indent=1))
    print(f"epoch {best['epoch']} (DIS-VD max F {best['vd_maxF']:.4f}) -> {out / 'head.pt'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="DIS5K root with DIS-TR and DIS-VD, each holding im/ and gt/")
    add_backbone_args(ap)
    ap.add_argument("--cache", required=True, help="folder for the feature cache")
    ap.add_argument("--out", required=True, help="folder for head.pt and head.json")
    ap.add_argument("--size", type=int, default=2048, help="long side in px of the training features")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--batch", type=int, default=8, help="images per optimiser step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6, help="data loader workers")
    a = ap.parse_args()

    todo = [s for s in ("DIS-TR", "DIS-VD") if not (Path(a.cache) / f"{s}.json").exists()]
    if todo:
        backbone = load_backbone(a)
        for split in todo:
            cache_split(a, split, backbone)
        del backbone
        torch.cuda.empty_cache()
    train(a)


if __name__ == "__main__":
    main()
