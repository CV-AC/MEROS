"""Patch features of a pretrained ViT with exact attention and with MEROS: PCA maps and difference to exact.

    # official DINOv3 (a local clone or internet access, and the gated checkpoint)
    python tasks/features/visualize.py --dinov3 dinov3_vitb16 --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
        --image photo.jpg --side 4096 --r 8
    # Hugging Face / timm
    python tasks/features/visualize.py --hf facebook/dinov2-with-registers-large --image photo.jpg --side 2240 --r 4
    python tasks/features/visualize.py --timm deit3_large_patch16_224.fb_in22k_ft_in1k --image photo.jpg --side 2048

The final patch features are projected on their first three principal components. The PCA basis and the colour range
are fitted on the features of exact attention and reused for MEROS, so equal features get equal colours. The script
prints the relative L2 difference and the cosine similarity to exact attention and saves one image next to the input:
PCA map of exact attention, PCA map of MEROS, and the map of 1 - cosine similarity per patch.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import meros

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(a):
    """Returns ``(model, forward, patch size, (mean, std))``; ``forward(model, x)`` gives the patch tokens ``[B, N, C]``."""
    if a.dinov3:
        local = Path(a.dinov3_repo).exists()
        kw = dict(weights=a.weights) if a.weights else dict(pretrained=False)
        model = torch.hub.load(a.dinov3_repo, a.dinov3, source="local" if local else "github", **kw)
        return model, lambda m, x: m.forward_features(x)["x_norm_patchtokens"], model.patch_embed.patch_size[0], (MEAN, STD)
    if a.hf:
        from transformers import AutoImageProcessor, AutoModel
        extra = {"mask_ratio": 0.0} if "mae" in a.hf else {}
        model = AutoModel.from_pretrained(a.hf, attn_implementation="sdpa", **extra)
        model = getattr(model, "vision_model", model)
        proc = AutoImageProcessor.from_pretrained(a.hf)
        mean = torch.tensor(proc.image_mean).view(1, 3, 1, 1)
        std = torch.tensor(proc.image_std).view(1, 3, 1, 1)
        patch = model.config.patch_size
        kw = {} if "dinov2" in a.hf or "dinov3" in a.hf else {"interpolate_pos_encoding": True}
        prefix = 0 if "siglip" in a.hf else (1 + getattr(model.config, "num_register_tokens", 0))

        is_mae = "mae" in a.hf.lower()

        def fwd(m, x):
            extra_kw = {}
            if is_mae:
                n = (x.shape[-2] // patch) * (x.shape[-1] // patch)
                extra_kw["noise"] = (torch.arange(n, device=x.device, dtype=torch.float32) / n)[None].expand(x.shape[0], -1)
                extra_kw["output_hidden_states"] = True
                return m(pixel_values=x, **kw, **extra_kw).hidden_states[-1][:, prefix:]
            return m(pixel_values=x, **kw).last_hidden_state[:, prefix:]
        return model, fwd, patch, (mean, std)
    import timm
    model = timm.create_model(a.timm, pretrained=True, dynamic_img_size=True)
    cfg = model.pretrained_cfg
    return (model, lambda m, x: m.forward_features(x)[:, m.num_prefix_tokens:], model.patch_embed.patch_size[0],
            (torch.tensor(cfg["mean"]).view(1, 3, 1, 1), torch.tensor(cfg["std"]).view(1, 3, 1, 1)))


def load_image(path, side, mean, std, multiple):
    """Resize the long side to ``side`` (aspect ratio kept), normalise and pad bottom / right to a multiple of
    ``multiple``. Returns the tensor ``[1, 3, H, W]`` and the image size ``(h, w)`` before padding."""
    img = Image.open(path).convert("RGB")
    scale = side / max(img.size)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None].float() / 255
    x = meros.pad_to_multiple((x - mean) / std, multiple)
    return x.cuda().to(torch.bfloat16), (img.height, img.width)


def feature_map(tokens, rows, cols, keep):
    """Patch tokens ``[1, rows * cols, C]`` as a float map ``[C, h, w]`` cropped to the unpadded ``keep = (h, w)``."""
    return tokens[0].float().T.reshape(-1, rows, cols)[:, :keep[0], :keep[1]].contiguous()


def pca_basis(feat, k=3):
    """``feat [C, H, W]`` -> mean ``[C]``, basis ``[C, k]`` and the 1 % / 99 % quantiles ``[k]`` of the projections."""
    x = feat.flatten(1).T.float()
    mu = x.mean(0)
    _, _, v = torch.linalg.svd(x - mu, full_matrices=False)
    basis = v[:k].T
    proj = (x - mu) @ basis
    lo = torch.quantile(proj[::7], 0.01, dim=0)
    hi = torch.quantile(proj[::7], 0.99, dim=0)
    return mu, basis, lo, hi


def project(feat, mu, basis):
    """Projection of ``feat [C, H, W]`` on the basis: ``[k, H, W]``."""
    _, h, w = feat.shape
    return ((feat.flatten(1).T.float() - mu) @ basis).T.reshape(-1, h, w)


def pca_rgb(proj, lo, hi):
    """Projections ``[3, H, W]`` as an RGB map ``[H, W, 3]`` in [0, 1], clipped to ``[lo, hi]`` per channel."""
    return ((proj.permute(1, 2, 0) - lo) / (hi - lo + 1e-9)).clamp(0, 1)


def cos_map(a, b):
    """``1 - cosine similarity`` per patch of two maps ``[C, H, W]``: ``[H, W]``."""
    return 1 - F.cosine_similarity(a.float(), b.float(), dim=0)


def difference(a, b):
    """Difference of ``b`` to the reference ``a`` (maps ``[C, H, W]``): relative L2 over the whole map, mean cosine
    similarity per patch, and the median and 95th percentile of the relative L2 error per patch."""
    a = a.flatten(1).T.float()
    b = b.flatten(1).T.float()
    err = b - a
    point = (err.norm(dim=-1) / a.norm(dim=-1).clamp_min(1e-12)).flatten()
    return dict(relative_l2=float(err.norm() / a.norm().clamp_min(1e-12)), cosine=float(F.cosine_similarity(a, b, dim=-1).mean()),
                point_p50=float(point.quantile(.5)), point_p95=float(point.quantile(.95)))


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dinov3", help="hub entry of the official DINOv3 code, e.g. dinov3_vitb16")
    src.add_argument("--hf", help="Hugging Face model id")
    src.add_argument("--timm", help="timm model name")
    ap.add_argument("--dinov3-repo", default="facebookresearch/dinov3")
    ap.add_argument("--weights", help="DINOv3 checkpoint")
    ap.add_argument("--image", required=True)
    ap.add_argument("--side", type=int, default=2048, help="long side in px (a multiple of 16 x patch)")
    ap.add_argument("--r", type=int, default=8, choices=[2, 4, 8])
    ap.add_argument("--cos-max", type=float, default=0.1, help="value of 1 - cosine shown as white")
    ap.add_argument("--zoom", type=int, default=4, help="output pixels per patch")
    a = ap.parse_args()

    model, forward, patch, (mean, std) = load_model(a)
    model = model.cuda().to(torch.bfloat16).eval().requires_grad_(False)
    if a.side % (16 * patch):
        raise SystemExit(f"--side must be a multiple of {16 * patch}")
    x, (h, w) = load_image(a.image, a.side, mean, std, 16 * patch)
    rows, cols = x.shape[-2] // patch, x.shape[-1] // patch
    keep = (h // patch, w // patch)
    with torch.no_grad():
        exact = feature_map(forward(model, x), rows, cols, keep)
        with meros.apply_meros(model, r=a.r):
            approx = feature_map(forward(model, x), rows, cols, keep)

    mu, basis, lo, hi = pca_basis(exact)
    rgb_exact = pca_rgb(project(exact, mu, basis), lo, hi)
    rgb_meros = pca_rgb(project(approx, mu, basis), lo, hi)
    cos = cos_map(exact, approx)
    d = difference(exact, approx)
    print(f"{keep[0]}x{keep[1]} patches, MEROS r={a.r} against exact attention: relative L2 {d['relative_l2']:.4f}, "
          f"cosine {d['cosine']:.4f}, relative L2 per patch p50 {d['point_p50']:.4f} / p95 {d['point_p95']:.4f}")

    gray = (cos / a.cos_max).clamp(0, 1)[..., None].expand(-1, -1, 3)
    panel = torch.cat([rgb_exact, rgb_meros, gray], 1)
    panel = panel.repeat_interleave(a.zoom, 0).repeat_interleave(a.zoom, 1)
    out = Path(a.image).with_suffix(f".meros_r{a.r}_features.png")
    Image.fromarray((panel.cpu().numpy() * 255).astype(np.uint8)).save(out)
    print("saved", out, f"(exact PCA | MEROS PCA | 1 - cosine, white = {a.cos_max})")


if __name__ == "__main__":
    main()
