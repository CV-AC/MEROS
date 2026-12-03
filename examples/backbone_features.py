"""High-resolution features from a pretrained ViT with MEROS, compared with exact attention.

    # official DINOv3 (needs a local clone or internet access, and the gated checkpoint)
    python examples/backbone_features.py --dinov3 dinov3_vitb16 --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
        --image photo.jpg --side 4096 --r 8
    # Hugging Face / timm
    python examples/backbone_features.py --hf facebook/dinov2-with-registers-large --image photo.jpg --side 2240 --r 4
    python examples/backbone_features.py --timm deit3_large_patch16_224.fb_in22k_ft_in1k --image photo.jpg --side 2048

Prints the latency of the original model with exact attention and of MEROS (fastest kernel path, whole forward as a CUDA
graph; batch 1, BF16), the cosine similarity of the final patch features and saves a 3-channel PCA visualisation of both feature maps next to the image.
"""
import argparse
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

import meros

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_model(a):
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
    """Resize the long side to ``side`` (aspect ratio kept) and pad bottom / right to a multiple of ``multiple``."""
    from PIL import Image
    import numpy as np
    img = Image.open(path).convert("RGB")
    scale = side / max(img.size)
    img = img.resize((round(img.width * scale), round(img.height * scale)), Image.BICUBIC)
    x = torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1)[None].float() / 255
    x = meros.pad_to_multiple((x - mean) / std, multiple)
    return x.cuda().to(torch.bfloat16)


def pca_rgb(feats, rows, cols):
    f = feats[0].float()
    f = f - f.mean(0)
    _, _, v = torch.pca_lowrank(f, q=3)
    p = f @ v[:, :3]
    p = (p - p.min(0).values) / (p.max(0).values - p.min(0).values + 1e-6)
    return p.reshape(rows, cols, 3)


def median_ms(fn, warmup=3, n=20):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(n):
        t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        t0.record()
        out = fn()
        t1.record()
        torch.cuda.synchronize()
        times.append(t0.elapsed_time(t1))
    return statistics.median(times), out.clone()


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dinov3"); src.add_argument("--hf"); src.add_argument("--timm")
    ap.add_argument("--dinov3-repo", default="facebookresearch/dinov3")
    ap.add_argument("--weights")
    ap.add_argument("--image", required=True)
    ap.add_argument("--side", type=int, default=2048, help="long side in px (a multiple of 16 x patch)")
    ap.add_argument("--r", type=int, default=8)
    a = ap.parse_args()

    model, forward, patch, (mean, std) = load_model(a)
    model = model.cuda().to(torch.bfloat16).eval().requires_grad_(False)
    if a.side % (16 * patch):
        raise SystemExit(f"--side must be a multiple of {16 * patch}")
    x = load_image(a.image, a.side, mean, std, 16 * patch)
    rows, cols = x.shape[-2] // patch, x.shape[-1] // patch
    with torch.no_grad():
        t_exact, f_exact = median_ms(lambda: forward(model, x))
        handle = meros.apply_meros(model, r=a.r)
        t_meros, f_meros = median_ms(meros.CUDAGraphRunner(lambda: forward(model, x)))
    cos = F.cosine_similarity(f_exact.float(), f_meros.float(), dim=-1)
    print(f"exact {t_exact:.2f} ms | MEROS r={a.r} {t_meros:.2f} ms ({t_exact / t_meros:.2f}x, path {handle.last_paths()}) | patch-feature cosine mean {cos.mean():.4f}, min {cos.min():.4f}")
    try:
        import numpy as np
        from PIL import Image
        both = torch.cat([pca_rgb(f_exact, rows, cols), pca_rgb(f_meros, rows, cols)], 1)
        out = Path(a.image).with_suffix(f".meros_r{a.r}_pca.png")
        Image.fromarray((both.cpu().numpy() * 255).astype(np.uint8)).save(out)
        print("saved", out, "(left: exact, right: MEROS)")
    except Exception as e:                                   # visualisation is optional
        print("PCA visualisation skipped:", e)
    handle.remove()


if __name__ == "__main__":
    main()
