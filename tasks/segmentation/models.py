"""Frozen ViT backbones for high-resolution semantic segmentation.

Covers all eight backbones evaluated in the paper:

* ``dinov3_b`` — official ``facebookresearch/dinov3`` ViT-B/16 (patch 16, dim 768)
* ``dinov2_b`` — Hugging Face ``facebook/dinov2-base`` (patch 14, dim 768)
* ``mae_b`` / ``mae_l`` — Hugging Face ``facebook/vit-mae-base`` / ``facebook/vit-mae-large`` (patch 16, dim 768 / 1024)
* ``deit3_b`` / ``deit3_l`` — timm DeiT III B/16 & L/16 (patch 16, dim 768 / 1024)
* ``siglip2_b`` / ``siglip2_l`` — Hugging Face SigLIP 2 B/16 & L/16 vision towers (patch 16, dim 768 / 1024)

Every backbone pads its input bottom/right to a multiple of ``16 * patch`` pixels so exact attention and MEROS run on
identical token grids; padded tokens take part in attention and are cropped out after upsampling.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import meros

BACKBONE_SPECS = {
    "dinov3_b": dict(family="dinov3", hub="dinov3_vitb16", patch=16, dim=768, prefix=5),
    "dinov2_b": dict(family="hf", hf="facebook/dinov2-base", patch=14, dim=768, prefix=1),
    "mae_b": dict(family="mae", hf="facebook/vit-mae-base", patch=16, dim=768, prefix=1),
    "mae_l": dict(family="mae", hf="facebook/vit-mae-large", patch=16, dim=1024, prefix=1),
    "deit3_b": dict(family="timm", timm="deit3_base_patch16_224.fb_in22k_ft_in1k", patch=16, dim=768, prefix=1),
    "deit3_l": dict(family="timm", timm="deit3_large_patch16_224.fb_in22k_ft_in1k", patch=16, dim=1024, prefix=1),
    "siglip2_b": dict(family="siglip", hf="google/siglip2-base-patch16-256", patch=16, dim=768, prefix=0),
    "siglip2_l": dict(family="siglip", hf="google/siglip2-large-patch16-256", patch=16, dim=1024, prefix=0),
}


def add_backbone_args(ap) -> None:
    ap.add_argument("--model", choices=sorted(BACKBONE_SPECS), required=True)
    ap.add_argument("--weights", default=None, help="DINOv3 checkpoint path (required for dinov3_b)")
    ap.add_argument("--dinov3-repo", default="facebookresearch/dinov3", help="local clone or GitHub repo for DINOv3")
    ap.add_argument("--model-path", default=None, help="optional local Hugging Face / checkpoint path override")


class SegBackbone(nn.Module):
    """Uniform dense-feature wrapper around a frozen pretrained ViT."""

    def __init__(self, model_id: str, *, weights: str | None = None, dinov3_repo: str = "facebookresearch/dinov3",
                 model_path: str | None = None) -> None:
        super().__init__()
        spec = BACKBONE_SPECS[model_id]
        self.model_id = model_id
        self.family = spec["family"]
        self.patch = spec["patch"]
        self.dim = spec["dim"]
        self.prefix = spec["prefix"]
        self.actual_grid: tuple[int, int] | None = None

        if self.family == "dinov3":
            if not weights:
                raise SystemExit("--weights is required for dinov3_b")
            source = "local" if Path(dinov3_repo).exists() else "github"
            self.inner = torch.hub.load(dinov3_repo, spec["hub"], source=source, weights=weights)
            mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        elif self.family == "timm":
            import timm
            self.inner = timm.create_model(spec["timm"], pretrained=True, dynamic_img_size=True)
            cfg = self.inner.pretrained_cfg
            mean, std = tuple(cfg["mean"]), tuple(cfg["std"])
            self.prefix = int(getattr(self.inner, "num_prefix_tokens", self.prefix))
        else:
            from transformers import AutoImageProcessor, AutoModel
            repo = model_path or spec["hf"]
            extra = {"mask_ratio": 0.0} if self.family == "mae" else {}
            loaded = AutoModel.from_pretrained(repo, attn_implementation="sdpa", **extra)
            self.inner = getattr(loaded, "vision_model", loaded)
            proc = AutoImageProcessor.from_pretrained(repo)
            mean, std = tuple(proc.image_mean), tuple(proc.image_std)
            if self.family == "hf" and hasattr(self.inner.config, "num_register_tokens"):
                self.prefix = 1 + int(self.inner.config.num_register_tokens)

        self.inner = self.inner.cuda().eval().requires_grad_(False)
        self.mean = mean
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalised image ``[B, 3, H, W]`` -> padded patch feature map ``[B, C, rows, cols]`` in FP32."""
        rows = math.ceil(x.shape[-2] / (self.patch * 16)) * 16
        cols = math.ceil(x.shape[-1] / (self.patch * 16)) * 16
        self.actual_grid = (rows, cols)
        ph, pw = rows * self.patch - x.shape[-2], cols * self.patch - x.shape[-1]
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), value=0.0)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if self.family == "dinov3":
                tokens = self.inner.forward_features(x)["x_norm_patchtokens"]
            elif self.family == "timm":
                tokens = self.inner.forward_features(x)[:, self.prefix:]
            else:
                native = int(getattr(self.inner.config, "image_size", 224))
                kw = {}
                if self.family != "hf" and tuple(x.shape[-2:]) != (native, native):
                    kw["interpolate_pos_encoding"] = True
                if self.family == "mae":
                    n = rows * cols
                    kw["noise"] = (torch.arange(n, device=x.device, dtype=torch.float32) / n)[None].expand(x.shape[0], -1)
                out = self.inner(pixel_values=x, output_hidden_states=True, **kw)
                tokens = (out.last_hidden_state if self.family == "hf" else out.hidden_states[-1])[:, self.prefix:]
        return tokens.transpose(1, 2).reshape(x.shape[0], self.dim, rows, cols).float()

    def apply_meros(self, r: int, seed: int = 17, path: str = "auto"):
        return meros.apply_meros(self.inner, r=r, seed=seed, path=path)
