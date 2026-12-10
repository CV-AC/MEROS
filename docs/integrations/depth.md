# MEROS in Depth and Point-Map Models (Depth Anything V2, MoGe)

The paper evaluates MEROS on the official repositories of **Depth Anything V2**
([DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)) and **MoGe-3**
([microsoft/MoGe](https://github.com/microsoft/MoGe)). Both encode the image with a ViT built on the official DINOv2
code (`DinoVisionTransformer`), which `meros.apply_meros(model, r)` recognises automatically via the `dinov2` adapter.
The same adapter supports MoGe-1, MoGe-2, and `torch.hub.load("facebookresearch/dinov2", ...)`.

Only the global self-attention inside the ViT encoder blocks changes. The DPT head of Depth Anything V2 and the neck,
heads, and sparse refiner of MoGe run unchanged.

## Input Size

The encoder patch grid must be a multiple of 16 patches in both axes (`224 px` for patch size 14). Both depth families
resize their inputs natively, so resize with antialiased bilinear interpolation to multiples of 224 px:

```python
from meros.integrations.dinov2 import fit_to_grid, moge_num_tokens

x = fit_to_grid(image, mode="bilinear").clamp(0, 1)  # [B, 3, H, W] RGB in [0, 1]; multiples of 224 px
```

## Depth Anything V2

```python
import sys, torch, meros
sys.path.insert(0, "/path/Depth-Anything-V2")
from depth_anything_v2.dpt import DepthAnythingV2
from meros.integrations.dinov2 import fit_to_grid

model = DepthAnythingV2(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
model.load_state_dict(torch.load("depth_anything_v2_vitl.pth", map_location="cpu"))
model = model.cuda().eval()

# Encoder runs in BF16 autocast while the DPT head runs in FP32
orig_enc = model.pretrained.get_intermediate_layers
def bf16_enc(*args, **kwargs):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = orig_enc(*args, **kwargs)
    return tuple((p.float(), c.float()) if isinstance(p, torch.Tensor) else p for p, c in out)
model.pretrained.get_intermediate_layers = bf16_enc

handle = meros.apply_meros(model, r=8)               # 24 encoder blocks, 16 heads, head dim 64

mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
x = fit_to_grid(image, mode="bilinear").clamp(0, 1).cuda()
with torch.inference_mode():
    inverse_depth = model((x - mean) / std)          # [1, H, W] at native encoder resolution
```

Call `model(...)` directly at full resolution; `model.infer_image(..., input_size=518)` downscales to 518 px.

## MoGe-3 (and MoGe-1 / 2)

```python
import torch, meros
from moge.model.v3 import MoGeModel
from meros.integrations.dinov2 import fit_to_grid, moge_num_tokens

model = MoGeModel.from_pretrained("Ruicheng/moge-3-vitg").cuda().eval()
model.enable_mixed_precision(torch.bfloat16)         # BF16 encoder, FP32 neck & heads (official MoGe-3 recipe)
handle = meros.apply_meros(model, r=8)               # 40 blocks of the ViT-G encoder

x = fit_to_grid(image, mode="bilinear").clamp(0, 1).cuda()
with torch.inference_mode():
    out = model.infer(x[0], num_tokens=moge_num_tokens(x), use_fp16=False, refine_steps=3)
depth, points = out["depth"], out["points"]
```

For 6K inputs (e.g. ETH3D at `4032 × 6272`), see `patch_large_convs` in [`tasks/depth/infer.py`](../../tasks/depth/infer.py)
for strip-wise evaluation of large replicate-padded 3×3 convolutions to avoid PyTorch's 32-bit `F.pad` index limit.

## Kernels & Runnable Scripts

Both models have head dimension 64 and run on the fast dense paths (`tma_multislot` / `tma_r8` on Hopper and Blackwell;
CuTe DSL `sm100_*` on Blackwell for 12/16-head ViT-B/L encoders). For Depth Pro 2 video depth, see
[`depth_pro_2/`](../../depth_pro_2/README.md).

See [`tasks/depth/README.md`](../../tasks/depth/README.md) for single-image inference, Middlebury 2014 / ETH3D
evaluation, and 3D point-map back-projection.
