# Downstream tasks

Runnable evaluation and inference scripts for all visual perception tasks studied in the paper. Every task runs
**training-free** with frozen pretrained weights (`meros.apply_meros`).

| Directory | Task | Models | Datasets |
|---|---|---|---|
| [segmentation/](segmentation/README.md) | High-resolution semantic segmentation | DINOv3-B, DINOv2-B, MAE-B/L, DeiT III-B/L, SigLIP 2-B/L | UAVid, Cityscapes, DeepGlobe, URUR |
| [depth/](depth/README.md) | Monocular depth & 3D point maps | Depth Anything V2-L, MoGe-3 ViT-G | Middlebury 2014, ETH3D |
| [matting/](matting/README.md) | Native-resolution image matting | ViTMatte-B | PPM-100, AIM-500, Transparent-460 |
| [dis/](dis/README.md) | Dichotomous image segmentation | DINOv3-B, MAE-L | DIS5K (DIS-TE1..4) |
| [sam/](sam/README.md) | Segment Anything (box prompts & AMG) | SAM ViT-H / L / B | DIS5K / custom photos |
| [features/](features/README.md) | Dense feature PCA & fidelity maps | Official DINOv3, HF & timm ViTs | Any high-resolution photo |

For vision-language model (VLM) vision-tower integrations (**Qwen3-VL-4B**, **Qwen3-VL-8B**, **GLM-4.6V-Flash**,
**Kimi-VL-A3B**), see [meros/integrations/vlm/](../meros/integrations/vlm/) and
[docs/integrations/vlm.md](../docs/integrations/vlm.md).
