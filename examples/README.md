# Examples

| Script | What it shows |
|---|---|
| `operator_quickstart.py` | MEROS on q / k / v: kernel path and check against the FP64 definition |
| `backbone_features.py` | DINOv3 / Hugging Face / timm backbone on a real image: latency, feature cosine to exact attention, PCA map |
| `depth_native.py` | Depth Anything V2 or MoGe-3 (official code) at native resolution: encoder time, depth difference, depth maps |

Run any script with `--help` for its options. All scripts download public weights on first use (Hugging Face hub,
official checkpoints), except DINOv3, whose checkpoint is distributed by Meta on request: pass its path with `--weights`.

For full downstream task pipelines (semantic segmentation, depth estimation, image matting, DIS5K, SAM, and dense feature maps), see [`tasks/README.md`](../tasks/README.md).
