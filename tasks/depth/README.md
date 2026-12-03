# Monocular depth and 3D point maps

MEROS in the DINOv2 encoders of **Depth Anything V2** and **MoGe-3**, at native image resolution. Only the global
self-attention of the encoder blocks changes; the DPT head of Depth Anything V2 and the neck, heads and refiner of MoGe
run unchanged. See [docs/integrations/depth.md](../../docs/integrations/depth.md) for the integration API.

| Script | Purpose |
|---|---|
| `infer.py` | Single image: side-by-side depth with exact attention vs MEROS, plus encoder & end-to-end latency |
| `eval.py` | Middlebury 2014 and ETH3D: AbsRel, RMSE, delta1 and encoder time for exact attention and MEROS |
| `align.py` | Self-contained affine depth (weighted L1) and disparity (least squares) alignment and metrics |
| `pointmap.py` | Back-project aligned depth + camera intrinsics into a coloured binary PLY and oblique view |

## Models

Clone the official repository and pass its path with `--repo` (or install it into your environment):

* **Depth Anything V2**: `git clone https://github.com/DepthAnything/Depth-Anything-V2` (checkpoint
  `depth_anything_v2_vitl.pth` from `depth-anything/Depth-Anything-V2-Large`).
* **MoGe**: `git clone https://github.com/microsoft/MoGe` (`--weights Ruicheng/moge-3-vitg`, `--moge-version v3`).

## Single image

```bash
python tasks/depth/infer.py --model dav2 --repo /path/Depth-Anything-V2 \
    --weights /path/depth_anything_v2_vitl.pth --image photo.jpg --r 8
python tasks/depth/infer.py --model moge --repo /path/MoGe \
    --weights Ruicheng/moge-3-vitg --image photo.jpg --r 8
```

The input is resized with antialiased bilinear interpolation to the nearest multiple of `224 px` (`16 × 14 px` patches).
`photo.<model>_meros_r8.png` places exact attention on the left and MEROS on the right.

## Datasets

* **Middlebury 2014** (<https://vision.middlebury.edu/stereo/data/scenes2014/>): 23 scenes (`<scene>/{im0.png,disp0.pfm,calib.txt}`).
  Depth is `baseline * fx / (disp0 + doffs) / 1000` (valid range `[0.01, 10.0]` m).
* **ETH3D** (<https://www.eth3d.net/datasets>): undistorted DSLR images + float32 depth maps of the 13 training scenes
  (`<scene>/images/dslr_images_undistorted/*.JPG` and `<scene>/ground_truth_depth/dslr_images/*.JPG`, valid range `[0.01, 80.0]` m).

## Evaluation

```bash
python tasks/depth/eval.py --model dav2 --repo /path/Depth-Anything-V2 --weights /path/depth_anything_v2_vitl.pth \
    --dataset middlebury --data /path/middlebury2014 --r 2 4 8 --out dav2_middlebury.json
python tasks/depth/eval.py --model moge --repo /path/MoGe --weights Ruicheng/moge-3-vitg \
    --dataset eth3d --data /path/eth3d --limit 10 --r 2 4 8 --out moge_eth3d.json
```

Protocol (matching Table 7 and Appendix Table 10 of the paper):

* **Input grids**: Middlebury uses the nearest multiple of `224 px` per side (up to 29,952 tokens); ETH3D uses a fixed
  `288 × 448` grid (`4032 × 6272 px`, 129,024 tokens, transposed for portrait images).
* **Precision**: Depth Anything V2 runs its encoder under BF16 autocast and its DPT head in FP32; MoGe-3 runs
  `enable_mixed_precision(torch.bfloat16)` (BF16 encoder, FP32 neck/heads, `refine_steps=3`) with strip-wise evaluation
  of large replicate-padded 3×3 convolutions for 6K inputs.
* **Alignment & metrics**: predictions are bilinearly resized to the GT grid; Depth Anything V2 uses closed-form float64
  least squares in inverse depth (`1 / GT`), MoGe uses robust weighted-L1 affine alignment in depth (`1 / GT` weights on
  up to `64 × 64` anchors). Reports AbsRel (%), RMSE (m) and δ₁ (%).
* **Encoder timing**: batch 1, 1 warm-up call + 3 timed calls per image wrapped around the ViT encoder call with CUDA
  events (median per image; MEROS replays the encoder from a CUDA graph).

## 3D point maps

```bash
python tasks/depth/eval.py --model moge --repo /path/MoGe --weights Ruicheng/moge-3-vitg \
    --dataset middlebury --data /path/middlebury2014 --r 8 --save out
python tasks/depth/pointmap.py --depth out/Adirondack-perfect_meros_r8.npz \
    --image /path/middlebury2014/Adirondack-perfect/im0.png
```
