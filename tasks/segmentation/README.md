# High-resolution semantic segmentation

Training-free acceleration of frozen pretrained vision transformers on four high-resolution segmentation benchmarks:
**UAVid**, **Cityscapes**, **DeepGlobe** and **URUR** (17 settings across seven ViT backbones, plus DINOv2-B).

One linear `1 × 1` convolution head is trained per `(backbone, dataset)` on frozen exact-attention features and reused
unchanged for exact attention and MEROS (`r ∈ {2, 4, 8}`).

| File | Purpose |
|---|---|
| `datasets.py` | Loaders and exact label/palette decoders for UAVid, Cityscapes, DeepGlobe and URUR |
| `models.py` | Uniform frozen backbone wrapper for DINOv3-B, DINOv2-B, MAE-B/L, DeiT III-B/L and SigLIP 2-B/L |
| `train_head.py` | Train the linear head on frozen exact-attention features at native scale |
| `eval.py` | Evaluate exact attention and MEROS across tiles, padded canvases or native rectangular inputs |

## Datasets

| Dataset | Classes | Val images | Native size | Supported layouts |
|---|---:|---:|---|---|
| **UAVid** | 8 | 70 | 3840 × 2160 / 4096 × 2160 | `uavid_{train,val}/seq*/{Images,Labels}/*.png` or `{images,masks}/{train,val}/*.png` |
| **Cityscapes** | 19 | 500 | 2048 × 1024 | `leftImg8bit/` + `gtFine/`, or official zip archives |
| **DeepGlobe** | 6 | 161 | 2448 × 2448 | `train/*_{sat.jpg,mask.png}` (deterministic 80 / 20 sorted split) |
| **URUR** | 8 | 280 | 5120 × 5120 | `{train,val}/{image,label}/*.png` |

## Commands

Train the linear head once per `(model, dataset)` on exact features:

```bash
python tasks/segmentation/train_head.py --dataset uavid --data /path/UAVid \
    --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth --out heads/dinov3_b_uavid.pt

python tasks/segmentation/train_head.py --dataset cityscapes --data /path/cityscapes \
    --model mae_l --out heads/mae_l_cityscapes.pt
```

Evaluate exact attention and MEROS (`r = 2, 4, 8`; pass `--seeds 17 29 43` to average over the paper's three seeds):

```bash
python tasks/segmentation/eval.py --protocol uavid_tiles2048 --data /path/UAVid \
    --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
    --head heads/dinov3_b_uavid.pt --r 2 4 8 --seeds 17 29 43

python tasks/segmentation/eval.py --protocol urur_native --data /path/URUR \
    --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
    --head heads/dinov3_b_urur.pt --r 2 4 8 --seeds 17 29 43
```

## Protocols

| `--protocol` | Dataset | Input mode | Geometry |
|---|---|---|---|
| `uavid_tiles2048` | UAVid | Overlapping tiles | 2048 × 2048, stride 1024 |
| `cityscapes_tiles1024` | Cityscapes | Overlapping tiles | 1024 × 1024, stride 512 |
| `deepglobe_tiles2048` | DeepGlobe | Overlapping tiles | 2048 × 2048, stride 1024 |
| `deepglobe_canvas2560` | DeepGlobe | Padded square canvas | 2560 × 2560 |
| `deepglobe_native` | DeepGlobe | Native full image | padded to 16 × patch |
| `urur_tiles2048` | URUR | Overlapping tiles | 2048 × 2048, stride 1024 |
| `urur_tiles4096` | URUR | Overlapping tiles | 4096 × 4096, stride 2048 |
| `urur_canvas5120` | URUR | Padded square canvas | 5120 × 5120 |
| `urur_native` | URUR | Native full image | 5120 × 5120 |

For whole-backbone latency on the same tile and canvas shapes, run `benchmarks/bench_backbone.py` (see
[docs/BENCHMARK.md](../../docs/BENCHMARK.md)).
