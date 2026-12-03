# Measuring Speed

MEROS provides end-to-end speed measurement for **whole vision backbones** (dense feature extraction) and for every
**downstream visual perception task**. All measurements use a single dedicated GPU, batch size 1, and BF16 unless
noted otherwise.

* **Exact attention** is the unmodified model's own attention (PyTorch SDPA / FlashAttention-2 for BF16).
* **MEROS** uses `meros.apply_meros(model, r)` (automatic path selection once per shape; see [KERNELS.md](KERNELS.md))
  and replays the forward pass through `meros.CUDAGraphRunner`.

## Whole-Backbone Feature Extraction (`benchmarks/bench_backbone.py`)

`benchmarks/bench_backbone.py` reproduces the whole-backbone throughput table across 14 ViTs and resolutions from 1K to
8K:

```bash
# Official DINOv3 (facebookresearch/dinov3)
python benchmarks/bench_backbone.py --dinov3 dinov3_vitb16 --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth --sizes 1024 2048 4096 8192

# Hugging Face ViTs (DINOv2, MAE, SigLIP 2, CLIP)
python benchmarks/bench_backbone.py --hf facebook/dinov2-base --sizes 1120 2240 4256 8288
python benchmarks/bench_backbone.py --hf facebook/vit-mae-large --sizes 1024 2048 4096
python benchmarks/bench_backbone.py --hf google/siglip2-base-patch16-256 --sizes 2048 4096

# timm ViTs (DeiT III, EVA-02)
python benchmarks/bench_backbone.py --timm deit3_large_patch16_224.fb_in22k_ft_in1k --sizes 2048 4096
```

Protocol:

* Random BF16 input at batch 1, three randomized rounds (rebuilding each method fresh each round).
* Warm-up calls: 10 (≤ 2560 px), 5 (< 6144 px), 2 (≥ 6144 px).
* Timed calls via CUDA events: ≥ 20 calls and ≥ 2 s (< 6144 px), or ≥ 3 calls (≥ 6144 px).
* Reports median latency (ms), speedup over exact attention, chosen kernel path, and mean patch-feature cosine
  similarity to exact attention.

## Real-Image Feature Speed & Visual Fidelity (`examples/backbone_features.py`)

Measure exact vs MEROS feature extraction latency and PCA fidelity on any real image:

```bash
python examples/backbone_features.py --hf facebook/dinov2-with-registers-large --image photo.jpg --side 2240 --r 8
```

## Downstream Task Timings

Each task directory under [`tasks/`](../tasks/README.md) measures exact vs MEROS latency directly inside the real task
pipeline:

| Task | Command | What is timed |
|---|---|---|
| **Depth estimation** | `python tasks/depth/eval.py ...` / `tasks/depth/infer.py ...` | ViT encoder & end-to-end depth forward (1 warm-up + 3 CUDA-event calls, median) |
| **Image matting** | `python tasks/matting/eval.py ...` / `tasks/matting/infer.py ...` | Full ViTMatte-B native-resolution forward + peak reserved GPU memory (1 warm-up + 3 calls) |
| **Dichotomous segmentation** | `python tasks/dis/eval.py ...` | Per-image backbone forward across DIS-TE1..4 (CUDA events, median) |
| **Segment Anything** | `python tasks/sam/segment_everything.py ...` / `box_prompt.py ...` | SAM image encoder per call at 2048 / 4096 px (exact / chunked exact vs MEROS CUDA graph) |
| **Semantic segmentation** | `benchmarks/bench_backbone.py` on the tile/canvas shape + `tasks/segmentation/eval.py` | Whole-backbone latency on matching tile/canvas/native sizes + mIoU |

## Verification Suite

```bash
python -m meros          # verify every available kernel path against the FP64 definition
pytest -q tests/         # unit tests (indices, reference, kernels, adapters, task metrics)
```
