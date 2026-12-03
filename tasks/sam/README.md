# Segment Anything

The SAM image encoder is a ViTDet-style backbone: most blocks attend inside 14 × 14 windows and four global blocks
attend over the whole image. At high resolution the global blocks dominate the encoder cost. MEROS replaces the
attention of the global blocks only; the window blocks, the neck, the prompt encoder, the mask decoder and the weights
are unchanged. The integration is `meros/integrations/sam.py`, described in
[docs/integrations/vitmatte_sam.md](../../docs/integrations/vitmatte_sam.md).

| File | Purpose |
|---|---|
| `segment_everything.py` | Official `SamAutomaticMaskGenerator` with MEROS at high resolution; saves the mask overlay |
| `box_prompt.py` | Box-prompted masks on images with ground-truth masks; mIoU and boundary IoU for exact attention and MEROS |

## Dependencies

In addition to the packages of the main installation:

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
pip install opencv-python
```

The official checkpoints (`sam_vit_h_4b8939.pth`, `sam_vit_l_0b3195.pth`, `sam_vit_b_01ec64.pth`) are downloaded on
first use, or passed with `--checkpoint`.

## Segment everything

```bash
python tasks/sam/segment_everything.py --image photo.jpg
python tasks/sam/segment_everything.py --image photo.jpg --model vit_l --size 2048 --crop-layers 2 --out masks.png
```

| Item | Value |
|---|---|
| Photo | resized to a long side of 4096 px if larger (`--long-side`) |
| Mask generator | official `SamAutomaticMaskGenerator`, `crop_n_layers` 2 (1 + 4 + 16 crops), 32 × 32 points per crop |
| Thresholds | `pred_iou_thresh` 0.86, `stability_score_thresh` 0.92, `min_mask_region_area` 100 |
| Encoder input | 2048 px per crop (`--size`), set with `set_resolution` |
| Precision | FP32 weights, encoder under BF16 autocast, decoder in FP32 |
| MEROS | r = 8, sampling seed 17 |

Without `--image` the script uses the sample photo of the segment-anything repository.

## Box prompts

```bash
python tasks/sam/box_prompt.py --data /path/DIS5K/DIS-VD --size 2048 --r 8
python tasks/sam/box_prompt.py --data /path/DIS5K/DIS-VD --model vit_l --size 4096 --r 8
```

`--data` is a folder with images in `im/` and binary masks of the same file stem in `gt/`, as in every split of
[DIS5K](https://github.com/xuebinqin/DIS):

```
DIS-VD/
  im/*.jpg
  gt/*.png
```

| Item | Value |
|---|---|
| Encoder input | S × S with S a multiple of 256 (`--size`); official resize of the long side to S and padding |
| Prompt | one box per image: the tight box of all mask pixels > 128, inclusive maxima |
| Decoder | `multimask_output=False`; mask = logits > 0 at the original image size |
| Precision | FP32 weights, encoder under BF16 autocast, prompt encoder and decoder in FP32 |
| IoU | intersection over union with the mask > 128, at the original resolution |
| Boundary IoU | IoU of the two boundary bands; band width = 0.02 × image diagonal (at least 1 px) |
| Aggregation | mean over images, × 100 |
| MEROS | r ∈ {2, 4, 8}, sampling seed 17 |

Images with an empty mask are skipped.

## Encoder time

Both scripts print the image-encoder time per call at the chosen input size in ms: the median over 20 calls, measured
with CUDA events, with BF16 encoder weights and batch 1. Exact attention is the official encoder forward. At a 4096 px
input that forward needs a 16 × 65,536 × 65,536 score tensor, so `apply_exact_chunked_sam` is used for exact attention
there, also for the masks of `box_prompt.py`. MEROS is replayed with `SamEncoderGraph`.
