# Dichotomous image segmentation (DIS5K)

DIS5K asks for a highly accurate binary mask of the main object in a high-resolution photo, including thin structures
such as wires, spokes and meshes. Here a frozen backbone is followed by one linear layer, so the result depends on the
quality of the backbone's patch features at high resolution. The same head is used with exact attention and with MEROS.

| File | Purpose |
|---|---|
| `train_head.py` | Caches exact-attention features of DIS-TR and DIS-VD and trains the linear head |
| `eval.py` | Evaluates exact attention and MEROS on DIS-TE1..4 and reports the backbone time |
| `metrics.py` | The DIS5K metrics (pysodmetrics and the official HCE code) |

## Data

Download DIS5K from the [official repository](https://github.com/xuebinqin/DIS) and keep its folder layout:

```
DIS5K/
  DIS-TR/   im/*.jpg  gt/*.png      3000 images, head training
  DIS-VD/   im/*.jpg  gt/*.png       470 images, epoch selection
  DIS-TE1/  im/*.jpg  gt/*.png       500 images each, test
  DIS-TE2/
  DIS-TE3/
  DIS-TE4/
```

An image and its mask share the file stem.

## Dependencies

In addition to the packages of the main installation:

```bash
pip install pysodmetrics opencv-python scikit-image matplotlib
pip install transformers                                   # MAE-L
git clone https://github.com/xuebinqin/DIS                 # HCE: DIS/IS-Net/hce_metric_main.py
```

HCE is computed by the unmodified official script, passed with `--hce-script`. Without it the other five metrics are
still reported. The DINOv3 ViT-B/16 checkpoint is distributed by Meta on request and is passed with `--weights`;
MAE-L (`facebook/vit-mae-large`) is downloaded from the Hugging Face hub.

## Commands

Run from the repository root with the package installed (or `PYTHONPATH=.`).

Train the head once per backbone:

```bash
python tasks/dis/train_head.py --data /path/DIS5K --model dinov3_b \
    --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth --cache /path/to/dis_cache/dinov3_b --out heads/dinov3_b
python tasks/dis/train_head.py --data /path/DIS5K --model mae_l --cache /path/to/dis_cache/mae_l --out heads/mae_l
```

The feature cache needs about 90 GB for DINOv3-B and 120 GB for MAE-L. A finished cache is reused.

Evaluate:

```bash
python tasks/dis/eval.py --data /path/DIS5K --model dinov3_b --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth \
    --head heads/dinov3_b/head.pt --size 2048 --r 2 4 8 --hce-script /path/DIS/IS-Net/hce_metric_main.py
python tasks/dis/eval.py --data /path/DIS5K --model mae_l --head heads/mae_l/head.pt --size 1024 --r 8
```

`eval.py` prints the metrics of every test split and their mean over DIS-TE1..4 for exact attention and for each MEROS
budget, together with the median backbone time per image. `--out results.json` stores the numbers and `--save-dir`
the predicted maps.

## Protocol

| Item | Value |
|---|---|
| Backbones | DINOv3 ViT-B/16 (official code), MAE ViT-L/16 (Hugging Face; output of the last block) |
| Input | long side resized to S (PIL bicubic, aspect ratio kept), normalised, zero-padded to a multiple of 256 px |
| Forward | whole image in one forward, batch 1, FP32 weights under BF16 autocast |
| Head | 1x1 convolution (dim → 1) on (f − mean) / std, with the channel statistics of DIS-TR stored as buffers |
| Upsampling | logits × 16 bilinear, cropped to the resized image |
| Prediction | sigmoid, bilinear to the original size, uint8 = round(255 p) |
| Head training | exact-attention features at S = 2048; target = mask resized bilinearly to the resized image, > 127 |
| Loss and optimiser | binary cross-entropy with logits; AdamW, lr 1e-3, weight decay 0, cosine to 0 |
| Schedule | 8 images per step, 20 epochs, seed 0; epoch with the highest DIS-VD max F-measure |
| Metrics | max F-measure (β² = 0.3), weighted F-measure, MAE, S-measure, mean E-measure, HCE (relax 5, ε 2.0) |
| Metric resolution | original image size, official masks; mean over DIS-TE1..4 of the per-split values |
| MEROS | budget r ∈ {2, 4, 8}, sampling seed 17 |

One head, trained at 2048 px on exact features, serves every method, budget and input size.

The backbone time is measured with CUDA events around each backbone call and reported as the median over the images.
Exact attention is the model's own forward. MEROS is replayed with `meros.CUDAGraphRunner`.
