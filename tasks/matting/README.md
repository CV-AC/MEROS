# High-resolution image matting (ViTMatte)

Native-resolution image matting with the official **ViTMatte-B** (`hustvl/vitmatte-base-composition-1k`) on
**PPM-100**, **AIM-500** and **Transparent-460**.

MEROS replaces only the four global attention blocks (`2, 5, 8, 11`) of the ViTDet backbone while computing the exact
decomposed relative-position bias in-kernel for every key read; windowed blocks, the convolutional detail stream and
the decoder stay unchanged. See [docs/integrations/vitmatte_sam.md](../../docs/integrations/vitmatte_sam.md).

| File | Purpose |
|---|---|
| `infer.py` | Single image + trimap demo: exact chunked attention vs MEROS, latency and peak memory |
| `eval.py` | Dataset evaluation (PPM-100, AIM-500, Transparent-460): SAD, MSE (`10⁻³`), Grad, Conn, latency and peak GB |
| `metrics.py` | Standard Composition-1k matting metrics inside the trimap unknown region (`trimap == 128`) |

## Dependencies

```bash
pip install scipy scikit-image transformers
```

## Single image

```bash
python tasks/matting/infer.py --image photo.jpg --trimap trimap.png --r 8
```

## Evaluation

Arrange the dataset with `image/` (or `original/` / `merged/`), `alpha/` (or `matte/` / `mask/`) and `trimap/` folders
sharing file stems (or pass `--image-dir`, `--alpha-dir`, `--trimap-dir`):

```bash
python tasks/matting/eval.py --data /path/PPM-100 --r 2 4 8 --out ppm100.json
python tasks/matting/eval.py --data /path/AIM-500 --r 2 4 8 --out aim500.json
python tasks/matting/eval.py --data /path/Transparent-460 --r 2 4 8 --out transparent460.json
```

Protocol (matching Table 5 of the paper):

* Inputs are padded with `VitMatteImageProcessor(..., size_divisor=256)` so the token grid is a multiple of 16 × 16
  patches; the predicted alpha is cropped back to the original image size.
* FP32 weights under BF16 autocast (`torch.inference_mode()`), native resolution, one forward per image.
* `exact` uses `apply_exact_chunked_vitdet` (mathematically equivalent query-chunked SDPA, preventing OOM on 4K–30 MP
  images); pass `--include-orig` to also attempt the unmodified full-matrix attention.
* Each image runs 1 warm-up call + 3 CUDA-event timed calls (median); total speedup is exact total time divided by
  MEROS total time, and peak memory is the largest per-image peak reserved GPU memory.
