# Feature visualisation

Final patch features of a pretrained ViT on a high-resolution image, with exact attention and with MEROS.

```bash
# official DINOv3: a local clone of github.com/facebookresearch/dinov3 (or internet access) and the checkpoint
python tasks/features/visualize.py --dinov3 dinov3_vitb16 --dinov3-repo /path/dinov3 \
    --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth --image photo.jpg --side 4096 --r 8
# Hugging Face and timm models download their weights on first use
python tasks/features/visualize.py --hf facebook/dinov2-with-registers-large --image photo.jpg --side 2240 --r 4
python tasks/features/visualize.py --timm deit3_large_patch16_224.fb_in22k_ft_in1k --image photo.jpg --side 2048
```

The DINOv3 checkpoints are distributed by Meta on request; pass the file with `--weights`. The Hugging Face and timm
paths need `transformers` or `timm`. The script also needs `numpy` and `Pillow`.

## What the script does

1. The long side of the image is resized to `--side` px, which must be a multiple of 16 x the patch size (256 px for
   patch 16, 224 px for patch 14). The other side is padded to the next such multiple; the padded patches are cropped
   from the feature maps.
2. The model runs once with exact attention and once after `meros.apply_meros(model, r)`, both in BF16.
3. A PCA basis with three components is fitted on the features of exact attention (SVD of the centred features). The
   colour range of each component is its 1 % to 99 % quantile range, again on exact attention. The features of MEROS
   are projected on the same basis and mapped with the same range, so the two maps can be compared colour by colour.
4. The difference to exact attention is reported as
   - relative L2: `||F_meros - F_exact|| / ||F_exact||` over the whole map,
   - cosine: mean cosine similarity per patch,
   - the median and the 95th percentile of the relative L2 error per patch.

The output `photo.meros_r<r>_features.png` holds three maps side by side: PCA of exact attention, PCA of MEROS, and
`1 - cosine similarity` per patch in grey (black = 0, white = `--cos-max`, default 0.1). `--zoom` sets the number of
output pixels per patch.
