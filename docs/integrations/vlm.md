# MEROS in VLM Vision Towers

`meros.integrations.vlm` provides drop-in MEROS acceleration for the vision encoders of four high-resolution
vision-language models:

* **Qwen3-VL-4B-Instruct** (`qwen3_vl`)
* **Qwen3-VL-8B-Instruct** (`qwen3_vl`)
* **GLM-4.6V-Flash** (`glm4v`)
* **Kimi-VL-A3B-Instruct** (`kimi_vl`)

Only the global self-attention inside the **vision encoder** is replaced. Patch embeddings, 2D RoPE, MLPs,
projectors/mergers, and the language model remain completely unchanged.

```bash
pip install -e ".[models,vlm]"
```

## Supported Models

Validated with **transformers 5.19.0** (`torch 2.10`, `triton 3.6.0`, BF16, NVIDIA Hopper / Blackwell). Other
`transformers` versions raise an error unless `allow_untested_transformers=True`, since token ordering and vision
encoder internals depend on the upstream implementation.

| Family | Supported Models | Replaced Blocks | Integration Mechanism |
|---|---|---|---|
| `qwen3_vl` | `Qwen/Qwen3-VL-4B-Instruct`, `Qwen/Qwen3-VL-8B-Instruct` | All (24 / 27) | Single merge-order ↔ raster permutation per encoder call + MEROS per block; optional CUDA graph (`graph=True`) |
| `glm4v` | `zai-org/GLM-4.6V-Flash` | All 24 | Registered `transformers` attention function with per-layer raster remap |
| `kimi_vl` | `moonshotai/Kimi-VL-A3B-Instruct` | All 27 | Per-layer entries in the remote `VL_VISION_ATTENTION_FUNCTIONS` table (load via `load_kimi_vl`) |

All four models run on MEROS's portable Triton dense kernel (`meros.kernels.generic.GenericMeros`), which natively
handles arbitrary head dimensions (`d = 64` for Qwen3-VL-4B, `d = 72` for Qwen3-VL-8B and Kimi-VL-A3B, `d = 128` for
GLM-4.6V-Flash).

## Usage

### Qwen3-VL-4B / Qwen3-VL-8B and GLM-4.6V-Flash

```python
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from meros.integrations.vlm import apply_meros_vlm, build_inputs

model_id = "Qwen/Qwen3-VL-8B-Instruct"            # or Qwen/Qwen3-VL-4B-Instruct, zai-org/GLM-4.6V-Flash
model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
).cuda().eval()
processor = AutoProcessor.from_pretrained(model_id)

image = Image.open("photo.jpg").convert("RGB")
inputs, info = build_inputs(model, processor, image, "Describe the scene in detail.")

with apply_meros_vlm(model, r=8):                 # r in {2, 4, 8} or {layer_idx: r}
    out = model.generate(**inputs, max_new_tokens=64)
```

### Kimi-VL-A3B

```python
from PIL import Image
from meros.integrations.vlm import apply_meros_vlm, build_inputs, load_kimi_vl

model, processor = load_kimi_vl("moonshotai/Kimi-VL-A3B-Instruct")
image = Image.open("photo.jpg").convert("RGB")
inputs, info = build_inputs(model, processor, image, "Describe the scene in detail.")

with apply_meros_vlm(model, r=8):
    out = model.generate(**inputs, max_new_tokens=64)
```

> `load_kimi_vl` registers legacy cache compatibility helpers on the `transformers` `Cache` classes for the current
> process; run Kimi-VL in a separate process from other models.

### Options

`apply_meros_vlm(model, r, seed=17, **kwargs)` (and the family-specific `apply_meros_qwen3_vl`, `apply_meros_glm4v`,
`apply_meros_kimi_vl`) supports:

* `layers=[...]`: replace only the listed vision encoder block indices.
* `tune=True`: per-shape Triton launch-config sweep verified bit-identical to the default config.
* `graph=True` (Qwen3-VL only): capture the vision encoder block stack as a CUDA graph per input shape.
* `handle.set_grid(rows, cols)`: pre-build operators for a known grid shape before the first call.

### Pre-Built Index Table (Recommended for Large Images)

Building far-field indices on the fly for very large grids takes a few seconds on first use. Precompute the compact
index table once (64 MB on disk):

```bash
python -m meros.integrations.vlm.index_table      # stored in $MEROS_INDEX_CACHE (default ~/.cache/meros/index_tables)
```

## Constraints

* **Grid alignment**: patch grid sides must be multiples of 16 (`256 px` for Qwen3-VL patch 16; `224 px` for GLM-4.6V
  and Kimi-VL patch 14). `build_inputs(..., mp="native")` pads bottom/right with the processor's mean colour;
  `mp=<float>` resizes within a megapixel cap while preserving aspect ratio.
* **Images only**: video inputs (`t > 1`) are not supported.
* **Kimi-VL grid limit**: MoonViT rejects ≥ 512 patches per side (`7168 px`); `build_inputs` caps at 4 MP by default.
* **Inference only**: forward-only Triton kernel (no autograd).
