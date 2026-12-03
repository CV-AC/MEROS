# ViTMatte and Segment Anything

ViTMatte and the SAM v1 image encoder are ViTDet-style backbones. Most of their blocks attend inside 14 × 14 windows.
A few global blocks attend over the whole image, and those dominate the cost at high resolution. MEROS replaces only
the global blocks. The window blocks, the convolutional stream, the necks, the decoders and the weights are unchanged.

| Model | Library | Global blocks replaced | Heads × head dim |
|---|---|---|---|
| ViTMatte-S / -B (`hustvl/vitmatte-*`) | Hugging Face `transformers` (`VitMatteForImageMatting`) | 2, 5, 8, 11 | 6 × 64 / 12 × 64 |
| SAM ViT-H | official `segment_anything`, or `transformers` (`SamModel`, `facebook/sam-vit-huge`) | 7, 15, 23, 31 | 16 × 80 |
| SAM ViT-L | official `segment_anything`, or `transformers` (`facebook/sam-vit-large`) | 5, 11, 17, 23 | 16 × 64 |
| SAM ViT-B | official `segment_anything`, or `transformers` (`facebook/sam-vit-base`) | 2, 5, 8, 11 | 12 × 64 |

## Installation

ViTMatte and the transformers SAM models need `transformers`. The official SAM models need the `segment_anything`
package:

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
```

## What each replaced block computes

A replaced block keeps its own `qkv` and `proj` layers. In between, it calls the generic MEROS kernel
(`meros.kernels.generic.GenericMeros`). Each patch query attends to two sets of keys under one softmax:

- its own 16 × 16-patch window, exactly;
- the far field, through the fixed sample of block `i`, `make_indices(grid, i, heads, r, seed)`. Each sampled key has
  weight r, applied as `log r` on its logit.

Both models carry a decomposed relative-position bias:

`q·R_h[row(q) − row(k)] + q·R_w[col(q) − col(k)]`

The bias terms are built with the model's own `get_rel_pos`, using the same einsums as the original code. The kernel adds
the bias to every key it reads, both near and sampled, so the bias is not approximated.

The kernel handles any head dimension. For d = 80 (SAM ViT-H) it uses a 64-channel main part plus a 16-channel tail.

## Usage

### ViTMatte

```python
import numpy as np
import torch
from PIL import Image
from transformers import VitMatteForImageMatting, VitMatteImageProcessor
from meros.integrations.vitdet import SIZE_DIVISOR, apply_meros_vitdet

model = VitMatteForImageMatting.from_pretrained("hustvl/vitmatte-base-composition-1k").cuda().eval()   # FP32 weights
processor = VitMatteImageProcessor.from_pretrained("hustvl/vitmatte-base-composition-1k")
handle = apply_meros_vitdet(model, r=8, seed=17)

image = Image.open("photo.jpg").convert("RGB")
trimap = np.array(Image.open("trimap.png").convert("L"))     # 0 background, 255 foreground, other values unknown
h, w = trimap.shape
inputs = processor(images=image, trimaps=trimap, size_divisor=SIZE_DIVISOR, return_tensors="pt").to("cuda")  # pad to 256 px
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    alpha = model(**inputs).alphas[0, 0, :h, :w]              # crop the padding away
handle.remove()                                               # back to the original model
```

`apply_exact_chunked_vitdet(model)` runs exact attention in chunks of 1024 queries. It uses SDPA with the bias as an
additive mask, so it computes the same function as the original block. Use it where the original block, which materialises the full
attention matrix, does not fit in memory.

### SAM

```python
import numpy as np
import torch
from PIL import Image
from segment_anything import SamAutomaticMaskGenerator, SamPredictor, sam_model_registry
from meros.integrations.sam import SamEncoderGraph, apply_meros_sam, set_resolution

sam = sam_model_registry["vit_h"](checkpoint="sam_vit_h_4b8939.pth").cuda().eval()
set_resolution(sam, 2048)                 # call before creating SamPredictor / SamAutomaticMaskGenerator
handle = apply_meros_sam(sam, r=8, seed=17)
predictor = SamPredictor(sam)
image = np.asarray(Image.open("photo.jpg").convert("RGB"))
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    predictor.set_image(image)            # encoder in BF16 autocast
predictor.features = predictor.features.float()               # decoder in FP32

# Fastest encoder path: BF16 weights + get_rel_pos cache + whole-encoder CUDA graph
inp = torch.as_tensor(predictor.transform.apply_image(image), device="cuda").permute(2, 0, 1).contiguous()[None]
x = sam.preprocess(inp.float()).to(torch.bfloat16)            # [1, 3, S, S], normalised and padded
sam.image_encoder.to(torch.bfloat16)
graph = SamEncoderGraph(sam, x)
embedding = graph()                       # graph(new_x) copies a new input into the static input buffer first
```

`set_resolution(sam, S)` adapts a SAM model built for 1024 px to an S × S encoder input. It interpolates `pos_embed`
bicubically from the original FP32 table, and `get_rel_pos` resizes the global blocks' bias tables itself. It also
updates the size fields that `SamPredictor`, `SamAutomaticMaskGenerator` and the prompt encoder read.

`apply_exact_chunked_sam(sam)` is the exact reference with the original arithmetic, computed in chunks of query rows.
Use it where the official forward does not fit: ViT-H at 4096 px needs a 16 x 65,536 x 65,536 score tensor.

`RelPosCache` exists because the original `get_rel_pos` indexes a CUDA table with a CPU index tensor, and a CUDA graph
cannot capture that copy. The cache serves the same values, computed once, which makes the encoder capturable.

### SAM in Hugging Face transformers

The same functions accept `SamModel` and `SamVisionModel`; `is_hf_sam(model)` tells which kind a model is. The
transformers processor resizes and pads to 1024 px by default. Passing it to `set_resolution` updates the resize and pad
size, the prompt-coordinate normalisation and the mask-input size (S / 4) together with the model.

```python
import torch
from PIL import Image
from transformers import SamModel, SamProcessor
from meros.integrations.sam import apply_meros_sam, set_resolution

model = SamModel.from_pretrained("facebook/sam-vit-huge").cuda().eval()
processor = SamProcessor.from_pretrained("facebook/sam-vit-huge")
set_resolution(model, 2048, processor=processor)
handle = apply_meros_sam(model, r=8, seed=17)

image = Image.open("photo.jpg").convert("RGB")
inputs = processor(images=image, input_boxes=[[[100, 150, 900, 800]]], return_tensors="pt").to("cuda")   # x0, y0, x1, y1
with torch.no_grad():
    with torch.autocast("cuda", dtype=torch.bfloat16):
        embeddings = model.get_image_embeddings(inputs["pixel_values"])
    outputs = model(image_embeddings=embeddings.float(), input_boxes=inputs["input_boxes"], multimask_output=False)
masks = processor.image_processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"].cpu(),
                                                     inputs["reshaped_input_sizes"].cpu())
```

For the CUDA-graph path, cast `model.vision_encoder` to BF16 and pass `inputs["pixel_values"]` in BF16 to
`SamEncoderGraph(model, x)`.

## Constraints

- **Input size.** The token grid must be a multiple of 16 on both sides (patch 16), so the image must be a multiple of
  256 px.
  - ViTMatte: pass `size_divisor=256` to the processor; its default of 32 is not enough. The padded tokens take part in
    attention.
  - SAM: `set_resolution(sam, S)` with S ∈ {1024, 2048, 3072, 4096, …}.
- **Budget.** r ∈ {2, 4, 8}. With r = 1, `apply_*` leaves the model unchanged. The default sampling seed is 17.
- **dtype.** BF16: FP32 weights under BF16 autocast, or BF16 weights for the CUDA-graph encoder. FP16 and FP32 also run.
- **CUDA graph.** Capture with BF16 weights, not under autocast. The graph output is a static buffer that every replay
  overwrites.
- **Not supported.** `output_attentions=True` (ViTMatte) raises an error. The kernel is forward-only, so training through
  it is not supported.
- **Hardware.** NVIDIA GPUs with compute capability sm_80 or newer.

## Speed

The speed-up grows with the input size: at high resolution the global blocks dominate the encoder, at 1024 px they are a
small part of it.
