# MEROS tutorial

This tutorial goes from a single attention call to a full high-resolution backbone running at the paper's speed.
Install first ([INSTALL.md](INSTALL.md)) and check your GPU with `python -m meros`.

* [1. What MEROS computes](#1-what-meros-computes)
* [2. The operator](#2-the-operator)
* [3. Patching a pretrained backbone](#3-patching-a-pretrained-backbone)
* [4. Input sizes and padding](#4-input-sizes-and-padding)
* [5. Choosing r and the seed](#5-choosing-r-and-the-seed)
* [6. Running at full speed: CUDA graphs and path selection](#6-running-at-full-speed-cuda-graphs-and-path-selection)
* [7. Dense prediction heads, batches, memory](#7-dense-prediction-heads-batches-memory)
* [8. Fine-tuning through MEROS](#8-fine-tuning-through-meros)
* [9. Other architectures](#9-other-architectures)
* [10. Adding a model](#10-adding-a-model)
* [11. Troubleshooting](#11-troubleshooting)

## 1. What MEROS computes

For one head with patch queries on a `rows x cols` grid and `S` special tokens (CLS, registers) placed first:

* the **near field** of a patch query is the 16 x 16-patch window that contains it (256 keys), computed exactly;
* the **special tokens** are computed exactly;
* the **far field** (every other patch) is read through a fixed sample: in every 4 x 4 cell, the 16 positions form 8 pairs
  mirrored through the cell center; the layer / head / cell keeps the first `8 / r` pairs of a random pair order drawn once.
  Each far key is therefore kept with probability `1/r` and weighted by `r` (`log r` is added to its logit);
* everything above shares **one softmax**:

$$o_i=\frac{\sum_{j\in\text{near}\cup\text{special}}e^{s_{ij}}v_j+r\sum_{j\in\text{far sample}}e^{s_{ij}}v_j}{\sum_{j\in\text{near}\cup\text{special}}e^{s_{ij}}+r\sum_{j\in\text{far sample}}e^{s_{ij}}},\qquad s_{ij}=\frac{q_i^\top k_j}{\sqrt{d}}$$

* the special-token queries attend to all keys exactly.

The far sums are unbiased (Horvitz–Thompson), their error bound halves each time the image side doubles, and because the
sample does not depend on the input, all 256 queries of a window share it: every window is one dense attention pass.
At 2048 px a patch query reads 2,277 of 16,389 keys at r = 8 (7.2x fewer).

## 2. The operator

```python
import torch, meros

B, H, D, S = 1, 12, 64, 5                     # ViT-B/16 head layout, CLS + 4 registers
rows = cols = 128                            # 2048 px / patch 16
q, k, v = (torch.randn(B, H, S + rows * cols, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))

out = meros.meros_attention(q, k, v, grid=(rows, cols), num_special=S, layer=0, r=8)   # [B, H, S + N, D]
```

* `q`, `k`, `v` are the tensors that would go into `scaled_dot_product_attention`, i.e. **after** the model's own q/k
  normalization and rotary / absolute position encoding. MEROS never re-applies position information: every key keeps its
  original position.
* `layer` selects the layer's frozen sample (each layer and head has its own). Use the real layer index when you patch a
  model by hand, so that you reproduce the paper's samples.
* `meros.MerosOp(grid, num_special, layer, r, seed, path)` is the object behind the function; keep one per layer.

Check it against the definition. The FP64 oracle needs O(T^2) memory, so use a small grid:

```python
rows = cols = 64                                                       # 1024 px
q, k, v = (torch.randn(B, H, S + rows * cols, D, device="cuda", dtype=torch.bfloat16) for _ in range(3))
out = meros.meros_attention(q, k, v, grid=(rows, cols), num_special=S, layer=0, r=8)
ix = meros.make_indices((rows, cols), layer=0, heads=H, r=8)
ref = meros.dense_fp64_reference(q, k, v, grid=(rows, cols), num_special=S, r=8, sample_indices=ix)
print(((out.double() - ref).norm() / ref.norm()).item())               # small: BF16 rounding only
```

## 3. Patching a pretrained backbone

`meros.apply_meros(model, r)` replaces the global self-attention of every block, in place, without touching the weights.
It returns a handle; `handle.remove()` restores the original model.

### DINOv3 (official repository, main paper model)

```python
import torch, meros

model = torch.hub.load("facebookresearch/dinov3", "dinov3_vitb16", weights="<path or URL of dinov3_vitb16 .pth>")
model = model.cuda().to(torch.bfloat16).eval()

handle = meros.apply_meros(model, r=8)               # fused RoPE + MEROS kernel in every block
x = torch.randn(1, 3, 2048, 2048, device="cuda", dtype=torch.bfloat16)   # normalized image
with torch.no_grad():
    feats = model.forward_features(x)["x_norm_patchtokens"]           # [1, 128*128, 768]
```

For the official DINOv3 code MEROS replaces `SelfAttention.compute_attention`: q and k are rotated by a fused Triton
RoPE kernel, then the MEROS operator runs. This is exactly the deployment path behind the paper's DINOv3 numbers. The
Hugging Face port of DINOv3 also works (next section), but it applies RoPE with separate PyTorch operations, which
MEROS does not remove; use the official model for the highest speed.

### Hugging Face and timm models

```python
from transformers import AutoModel
model = AutoModel.from_pretrained("facebook/dinov2-large", attn_implementation="sdpa").cuda().to(torch.bfloat16).eval()
handle = meros.apply_meros(model, r=4)
x_2240 = torch.randn(1, 3, 2240, 2240, device="cuda", dtype=torch.bfloat16)    # 2240 = 16 * 14 * 10
with torch.no_grad():
    out = model(pixel_values=x_2240).last_hidden_state

x = torch.randn(1, 3, 2048, 2048, device="cuda", dtype=torch.bfloat16)

model = AutoModel.from_pretrained("facebook/vit-mae-large", mask_ratio=0.0)      # MAE: no masking
handle = meros.apply_meros(model.cuda().to(torch.bfloat16).eval(), r=8)
out = model(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state   # token order is kept automatically

siglip = AutoModel.from_pretrained("google/siglip2-base-patch16-256").vision_model   # pass the vision tower
handle = meros.apply_meros(siglip.cuda().to(torch.bfloat16).eval(), r=8)
out = siglip(pixel_values=x, interpolate_pos_encoding=True).last_hidden_state

import timm
deit = timm.create_model("deit3_large_patch16_224.fb_in22k_ft_in1k", pretrained=True, dynamic_img_size=True)
handle = meros.apply_meros(deit.cuda().to(torch.bfloat16).eval(), r=4)
```

For these models MEROS intercepts the `scaled_dot_product_attention` call made inside each visual self-attention module
(found automatically: modules with `qkv`, `q_proj / k_proj / v_proj` or `query / key / value`, excluding pooling heads
and text towers). Calls of
SDPA anywhere else are untouched. Hugging Face models are switched to `attn_implementation="sdpa"`.

`model(...)` must receive the image tensor (`pixel_values` or the first positional argument), or the patch embedding must
see it: MEROS reads the grid size `(H / patch, W / patch)` from it on every forward, so one patched model handles any
input size that satisfies section 4.

## 4. Input sizes and padding

The grid of patches must be a multiple of 16 in both directions: the image side must be a multiple of `16 * patch`
pixels (256 px for patch 16, 224 px for patch 14). Pad at the bottom / right:

```python
x = meros.pad_to_multiple(x, 16 * 16)      # zero padding of the normalized image
```

The padded tokens take part in attention (as in the exact model); crop the prediction afterwards.
Non-square inputs are fine (e.g. 2304 x 4096). For tiled inference, pick tiles that are multiples of `16 * patch`.

## 5. Choosing r and the seed

| r | keys read per patch query at 2048 px (patch 16, 5 special tokens) | trade-off |
|---|---|---|
| 2 | 8,325 of 16,389 | most accurate |
| 4 | 4,293 of 16,389 | balanced |
| 8 | 2,277 of 16,389 | fastest |

* Higher resolution makes MEROS both faster and more accurate (the far-field error falls roughly by half per doubling
  of the side), so use larger r at higher resolution. Below ~1024 px the gain is small: the far field is small.
* `r = 1` is exact attention (the model is left unchanged).
* Models without register tokens (e.g. DINOv2 without registers, CLIP) can develop a few high-norm patch tokens that
  attract much of the attention. A far field concentrated on such tokens is the hard case for sampling: prefer r = 2 or
  the variant with registers (e.g. `facebook/dinov2-with-registers-large`).
* The sample is fixed per `(seed, layer, head, cell)`; `seed=17` is the default. Different seeds are
  independent deployments, not an ensemble.
* MEROS is training-free: the head of a dense-prediction model is the one trained on exact features.

## 6. Running at full speed: CUDA graphs and path selection

MEROS turns one attention call into a few short launches (sample gather, special queries on a side stream, the MEROS
kernel; on Blackwell also a pack / scatter). Whole-forward CUDA graphs remove the launch overhead; all speed numbers in the
paper replay the whole backbone from a graph:

```python
x = torch.randn(1, 3, 4096, 4096, device="cuda", dtype=torch.bfloat16)     # static input buffer
with torch.no_grad():
    runner = meros.CUDAGraphRunner(lambda: model.forward_features(x)["x_norm_patchtokens"])
    for image in images:                     # same shape every time
        x.copy_(image)
        feats = runner()                     # replay; `feats` is overwritten by the next replay -> clone if needed
```

`CUDAGraphRunner` first runs the function eagerly a few times. The first eager call of an input shape:

1. builds the layer samples (pure Python, cached per process; slower for very large grids),
2. compiles the kernels (Triton / CuTe DSL JIT, cached on disk by Triton),
3. **selects the fastest kernel path**: every applicable path (`sm100_128`, `sm100_64`, `tma_multislot`, `tma_r8`) is run,
   checked against `tma_multislot` (paths that disagree by > 5 % are rejected) and timed from a CUDA graph (median of 10
   calls). The choice is cached per input shape and shared by all layers.

Inspect or override the choice:

```python
print(handle.last_paths())                # e.g. ['sm100_128']
print(meros.path_selection_report())      # timing table of every selection
handle.remove()
handle = meros.apply_meros(model, r=8, path="tma_multislot")   # force a path; or export MEROS_PATH=tma_multislot
```

Never capture a graph before the eager warm-up of that shape: MEROS raises an error instead of autotuning during capture.
Without graphs MEROS still works (eager); graphs matter most for small inputs.

Measure speed on your own GPU with `benchmarks/bench_backbone.py` ([BENCHMARK.md](BENCHMARK.md)). For a detailed guide to all dense GPU kernels (`sm100_128`, `sm100_64`, `tma_multislot`, `tma_r8`, `generic`) and manual path control, see [KERNELS.md](KERNELS.md).

## 7. Dense prediction heads, batches, memory

* MEROS keeps every token and returns features on the full grid, so any existing head (linear, DPT, UPerNet, Mask2Former
  pixel decoder, ...) runs unchanged on top. Complete training and evaluation pipelines for six downstream tasks live under [`tasks/`](../tasks/README.md).
* Batches > 1 work on every path (the sample is shared by all images). Each new batch size / input shape triggers one
  more warm-up (compile, path choice).
* Memory: MEROS needs the packed far samples (N/r keys per head) and, on Blackwell, one packed copy of q/k/v shared by all
  layers; peak memory stays close to that of exact flash attention.
  `meros.reset()` frees the shared Blackwell buffers and forgets path choices (e.g. when switching models).

## 8. Fine-tuning through MEROS

Under autograd (`torch.is_grad_enabled()` and a tensor that requires grad) every `MerosOp` automatically uses the
differentiable PyTorch reference, which computes the same operator (same samples, same weights) with SDPA calls per
window. It is slower than the inference kernels but exact in its gradients, so you can fine-tune a head or LoRA adapters
*through* MEROS and then deploy with the fast kernels (merge LoRA weights into the base weights first).

## 9. Other architectures

The same call works for every supported model; `meros.apply_meros` picks the integration from the model type
(`meros.find_adapter(model).name` tells which one):

```python
handle = meros.apply_meros(sam, r=8)            # segment_anything Sam: global blocks, relative-position bias in-kernel
handle = meros.apply_meros(vitmatte, r=8)       # transformers VitMatteForImageMatting
handle = meros.apply_meros(qwen3_vl, r=8)       # vision tower of Qwen3-VL (also GLM-4.6V, Kimi-VL)
```

| Adapter | Models | Notes |
|---|---|---|
| `vit` | Hugging Face and timm ViTs: DINOv2, DINOv3, MAE, ViT, CLIP, SigLIP, EVA-02, DeiT III, Depth Anything, ... | intercepts SDPA inside each attention layer |
| `dinov3` | official DINOv3 | fused RoPE + MEROS kernel |
| `dinov2` | official DINOv2 code: DINOv2 (torch.hub), Depth Anything V2, MoGe-1/2/3 | replaces the encoder blocks' attention forward |
| `sam` | Segment Anything image encoder | global blocks only; head dim 80 via the generic kernel |
| `vitdet` | ViTMatte / ViTDet backbones | global blocks only; relative-position bias added to every read key |
| `vlm` | Qwen3-VL, GLM-4.6V, Kimi-VL | vision tower only |

Model-specific options (input sizes, tuning, CUDA graphs) are described in
[integrations/depth.md](integrations/depth.md), [integrations/vitmatte_sam.md](integrations/vitmatte_sam.md) and
[integrations/vlm.md](integrations/vlm.md).

## 10. Adding a model

MEROS can replace any bidirectional softmax attention whose tokens are `[S special tokens | rows x cols patches in raster
order]` and whose position information is already in q / k (or in an additive bias):

```python
class MyAttention(nn.Module):
    def forward(self, x, grid):                       # x: [B, S + rows*cols, C]
        B, T, C = x.shape
        H = self.num_heads
        D = C // H
        S = T - grid[0] * grid[1]                     # special tokens come first
        q, k, v = self.qkv(x).reshape(B, T, 3, H, D).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q, k)                         # the model's own position handling
        if grid not in self.meros_ops:                 # self.meros_ops = {} in __init__; one MerosOp per grid
            self.meros_ops[grid] = meros.MerosOp(grid, num_special=S, layer=self.layer_index, r=8)
        out = self.meros_ops[grid](q, k, v)            # [B, H, T, D]
        return self.proj(out.transpose(1, 2).reshape(B, T, C))
```

Requirements: grid multiple of 16, special tokens first, no attention mask, default softmax scale `D ** -0.5` for the
fast paths (other scales use the `generic` kernel), no dropout. Windowed or local-attention layers should be left alone:
MEROS targets global attention. Tokens in a different order (e.g. merge-order in Qwen-VL) must be permuted to raster order
around the call (see `meros.integrations.vlm`).

To make `meros.apply_meros` handle a new architecture, register an adapter: a predicate that recognises the model and a
function that patches it and returns an object with `remove()`:

```python
import types

def is_my_vit(model):
    return type(model).__name__ == "MyViT"

def apply_to_my_vit(model, r, seed, **kwargs):
    originals = []
    for i, block in enumerate(model.blocks):
        attn = block.attn
        attn.meros_ops = {}
        attn.layer_index = i
        originals.append((attn, attn.forward))
        attn.forward = types.MethodType(my_meros_forward, attn)   # like MyAttention.forward above, with r and seed

    class Handle:
        def remove(self):
            for attn, forward in originals:
                attn.forward = forward
    return Handle()

meros.register_adapter("my_vit", is_my_vit, apply_to_my_vit, priority=10)
handle = meros.apply_meros(model, r=8)
```

Adapters are tried in decreasing priority (built-in model-specific adapters 20–30, the generic `vit` adapter 0);
`meros.adapters()` lists them.

## 11. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `patch grid ... must be a multiple of 16` | pad the image to a multiple of `16 * patch` px (section 4) |
| `run the model once eagerly with this input shape before CUDA-graph capture` | warm up each new shape eagerly (`CUDAGraphRunner` does it) |
| only `generic` for your model on a Hopper / Blackwell GPU | dtype not bf16 / fp16, or head dim not 64 / 128 (Blackwell kernel: bf16, head dim 64, 6, 12, 16 or 20 heads); check `meros.candidate_paths(q, r, S)` |
| `sm100_*` missing in `python -m meros` on Blackwell | install the Blackwell extra: `pip install -e ".[blackwell]"` |
| `Cannot find ptxas-blackwell` | see INSTALL.md, Blackwell notes |
| much slower than exact attention | autograd is on: run under `torch.no_grad()` / `torch.inference_mode()` or call `model.requires_grad_(False)`; with gradients MEROS uses the differentiable PyTorch reference |
| slower than expected at 1K–2K | run from a CUDA graph (section 6); eager launch overhead dominates small inputs |
| features differ slightly between runs with autotuning | Triton may pick another tile on a new machine; `MEROS_AUTOTUNE=0` fixes the tiles |
| `MEROS was applied to N attention layers ..., but none of them called ...scaled_dot_product_attention` | the model computes attention without SDPA (explicit `q @ k^T`, xFormers, a custom kernel); use its adapter (e.g. `dinov2` for Depth Anything V2 / MoGe) or register one (section 10) |
| `MEROS: attention mask / causal ... not supported` | the patched module called SDPA with a mask: MEROS targets bidirectional global attention without masks |
