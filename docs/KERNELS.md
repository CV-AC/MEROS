# Dense Kernels Guide

MEROS ships custom dense GPU kernels for NVIDIA Blackwell and Hopper GPUs alongside a portable Triton kernel and a
differentiable PyTorch reference. Every kernel computes the exact same mathematical operator on the exact same frozen
far-field samples (`meros/indices.py`), differing only in hardware tiling and data movement.

## Available Kernel Paths

| Path | Hardware | Implementation | Supported dtypes & head dims | Notes |
|---|---|---|---|---|
| `sm100_128` | NVIDIA Blackwell (`sm_100` / `sm_103`, B200 / B300) | CuTe DSL (`meros/kernels/sm100/`) | BF16, `d = 64`, 6, 12, 16 or 20 heads | KV tile 128; highest throughput at 2K–8K |
| `sm100_64` | NVIDIA Blackwell (`sm_100` / `sm_103`, B200 / B300) | CuTe DSL (`meros/kernels/sm100/`) | BF16, `d = 64`, 6, 12, 16 or 20 heads | KV tile 64; strong at 1K and small grids |
| `tma_multislot` | NVIDIA Hopper & Blackwell (`sm_90+`, H100 / H200 / B200 / B300) | Triton + 5-D TMA (`meros/kernels/tma_multislot.py`) | BF16 / FP16, `d ∈ {64, 128}` | Supports `r ∈ {2, 4, 8}`, any head count |
| `tma_r8` | NVIDIA Hopper & Blackwell (`sm_90+`) | Triton + 5-D TMA (`meros/kernels/tma_r8.py`) | BF16 / FP16, `d ∈ {64, 128}` | Specialized two-slot `r = 8` kernel |
| `generic` | Any CUDA GPU (`sm_80+`) | Triton (`meros/kernels/generic.py`) | BF16 / FP16 / FP32, any `d`, any softmax scale | Also supports decomposed relative-position bias (ViTMatte, SAM) and non-power-of-two head dims (e.g. 72, 80) |
| `reference` | CPU / CUDA | PyTorch SDPA (`meros/reference.py`) | Any dtype & head dim | Differentiable; automatically selected under autograd |

**Cross-frame attention (Depth Pro 2 video streaming).** `meros.kernels.cross_frame.CrossFrameMeros` runs MEROS over a
key-value cache of several frames: the query's 16×16 window in every cached frame and the prefix are exact, the rest of
every cached frame is read through that frame's far sample. Paths, picked automatically in this order:

| Path | Hardware | Implementation |
|---|---|---|
| `sm100` | NVIDIA Blackwell (`sm_100` / `sm_103`) | The `sm100` CuTe DSL kernel once per cached frame, merged with the per-frame log-sum-exp (`meros/kernels/sm100/cross_frame.py`); BF16, `d = 64` |
| `tma` | NVIDIA Hopper & Blackwell (`sm_90+`) | Triton + TMA (`meros/kernels/cross_frame.py`); BF16 / FP16, `d ∈ {64, 128}` |
| `generic` | Any CUDA GPU (`sm_80+`) | Triton (`meros/kernels/cross_frame.py`) |
| `reference` | CPU / CUDA | Dense FP64 definition (small shapes) |

See [`depth_pro_2/`](../depth_pro_2/README.md) for the model integration.

> **Global tokens & RoPE.** On fast paths (`sm100_*`, `tma_*`), global queries (CLS / registers) execute exact
> attention on a concurrent CUDA side stream (`meros/kernels/special.py`). For official DINOv3 models, rotary
> embeddings are applied through a fused Triton RoPE kernel (`meros/kernels/rope.py`).

## Using the Dense Kernels

### 1. Automatic selection (recommended)

By default (`path="auto"`), MEROS automatically selects and caches the fastest verified kernel path for your GPU,
input shape, head layout, and budget `r`:

```python
import torch, meros

# Drop-in on any supported model
handle = meros.apply_meros(model, r=8)                  # path="auto" by default

# Or call the dense operator directly on post-RoPE q, k, v [B, H, S + rows*cols, D]
op = meros.MerosOp(grid=(128, 128), num_special=5, layer=0, r=8)
out = op(q, k, v)
```

Inspect which kernel path was chosen and view the selection report:

```python
print(handle.last_paths())              # e.g. ['sm100_128'] on B300 or ['tma_multislot'] on H200
print(meros.chosen_paths())             # cached shape -> path mapping
print(meros.path_selection_report())    # per-path verification & selection summary
```

### 2. Selecting a specific kernel path

Pass `path=` explicitly or set the `MEROS_PATH` environment variable:

```python
# Explicitly request a kernel path
handle = meros.apply_meros(model, r=8, path="tma_multislot")
out = meros.meros_attention(q, k, v, grid=(128, 128), num_special=5, layer=0, r=8, path="sm100_128")
```

```bash
# Override path="auto" globally for the process
MEROS_PATH=tma_multislot python benchmarks/bench_backbone.py --hf facebook/dinov2-base --sizes 2240
```

Check which fast paths apply to a given tensor shape on your current GPU:

```python
print(meros.candidate_paths(q, r=8, special=5))
```

### 3. Whole-forward CUDA graphs

Each MEROS layer launches a small sequence of dense GPU kernels (sample gather, patch-query attention, optional side-stream
global-token attention). Capturing the forward pass into a CUDA graph removes host launch overhead:

```python
x = torch.randn(1, 3, 4096, 4096, device="cuda", dtype=torch.bfloat16)
with torch.no_grad():
    # CUDAGraphRunner warms up eagerly (compiling & selecting the kernel path) before capture
    runner = meros.CUDAGraphRunner(lambda: model.forward_features(x)["x_norm_patchtokens"])
    for batch in images:
        x.copy_(batch)
        feats = runner()                # clone if you keep multiple outputs across replays
```

Never capture a CUDA graph before running at least one eager warm-up pass for that shape (`CUDAGraphRunner` handles
this automatically).

### 4. Releasing shared buffers and controlling autotuning

* **Free shared Blackwell buffers / reset cache** when switching between models or image resolutions:
  ```python
  meros.reset()
  ```
* **Deterministic Triton tile config** (disable Triton autotune search; uses fixed 64 × 64 tiles):
  ```bash
  MEROS_AUTOTUNE=0 python ...
  ```
* **Pre-seeded configs**: `meros/kernels/tuned_configs.json` ships pre-tuned Triton TMA configurations for common
  high-resolution shapes so warm-up stays fast.

## Tensor Contract

All dense kernels expect:

1. `q, k, v` of shape `[B, H, S + N, D]` (arbitrary strides supported), **after** the model's own position encoding
   (absolute, RoPE, 2D RoPE) and QK-norm.
2. `S` global tokens (CLS, registers) placed **first**, followed by `N = rows × cols` patch tokens in raster order.
3. Both `rows` and `cols` divisible by `16` (each window is `16 × 16 = 256` patches; pad inputs with
   `meros.pad_to_multiple(x, 16 * patch)` or resize depth inputs with `fit_to_grid`).
4. No causal mask or dropout; default softmax scale `D ** -0.5` for fast paths (`generic` supports custom scales and
   decomposed relative-position bias).

## Verifying Kernels on Your GPU

Run the built-in self-check to validate every available dense kernel path on your GPU against the FP64 mathematical
definition:

```bash
python -m meros
```

Expected output ends with `all available paths ok`. On Blackwell (`sm_103`), this validates `tma_multislot`,
`sm100_128`, `sm100_64`, `tma_r8` (`r = 8`), and `generic`; on Hopper (`sm_90`), it validates `tma_multislot`,
`tma_r8`, and `generic`.
