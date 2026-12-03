# Installation

MEROS is a pure-Python package: its kernels are written in Triton and in NVIDIA's CuTe DSL and are compiled
just-in-time on first use. Nothing needs to be built at install time. The distribution is called `meros-attention`;
the import name is `meros`.

## 1. Tested environment

Every number in the paper was produced with this stack:

| Component | Version |
|---|---|
| OS | Linux x86-64 (Rocky / RHEL 9) |
| Python | 3.12.13 |
| PyTorch | 2.10.0, CUDA 12.9 build (`torch.version.cuda == "12.9"`) |
| Triton | 3.6.0 (the version PyTorch 2.10 pins) |
| NVIDIA CuTe DSL | `nvidia-cutlass-dsl==4.8.0` (with `nvidia-cutlass-dsl-libs-cu12==4.8.0`, `cuda-bindings==13.4.3`; Blackwell only) |
| NVIDIA driver | 580.173.02 (paper), 610.57.04 (also tested) |
| transformers / timm | 5.19.0 / 1.0.25 (model integrations, examples) |

| GPU | Compute capability | MEROS kernel paths | Status |
|---|---|---|---|
| NVIDIA B300 | 10.3 (`sm_103`) | `sm100_128`, `sm100_64`, `tma_multislot`, `tma_r8`, `generic` | tested, paper measurements |
| NVIDIA H200 / H100 | 9.0 (`sm_90`) | `tma_multislot`, `tma_r8`, `generic` | tested, paper measurements (H200) |
| NVIDIA B200 | 10.0 (`sm_100`) | same as B300 | expected to work, not measured |
| other CUDA GPUs (A100, L40, RTX ...) | 8.x | `generic` | functional, not tuned |
| CPU | – | `reference` (PyTorch) | functional, slow |

The fast paths need BF16 (or FP16 for the Triton paths) activations and head dimension 64 (Blackwell) or 64 / 128 (Hopper).
Other head dimensions (e.g. 72, 80) and FP32 run on the `generic` Triton kernel.

## 2. Install

```bash
# 1. a fresh environment
python3.12 -m venv meros-env && source meros-env/bin/activate      # or: conda create -n meros python=3.12
pip install --upgrade pip

# 2. PyTorch 2.10 and the matching torchvision, built for CUDA 12.9 (brings Triton 3.6.0). Install torchvision here:
#    if a later step pulls the newest torchvision from PyPI, pip upgrades PyTorch with it.
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu129

# 3. MEROS (from the repository root)
pip install -e .                       # core: Hopper / generic / reference paths
pip install -e ".[blackwell]"          # + the Blackwell CuTe DSL kernel (B200 / B300)
pip install -e ".[models,test]"        # + transformers / timm for the examples, pytest
pip install -e ".[tasks]"              # + scipy / scikit-image / opencv / matplotlib for tasks/
pip install pysodmetrics               # only for tasks/dis/eval.py (DIS5K metrics)
pip install git+https://github.com/facebookresearch/segment-anything.git                 # only for the official SAM models

# 4. check
python -m meros                        # lists the kernel paths on your GPU and checks each one against FP64
pytest -q                              # unit tests (GPU tests are skipped without a GPU)
```

`python -m meros` should end with `all available paths ok`. On a B300 it prints a line for `tma_multislot`, `sm100_128`,
`sm100_64`, (`tma_r8` at r = 8) and `generic` for each r.

Triton compiles a small launcher with the system C compiler on first use. If no `gcc` / `cc` is on `PATH` (some cluster
nodes), point `CC` to one, e.g. `export CC=/path/to/gcc` from a compiler module.

### Blackwell notes

* **CuTe DSL.** `pip install -e ".[blackwell]"` installs `nvidia-cutlass-dsl==4.8.0`. The kernel was written against this
  version; other versions are not guaranteed to compile it. Without the package MEROS still runs on Blackwell through the
  Triton paths (slower: the CuTe kernel is the one that reaches the paper's Blackwell speeds).
* **`cuda-bindings`.** `cuda-bindings` 13.x needs a driver that supports CUDA 13 (R580 or newer). With an older driver,
  install `pip install "cuda-bindings>=12.8,<13"`.
* **Triton's `ptxas` for `sm_103`.** The PyPI Triton wheel bundles a Blackwell `ptxas`. If you use a Triton build
  without it (e.g. some conda builds) and see `Cannot find ptxas-blackwell` or `ptxas fatal: Value 'sm_103a' is not
  defined`, point Triton to a CUDA >= 12.9 `ptxas`:
  ```bash
  pip install "nvidia-cuda-nvcc-cu12==12.9.*"
  export TRITON_PTXAS_BLACKWELL_PATH=$(python -c "import nvidia.cuda_nvcc, os; print(os.path.join(os.path.dirname(nvidia.cuda_nvcc.__file__), 'bin', 'ptxas'))")
  ```
* **`cuda.h` not found** when Triton compiles its launcher inside a virtualenv on top of a conda Python: set
  `TRITON_CUDART_PATH=$CONDA_PREFIX/targets/x86_64-linux/include` (any directory that contains `cuda.h`).

## 3. Models used in the paper

| Family | Where to get it | MEROS entry point |
|---|---|---|
| DINOv3 ViT-B/16, ViT-L/16 | official repo `facebookresearch/dinov3` (`torch.hub`), weights from Meta (gated) | `meros.apply_meros` (fused-RoPE path) |
| DINOv3 (Hugging Face) | `facebook/dinov3-vitb16-pretrain-lvd1689m` (gated: accept the license on the model page) | `meros.apply_meros` (SDPA path) |
| DINOv2 B / L | `facebook/dinov2-base`, `facebook/dinov2-large` | `meros.apply_meros` |
| MAE B / L | `facebook/vit-mae-base`, `facebook/vit-mae-large` (load with `mask_ratio=0.0`) | `meros.apply_meros` |
| SigLIP 2 B / L | `google/siglip2-base-patch16-256`, `google/siglip2-large-patch16-256` (vision tower) | `meros.apply_meros` |
| DeiT III B / L | timm `deit3_base_patch16_224.fb_in22k_ft_in1k`, `deit3_large_patch16_224.fb_in22k_ft_in1k` | `meros.apply_meros` |
| Depth Anything V2-L | official repo `DepthAnything/Depth-Anything-V2`, checkpoint `depth_anything_v2_vitl.pth` | `meros.apply_meros` (DINOv2 encoder) |
| MoGe-3 ViT-G | official repo `microsoft/MoGe`, `Ruicheng/moge-3-vitg` | `meros.apply_meros` (DINOv2 encoder) |
| ViTMatte-B | `hustvl/vitmatte-base-composition-1k` | `meros.apply_meros` |
| SAM ViT-H / L | official `segment-anything` checkpoints | `meros.apply_meros` |
| Qwen3-VL-4B / -8B, GLM-4.6V-Flash, Kimi-VL-A3B | Hugging Face | `meros.apply_meros` (vision tower) |

For kernel path details and manual selection see [KERNELS.md](KERNELS.md). For downstream task runners see [tasks/README.md](../tasks/README.md).

## 4. Environment variables

| Variable | Effect |
|---|---|
| `MEROS_PATH` | force a kernel path for every `MerosOp` created with `path="auto"` (e.g. `tma_multislot`) |
| `MEROS_AUTOTUNE=0` | disable Triton autotuning of the TMA kernels (fixed 64 x 64 tiles; deterministic, slower) |
| `TRITON_CACHE_DIR` | where Triton caches compiled kernels (default `~/.triton/cache`) |
