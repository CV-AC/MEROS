<div align="center">

# MEROS: The More a ViT Sees, the Less Precise It Needs to Attend

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero_pillars_dark.png">
  <img src="assets/hero_pillars_light.png" width="100%" alt="MEROS: Training-free, hardware-friendly, unbiased attention acceleration for high-resolution ViTs (Drop-In & Training-Free, Universal Across ViTs, Hardware-Friendly, Scales with Resolution)">
</picture>

[Paper (arXiv)](https://arxiv.org/abs/2611.40234) &nbsp;·&nbsp; [Project Page](https://cv-ac.github.io/MEROS/) &nbsp;·&nbsp; [Installation](docs/INSTALL.md) &nbsp;·&nbsp; [Tutorial](docs/TUTORIAL.md) &nbsp;·&nbsp; [Dense Kernels](docs/KERNELS.md) &nbsp;·&nbsp; [Tasks](tasks/README.md) &nbsp;·&nbsp; [Benchmarks](docs/BENCHMARK.md) &nbsp;·&nbsp; [VLM Adapters](docs/integrations/vlm.md)

[![arXiv](https://img.shields.io/badge/arXiv-2611.40234-b31b1b?style=flat-square)](https://arxiv.org/abs/2611.40234)
[![Project Page](https://img.shields.io/badge/Project-Page-1f6feb?style=flat-square)](https://cv-ac.github.io/MEROS/)
![License](https://img.shields.io/badge/License-Apache%202.0-2ea44f?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10%20%7C%20CUDA%2012.9-ee4c2c?style=flat-square)
![GPU](https://img.shields.io/badge/GPU-Blackwell%20%7C%20Hopper%20%7C%20CUDA-76b900?style=flat-square)

</div>

---

## Method Overview

<p align="center">
  <a href="https://cv-ac.github.io/MEROS/assets/videos/meros_intro_4k60.mp4" title="Play MEROS 4K60 Method Overview Video (Fullscreen)">
    <img src="assets/meros_intro_poster_play.jpg" width="100%" alt="MEROS 4K60 Method Overview Video: click to play in fullscreen">
  </a>
</p>

<p align="center">
  <em>Click above to play the full <strong>4K 60 fps</strong> method overview directly in your browser (supports fullscreen), or watch it on the <a href="https://cv-ac.github.io/MEROS/#intro-video">Project Page</a>.</em>
</p>

---

## Attention Speedup Across Resolutions (1K to 8K)

On DINOv3-B running on NVIDIA B300, **MEROS speeds up global self-attention by 4.04× at 1K and up to 24.8× at 8K over FlashAttention-2**, while relative attention error drops from **0.180 at 1K to 0.027 at 8K**:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/operator_speedup_dark.png">
    <img src="assets/operator_speedup_light.png" width="100%" alt="MEROS r=2, 4, 8 attention speedup from 1K to 8K over FlashAttention-2 (up to 24.8x) alongside decreasing relative attention error (0.180 to 0.027) on NVIDIA B300">
  </picture>
</p>

<div align="center">
<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="left">Attention Method</th>
      <th colspan="5" align="center">Speedup over FlashAttention-2 · DINOv3-B · B300</th>
    </tr>
    <tr>
      <th align="center">1K (1024²)</th>
      <th align="center">2K (2048²)</th>
      <th align="center">4K (4096²)</th>
      <th align="center">6K (6144²)</th>
      <th align="center">8K (8192²)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">Exact FlashAttention-4</td>
      <td align="center">1.26×</td>
      <td align="center">2.61×</td>
      <td align="center">2.97×</td>
      <td align="center">2.98×</td>
      <td align="center">2.94×</td>
    </tr>
    <tr>
      <td align="left"><strong>MEROS <code>r = 2</code></strong></td>
      <td align="center">2.30×</td>
      <td align="center">4.80×</td>
      <td align="center">6.08×</td>
      <td align="center">6.26×</td>
      <td align="center">6.05×</td>
    </tr>
    <tr>
      <td align="left"><strong>MEROS <code>r = 4</code></strong></td>
      <td align="center">3.42×</td>
      <td align="center">7.89×</td>
      <td align="center">11.7×</td>
      <td align="center">12.5×</td>
      <td align="center">12.5×</td>
    </tr>
    <tr>
      <td align="left"><strong>MEROS <code>r = 8</code></strong></td>
      <td align="center"><strong>4.04×</strong></td>
      <td align="center"><strong>11.0×</strong></td>
      <td align="center"><strong>21.0×</strong></td>
      <td align="center"><strong>23.5×</strong></td>
      <td align="center"><strong>24.8×</strong></td>
    </tr>
  </tbody>
</table>
</div>

---

## Native 4K Video Depth Estimation

On native **4K video** on one NVIDIA H200, **MEROS runs Depth Pro 2 H+ at 1.13 FPS, compared with 0.20 FPS for FlashAttention-2**, achieving a **5.7× speedup** with similar AbsRel relative to exact depth. Both panels play on the **same video timeline** with no fast-forward.

<p align="center">
  <img src="assets/demo_depth_4k_street.gif" width="100%" alt="Native 4K City Street Traffic Video Depth on a synchronized timeline: MEROS r=8 (1.13 FPS, 0.88 s/frame) runs at 5.7x higher frame rate than Exact FlashAttention-2 (0.20 FPS, 5.03 s/frame) on NVIDIA H200">
</p>

<details>
<summary><b>More 4K / 8K video depth comparisons:</b> 4K Motocross Jump (MEROS vs. FlashAttention-2) &amp; 8K Foliage / 4K Motocross zoom crops vs. PISA &amp; NATTEN</summary>

<p align="center">
  <img src="assets/demo_depth_4k_motocross.gif" width="100%" alt="Native 4K Motocross Video Depth on a synchronized timeline: MEROS r=8 (1.15 FPS, 0.87 s/frame) runs at 5.7x higher frame rate than Exact FlashAttention-2 (0.20 FPS, 4.98 s/frame) on NVIDIA H200">
</p>

<p align="center">
  <img src="assets/demo_depth_8k_detail.jpg" width="100%" alt="8K Botanical Foliage and 4K Motocross zoom-in depth comparison across Exact, MEROS r=8, PISA 0.1, and NATTEN k48">
</p>

> In the 8K foliage and 4K motocross zoom crops, **MEROS `r=8` matches exact depth at 3.7× to 5.7× speedup**. **PISA `0.1`** flattens overlapping leaves and drops the distant forest, while **NATTEN `k48`** loses global depth scale at 64%–85% AbsRel.

</details>

---

## 8K Wall-Clock Inference Race (DINOv3-L · 262k Tokens)

To run inference on an **8K** image with **DINOv3-L**, **MEROS `r=8` finishes in 0.96 s, 19.1× faster than FlashAttention-2 (18.43 s).** The patch-feature cosine similarity between MEROS `r=8` and FlashAttention-2 is over **`0.995`**. Vanilla Attention fails with **CUDA OOM** before layer 1:

<p align="center">
  <img src="assets/demo_race_8k_dinov3l.gif" width="100%" alt="8K Wall-Clock Inference Race on frozen DINOv3-L (8192x8192, 262k tokens, NVIDIA B300): MEROS r=8 finishes in 0.96 s vs FlashAttention-2 in 18.43 s (19.1x faster) while Vanilla Attention crashes with CUDA OOM">
</p>

---

## What MEROS Does

* Call `meros.apply_meros(model, r=8)` to speed up any pretrained ViT in place, with no retraining, no weight changes, and no dropped tokens.
* Run native 2K to 8K images and 4K video directly on one GPU instead of tiling, downsampling, or hitting CUDA OOM.
* Keep exact attention on local 16×16 tiles and global tokens while unbiased far-field sampling cuts attention error in half whenever image side length doubles.
* Get **4.04× to 24.8×** faster attention from 1K to 8K and up to **20.2×** faster whole-backbone inference over FlashAttention-2 across 14 pretrained ViTs, backed by dense GPU kernels in CuTe DSL for Blackwell, Triton TMA for Hopper, and Triton for general CUDA GPUs. See [docs/KERNELS.md](docs/KERNELS.md).

---

## Multi-Task High-Resolution Visual Comparisons

<details>
<summary><kbd><b>Click to Expand</b></kbd> &nbsp;MEROS offers significantly faster inference for high-resolution visual tasks: run up to <b>7.3× faster</b> at the same input resolution with near-identical quality, or unlock up to <b>9× more pixels</b> in equal or less time to recover fine detail and raise accuracy.</summary>

### Faster Inference at the Same Resolution

<p align="center">
  <img src="assets/results_same_res.jpg" width="100%" alt="Faster inference at the same resolution on NVIDIA H200 across 6K Depth Anything V2-L on ETH3D (7.33x faster, AbsRel 2.80% to 2.93%), 6K MoGe-3 ViT-G on ETH3D (6.75x faster, AbsRel 3.44% to 3.46%), and native-resolution ViTMatte-B alpha matting on AIM-500 (2.09x faster and 4.9x lower SAD than trained MEMatte-B)">
</p>

### Higher Resolution and Accuracy in Equal or Less Time

<p align="center">
  <img src="assets/results_same_time.jpg" width="100%" alt="Higher resolution and accuracy in equal or less time on NVIDIA H200 across DINOv3-L Seattle dense features (9x more pixels, 27% faster), DINOv3-L fine-grained statue surface query (9x more pixels, 16% faster), SAM ViT-H 4K bicycle spokes (+11.3 B-IoU), DINOv3-B 4K UAVid segmentation (+5.0 mIoU), and SAM ViT-H UHRSD salient object segmentation (+27.7 B-IoU)">
</p>

### More Native-Resolution Examples

<p align="center">
  <img src="assets/qualitative.png" width="100%" alt="Qualitative results at native resolution across ETH3D 6K depth and 3D point maps, Cityscapes segmentation, and PPM-100 / Transparent-460 matting">
</p>

</details>

---

## Method

<p align="center">
  <img src="assets/method.png" width="100%" alt="MEROS method overview">
</p>

In high-resolution ViTs, attention peaks near each query patch, but **72%–90% of the softmax mass spreads thinly across distant tokens**. Dropping distant tokens throws away that mass; averaging distant keys into centroids underestimates the softmax normalizer by Jensen's inequality. MEROS instead splits keys for each patch query $i$ into three sets: its $16\times16$ **local tile** $\mathcal{L}_i$, the **global tokens** $\mathcal{G}$ such as CLS and registers, and the **far field** $\mathcal{F}_i$. It computes $\mathcal{L}_i$ and $\mathcal{G}$ exactly and estimates $\mathcal{F}_i$ with a fixed stratified sample $J$ drawn once per `(seed, layer, head)`. Every $4\times4$ far cell keeps $8/r$ center-reflected antithetic key pairs, weighted by $r$ through a $+\log r$ logit offset inside one standard softmax:

$$\hat{o}_i = \frac{A_{\mathcal{L}_i} + A_{\mathcal{G}} + r \sum_{j \in J \cap \mathcal{F}_i} e^{s_{ij}} v_j}{Z_{\mathcal{L}_i} + Z_{\mathcal{G}} + r \sum_{j \in J \cap \mathcal{F}_i} e^{s_{ij}}}, \qquad s_{ij} = \frac{q_i^\top k_j}{\sqrt{d}}$$

Each far-field key is kept with probability $1/r$ and weighted by $r$, so both numerator and denominator of the far-field sum are **unbiased in expectation**, and center-reflected pairs cancel linear spatial trends inside each $4\times4$ cell. Because cell errors average out across diffuse distant keys, the output error scales as $\sqrt{r / n_{\mathrm{eff}}}$ and **halves whenever image side length doubles**. Global-token queries still attend to every key exactly. Since $J$ does not depend on the input, all 256 queries in a $16\times16$ tile share one compact key/value layout: at 2048 px with $r=8$, that shrinks **16,389 keys down to 2,277**, a 7.2× reduction. The whole tile then runs as **one dense attention kernel** with no per-query search, clustering, or irregular masking, while keeping RoPE and relative position biases unchanged.

---

## Whole-Backbone & Downstream Task Performance

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/backbone_scaling_dark.png">
    <img src="assets/backbone_scaling_light.png" width="100%" alt="Whole-backbone speedup scaling from 1K to 8K on DINOv3-B and across 14 frozen pretrained ViT backbones at 4K and 8K on NVIDIA B300">
  </picture>
</p>

### Whole-Backbone Feature Extraction (DINOv3-B · Batch 1 · BF16 · NVIDIA B300)

On DINOv3-B, **MEROS speeds up the entire forward pass by 2.93× at 1K and up to 19.4× at 8K over FlashAttention-2**, timed with CUDA graphs via `benchmarks/bench_backbone.py`:

<div align="center">
<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="left">Method</th>
      <th colspan="4" align="center">Whole-Backbone Speedup over FlashAttention-2 · DINOv3-B · B300</th>
    </tr>
    <tr>
      <th align="center">1K (1024²)</th>
      <th align="center">2K (2048²)</th>
      <th align="center">4K (4096²)</th>
      <th align="center">8K (8192²)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">Exact FlashAttention-4</td>
      <td align="center">1.10×</td>
      <td align="center">1.77×</td>
      <td align="center">2.51×</td>
      <td align="center">2.80×</td>
    </tr>
    <tr>
      <td align="left"><strong>MEROS <code>r = 2</code></strong></td>
      <td align="center">2.43×</td>
      <td align="center">3.79×</td>
      <td align="center">5.20×</td>
      <td align="center">5.75×</td>
    </tr>
    <tr>
      <td align="left"><strong>MEROS <code>r = 4</code></strong></td>
      <td align="center">2.75×</td>
      <td align="center">4.75×</td>
      <td align="center">8.28×</td>
      <td align="center">11.2×</td>
    </tr>
    <tr>
      <td align="left"><strong>MEROS <code>r = 8</code></strong></td>
      <td align="center"><strong>2.93×</strong></td>
      <td align="center"><strong>5.35×</strong></td>
      <td align="center"><strong>11.6×</strong></td>
      <td align="center"><strong>19.4×</strong></td>
    </tr>
  </tbody>
</table>
</div>

Across **14 pretrained ViT backbones**, MEROS `r = 8` runs **6.41× to 12.4× faster at 4K** and **13.9× to 20.2× faster at 8K** than FlashAttention-2, and **5.0× to 7.1× faster** than FlashAttention-4.

### High-Resolution Downstream Tasks

Without retraining, **MEROS significantly accelerates inference over FlashAttention-2 (FA2) with minimal accuracy change**, generalizing across multiple backbones for depth estimation, segmentation, VQA, and matting.

<div align="center">
<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="left">Task</th>
      <th rowspan="2" align="left">Model &amp; Dataset</th>
      <th rowspan="2" align="center">Metric</th>
      <th align="center">FA2</th>
      <th colspan="2" align="center">MEROS <code>r = 2</code></th>
      <th colspan="2" align="center">MEROS <code>r = 8</code></th>
    </tr>
    <tr>
      <th align="center">Metric</th>
      <th align="center">Metric</th>
      <th align="center">Speedup</th>
      <th align="center">Metric</th>
      <th align="center">Speedup</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td rowspan="3" align="left"><strong>Monocular<br>Depth</strong></td>
      <td align="left">MoGe-3 ViT-G · ETH3D (native 6K)</td>
      <td align="center">AbsRel (%) ↓</td>
      <td align="center">3.26</td>
      <td align="center"><strong>3.26</strong></td>
      <td align="center">2.39×</td>
      <td align="center">3.29</td>
      <td align="center"><strong>6.75×</strong></td>
    </tr>
    <tr>
      <td align="left">Depth Anything V2-L · ETH3D (native 6K)</td>
      <td align="center">AbsRel (%) ↓</td>
      <td align="center">4.64</td>
      <td align="center"><strong>4.66</strong></td>
      <td align="center">2.43×</td>
      <td align="center">4.67</td>
      <td align="center"><strong>7.33×</strong></td>
    </tr>
    <tr>
      <td align="left">Depth Anything V2-L · Middlebury (native)</td>
      <td align="center">AbsRel (%) ↓</td>
      <td align="center">4.07</td>
      <td align="center">4.10</td>
      <td align="center">1.94×</td>
      <td align="center"><strong>4.05</strong></td>
      <td align="center"><strong>3.72×</strong></td>
    </tr>
    <tr>
      <td align="left"><strong>Dichotomous<br>Segmentation</strong></td>
      <td align="left">DINOv3-B · DIS-TE (2048 px)</td>
      <td align="center">F<sub>β</sub><sup>max</sup> ↑</td>
      <td align="center">0.816</td>
      <td align="center"><strong>0.815</strong></td>
      <td align="center">3.79×</td>
      <td align="center">0.809</td>
      <td align="center"><strong>5.35×</strong></td>
    </tr>
    <tr>
      <td rowspan="2" align="left"><strong>Visual QA</strong></td>
      <td align="left">Qwen3-VL-8B · HR-Bench 8K (native)</td>
      <td align="center">Acc. (%) ↑</td>
      <td align="center">67.75</td>
      <td align="center"><strong>68.91</strong></td>
      <td align="center">1.54×</td>
      <td align="center">67.85</td>
      <td align="center"><strong>3.45×</strong></td>
    </tr>
    <tr>
      <td align="left">Kimi-VL-A3B · HR-Bench 8K (4 MP)</td>
      <td align="center">Acc. (%) ↑</td>
      <td align="center">55.25</td>
      <td align="center"><strong>55.93</strong></td>
      <td align="center">7.10×</td>
      <td align="center">55.31</td>
      <td align="center"><strong>8.75×</strong></td>
    </tr>
    <tr>
      <td rowspan="2" align="left"><strong>Image<br>Matting</strong></td>
      <td align="left">ViTMatte-B · PPM-100 (native ~3K)</td>
      <td align="center">SAD ↓</td>
      <td align="center">35.3</td>
      <td align="center"><strong>35.2</strong></td>
      <td align="center">2.23×</td>
      <td align="center">35.5</td>
      <td align="center"><strong>3.78×</strong></td>
    </tr>
    <tr>
      <td align="left">ViTMatte-B · AIM-500 (native)</td>
      <td align="center">SAD ↓</td>
      <td align="center">14.4</td>
      <td align="center"><strong>14.2</strong></td>
      <td align="center">1.98×</td>
      <td align="center">14.6</td>
      <td align="center"><strong>2.63×</strong></td>
    </tr>
    <tr>
      <td rowspan="7" align="left"><strong>Semantic<br>Segmentation</strong></td>
      <td align="left">DINOv3-B · URUR (5120² canvas)</td>
      <td align="center">mIoU ↑</td>
      <td align="center">37.20</td>
      <td align="center"><strong>37.09</strong></td>
      <td align="center">5.53×</td>
      <td align="center">36.79</td>
      <td align="center"><strong>14.0×</strong></td>
    </tr>
    <tr>
      <td align="left">DINOv3-B · URUR (native 5120²)</td>
      <td align="center">mIoU ↑</td>
      <td align="center">22.68</td>
      <td align="center"><strong>22.66</strong></td>
      <td align="center">5.53×</td>
      <td align="center">22.51</td>
      <td align="center"><strong>14.0×</strong></td>
    </tr>
    <tr>
      <td align="left">DINOv3-B · DeepGlobe (2560² canvas)</td>
      <td align="center">mIoU ↑</td>
      <td align="center">62.13</td>
      <td align="center"><strong>62.20</strong></td>
      <td align="center">4.23×</td>
      <td align="center">61.75</td>
      <td align="center"><strong>6.95×</strong></td>
    </tr>
    <tr>
      <td align="left">DINOv2-B · UAVid (2048 px)</td>
      <td align="center">mIoU ↑</td>
      <td align="center">63.67</td>
      <td align="center"><strong>63.62</strong></td>
      <td align="center">3.47×</td>
      <td align="center">63.33</td>
      <td align="center"><strong>5.37×</strong></td>
    </tr>
    <tr>
      <td align="left">DINOv3-B · UAVid (2048 px)</td>
      <td align="center">mIoU ↑</td>
      <td align="center">59.13</td>
      <td align="center"><strong>59.04</strong></td>
      <td align="center">3.79×</td>
      <td align="center">58.80</td>
      <td align="center"><strong>5.35×</strong></td>
    </tr>
    <tr>
      <td align="left">DeiT III-L · UAVid (2048 px)</td>
      <td align="center">mIoU ↑</td>
      <td align="center">55.95</td>
      <td align="center"><strong>55.95</strong></td>
      <td align="center">3.04×</td>
      <td align="center">55.90</td>
      <td align="center"><strong>4.32×</strong></td>
    </tr>
    <tr>
      <td align="left">MAE-L · UAVid (2048 px)</td>
      <td align="center">mIoU ↑</td>
      <td align="center">49.11</td>
      <td align="center"><strong>49.10</strong></td>
      <td align="center">3.03×</td>
      <td align="center">48.98</td>
      <td align="center"><strong>4.25×</strong></td>
    </tr>
  </tbody>
</table>
</div>

---

## Environment & Installation

Pure Python with no C++/CUDA build step. All Triton and CuTe DSL dense kernels compile just-in-time on first use.

| Component | Validated Version |
|---|---|
| OS / Python | Linux x86-64 (Rocky / RHEL 9) · Python 3.12 |
| PyTorch & Triton | `torch==2.10.0`, `torchvision==0.25.0` (CUDA 12.9, ships Triton `3.6.0`) |
| Blackwell CuTe DSL | `nvidia-cutlass-dsl==4.8.0`, `cuda-bindings>=12.8` *(B200 / B300 only)* |
| Model Libraries | `transformers==5.19.0`, `timm==1.0.25` |

```bash
# 1. Create a fresh environment with PyTorch 2.10 (CUDA 12.9)
python3.12 -m venv meros-env && source meros-env/bin/activate
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu129

# 2. Install MEROS (import name: `meros`)
git clone https://github.com/CV-AC/MEROS.git && cd MEROS
pip install -e ".[models]"                 # Hopper (H100/H200) & general CUDA GPUs
pip install -e ".[blackwell,models]"       # + Blackwell CuTe DSL kernels (B200/B300)
pip install -e ".[tasks,vlm]"              # optional: downstream task metrics & Kimi-VL deps

# 3. Verify every dense kernel path on your GPU against FP64
python -m meros
```

`python -m meros` prints all available kernel paths on your GPU and ends with `all available paths ok`. Full setup notes are in [docs/INSTALL.md](docs/INSTALL.md).

---

## Quick Start

### 1. Speed Up Any Pretrained ViT Backbone (+ CUDA Graph)

```python
import torch, meros

model = torch.hub.load("facebookresearch/dinov3", "dinov3_vitb16", weights="<checkpoint.pth>")
model = model.cuda().to(torch.bfloat16).eval()

handle = meros.apply_meros(model, r=8)      # in place; handle.remove() restores

# Input H, W must be multiples of 16 * patch_size (256 for p16; 224 for p14)
x = torch.randn(1, 3, 4096, 4096, device="cuda", dtype=torch.bfloat16)
with torch.no_grad():
    run = meros.CUDAGraphRunner(lambda: model.forward_features(x)["x_norm_patchtokens"])
    feats = run()                           # [1, 65536, 768]
```

> Use `meros.pad_to_multiple(x, 16 * patch_size)` for arbitrary aspect ratios, then crop the output back.

### 2. Call the Dense Operator Directly

```python
import torch, meros

# q, k, v: [B, H, S + rows * cols, D] with S global tokens (CLS / registers) first
out = meros.meros_attention(q, k, v, grid=(128, 128), num_special=5, layer=0, r=8)
```

### 3. Downstream Tasks & VLM Vision Towers

```python
# Native-resolution monocular depth (MoGe-3 ViT-G or Depth Anything V2-L)
from meros.integrations.dinov2 import fit_to_grid, moge_num_tokens

moge.enable_mixed_precision(torch.bfloat16)
handle = meros.apply_meros(moge, r=8)
x = fit_to_grid(image_01).cuda()
out = moge.infer(x, num_tokens=moge_num_tokens(x), use_fp16=False, refine_steps=3)

# Alpha matting, Segment Anything, and the 4 adapted VLM vision towers
handle = meros.apply_meros(vitmatte, r=8)   # ViTMatte-B global blocks + rel-pos bias
handle = meros.apply_meros(sam, r=8)        # SAM ViT-H/L/B (2K / 4K via set_resolution)
handle = meros.apply_meros(qwen3_vl, r=8)   # Qwen3-VL-4B/8B, GLM-4.6V-Flash, Kimi-VL-A3B
```

See [docs/TUTORIAL.md](docs/TUTORIAL.md) for padding, choosing `r`, CUDA graphs, autograd fine-tuning, and custom models.

---

## Dense Kernels & Hardware Support

By default, `path="auto"` picks and caches the fastest dense kernel for your GPU and tensor shape. You can also choose a kernel explicitly with `path=...` or `MEROS_PATH`; see **[docs/KERNELS.md](docs/KERNELS.md)** for details.

| GPU Family | Dense Kernel Paths | Implementation | Fast-Path Requirements |
|---|---|---|---|
| **NVIDIA Blackwell** (`B300`, `B200`) | `sm100_128`, `sm100_64`, `tma_multislot`, `tma_r8` | CuTe DSL (`meros/kernels/sm100/`) & Triton 5-D TMA | `sm100_*`: BF16, `d = 64`, 12 or 16 heads |
| **NVIDIA Hopper** (`H200`, `H100`) | `tma_multislot`, `tma_r8` | Triton + 5-D TMA (`meros/kernels/tma_*.py`) | BF16 / FP16, `d ∈ {64, 128}`, any head count |
| **Other CUDA GPUs** (`sm_80+`) | `generic` | Portable Triton (`meros/kernels/generic.py`) | Any dtype, any head dim (`64, 72, 80, 128, ...`), rel-pos bias |
| **CPU / Autograd** | `reference` | Differentiable PyTorch SDPA (`meros/reference.py`) | Any dtype & head dim (automatic under autograd) |

---

## Supported Models

`meros.apply_meros(model, r)` detects the model family automatically through `meros.registry`. To add a custom ViT, register an adapter with `meros.register_adapter`:

| Family | Models | Adapter | Guide |
|---|---|---|---|
| **DINOv3** | Official `facebookresearch/dinov3` (ViT-B/L), HF `DINOv3ViTModel` | `dinov3` (fused Triton RoPE) / `vit` (HF) | [Tutorial](docs/TUTORIAL.md) |
| **DINOv2** | Official `facebookresearch/dinov2`, HF `Dinov2Model` / `Dinov2WithRegistersModel` | `dinov2` / `vit` | [Tutorial](docs/TUTORIAL.md) |
| **Pretrained ViTs** | HF `ViTMAEModel`, `ViTModel`, `CLIPVisionModel`, `SiglipVisionModel`; `timm` `DeiT III`, `EVA-02` | `vit` (SDPA intercept) | [Tutorial](docs/TUTORIAL.md) |
| **Monocular Depth** | Official `Depth Anything V2` (and HF), `MoGe-1 / 2 / 3` (`microsoft/MoGe`) | `dinov2` (encoder blocks; heads unchanged) | [Depth Guide](docs/integrations/depth.md) |
| **Image Matting** | HF `VitMatteForImageMatting` (`ViTMatte-S/B`), `VitDetBackbone` | `vitdet` (global blocks + rel-pos bias) | [ViTMatte & SAM](docs/integrations/vitmatte_sam.md) |
| **Segment Anything** | Official `segment_anything` and HF `SamModel` (`ViT-B / L / H`) | `sam` (global blocks + rel-pos bias) | [ViTMatte & SAM](docs/integrations/vitmatte_sam.md) |
| **VLM Vision Towers** | `Qwen3-VL-4B`, `Qwen3-VL-8B`, `GLM-4.6V-Flash`, `Kimi-VL-A3B` | `vlm` (vision encoder only) | [VLM Guide](docs/integrations/vlm.md) |

---

## Downstream Tasks & Repository Structure

Ready-to-run training and evaluation scripts for six downstream vision tasks are in [`tasks/`](tasks/README.md):

| Directory | Task | Highlights |
|---|---|---|
| [`tasks/segmentation/`](tasks/segmentation/README.md) | High-Resolution Semantic Segmentation | Linear probe training & tiled/canvas/native eval on UAVid, Cityscapes, DeepGlobe, URUR (8 backbones) |
| [`tasks/depth/`](tasks/depth/README.md) | Native-Resolution Monocular Depth | MoGe-3 ViT-G & Depth Anything V2-L on Middlebury & ETH3D (6K strip-conv, alignment, encoder/e2e timing) |
| [`tasks/matting/`](tasks/matting/README.md) | Native-Resolution Image Matting | ViTMatte-B on PPM-100, AIM-500, Transparent-460 (SAD, MSE, Grad, Conn + chunked exact & peak memory) |
| [`tasks/dis/`](tasks/dis/README.md) | Dichotomous Segmentation | Linear head training & DIS5K (`DIS-TE1..4`) evaluation at 1024 / 2048 px |
| [`tasks/sam/`](tasks/sam/README.md) | High-Resolution Segment Anything | SAM ViT-H/L/B box-prompt & automatic mask generation at 2K / 4K with CUDA-graph encoder |
| [`tasks/features/`](tasks/features/README.md) | Dense Feature Maps | Patch-feature PCA visualization and exact-vs-MEROS cosine fidelity |

```text
MEROS/
├── meros/
│   ├── __init__.py          public API (apply_meros, meros_attention, MerosOp, CUDAGraphRunner, ...)
│   ├── registry.py          automatic model dispatch & register_adapter()
│   ├── patch.py             DINOv3 / Hugging Face / timm backbone patching
│   ├── op.py                MerosOp & automatic per-shape kernel path selection
│   ├── indices.py           deterministic center-reflected stratified far-field samples
│   ├── reference.py         differentiable PyTorch reference & FP64 oracle
│   ├── graph.py             whole-forward CUDA graph capture & replay
│   ├── kernels/             Blackwell CuTe DSL (sm100/), Hopper Triton TMA, generic Triton, special tokens, fused RoPE
│   └── integrations/        dinov2 (DAv2 / MoGe), vitdet (ViTMatte), sam, vlm (Qwen3-VL / GLM-4.6V / Kimi-VL)
├── tasks/                   segmentation, depth, matting, dis, sam, features
├── benchmarks/              whole-backbone throughput benchmarking (bench_backbone.py)
├── examples/                minimal runnable demos (operator, backbone features, native depth)
├── docs/                    INSTALL.md, TUTORIAL.md, KERNELS.md, BENCHMARK.md, integrations/
└── tests/                   CPU & GPU verification suite (pytest)
```

---

## Citation

```bibtex
@misc{yu2026merosvitseesprecise,
      title={MEROS: The More a ViT Sees, the Less Precise It Needs to Attend}, 
      author={Hao Yu and Feng Xue and Hui Wei and Guoying Zhao},
      year={2026},
      eprint={2611.40234},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.40234}, 
}
```

## Contact

For questions or bug reports, open a GitHub issue or email Hao Yu at `hao.2.yu@oulu.fi`.

## License

Released under the [Apache License 2.0](LICENSE). The Blackwell kernel files `meros/kernels/sm100/fmha.py` and `meros/kernels/sm100/fmha_helpers.py` are derived from NVIDIA CUTLASS examples under the BSD-3-Clause license; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Pretrained checkpoints and datasets remain under their own licenses.
