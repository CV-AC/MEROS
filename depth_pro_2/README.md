# MEROS for Depth Pro 2: Faster High-Resolution Video Depth

[Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) predicts sharp, temporally consistent metric depth
for every frame of a video. At high resolution its DINOv3 encoder attends over tens of thousands of tokens per frame,
and its cross-frame blocks over the cached tokens of the last 16 frames, so attention takes most of the time. This
folder runs Depth Pro 2 with MEROS in every encoder block, cross-frame blocks included, with the same weights and no
retraining, on NVIDIA Blackwell (B200, B300), Hopper (H100, H200) and other CUDA GPUs (A100, ...).
[`benchmark.py`](benchmark.py) measures the speed-up over FlashAttention-2 on your GPU, and [`demo.py`](demo.py) shows
both side by side on your video.

## Install

```bash
python3.12 -m venv meros-env && source meros-env/bin/activate
pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu129

git clone https://github.com/CV-AC/MEROS.git && cd MEROS
pip install -e ".[depth-pro-2]"               # A100, H100, H200 and other CUDA GPUs
pip install -e ".[depth-pro-2,blackwell]"     # B200, B300: adds the CuTe DSL kernels
```

`depth-pro-2` installs Apple's official package at the commit we validated. The video scripts also need `ffmpeg` on
the `PATH` (for example `conda install ffmpeg` or `apt install ffmpeg`). Weights are downloaded on first use from
Apple's official links into the torch hub cache (3.5 GB for H+). The tested software stack, and what to do on cluster
nodes without a C compiler, are in [docs/INSTALL.md](../docs/INSTALL.md). Check the kernels on your GPU with
`python -m meros` and `pytest tests/test_depth_pro_2.py`.

## Run

**Side-by-side demo.** FlashAttention-2 on top, MEROS below, each row the input and its depth:

```bash
python depth_pro_2/demo.py --video your_clip.mp4 --output demo.mp4             # H+, 4096x2304, first 8 s
```

Both methods process every frame of the clip. The video replays the clip slowed down just enough that MEROS keeps up
with every input frame; on the same clock, the FlashAttention-2 row shows a new depth map only when it would have
finished one. Latency, speed-up and the depth difference between the two methods are printed and saved next to the
video (`demo.json`).

**Depth video.** One method, a colour depth video and the time of every frame:

```bash
python depth_pro_2/run_video.py --video your_clip.mp4 --output out/            # MEROS
python depth_pro_2/run_video.py --video your_clip.mp4 --output out/ --method fa2
```

**Speed.** Steady-state time per frame of both methods and the speed-up:

```bash
python depth_pro_2/benchmark.py                                                   # H+, 4096x2304, window 16
python depth_pro_2/benchmark.py --model l --size 1792 4096 --video your_clip.mp4
```

All scripts take `--model s|b|l|h`, `--size H W` (multiples of 256), `--window` (frames in the cache, default 16) and
`--r` (2, 4 or 8). Frames are centre-cropped to the aspect ratio of `--size` and resized with Lanczos, so a 3840×2160
video becomes 4096×2304.

## Use in Python

```python
import torch, meros
from depth_pro_2 import create_model_and_transforms
from depth_pro_2.network.encoder import KVCache

model, transform = create_model_and_transforms("depthpro2-h", device="cuda", precision=torch.bfloat16)
handle = meros.apply_meros(model, r=8)          # every encoder block; handle.remove() restores the model

cache = KVCache(16)                             # the official unbuffered stream: 16 frames, the current one included
for frame in frames:                            # uint8 [H, W, 3], H and W multiples of 256 (e.g. 2304 x 4096)
    inverse_depth = model.predict_inverse_depth(transform(frame)[None], cache)[0]
```

`model.stream(mode="unbuffered")` and `model.infer(image)` work the same way and also give metric depth through the
focal-length estimator. `model.infer_video` and `model.stream()` default to buffered clips; there the per-frame blocks
run MEROS and the cross-frame blocks stay exact (see below).

## What Changes in Depth Pro 2

Depth Pro 2 encodes every frame with a DINOv3 ViT: patch 16, a class and 4 register tokens, RoPE, 32 blocks with 20
heads for H+ (12 / 12 / 24 blocks with 6 / 12 / 16 heads for S / B / L). `meros.apply_meros(model, r=8)` picks the
`depth_pro_2` adapter (`meros/integrations/depth_pro_2.py`) and changes only the attention inside the encoder; weights,
projections, q / k norms, the DPT decoder and the heads are those of the official model.

* **Blocks on one frame.** Each patch query attends exactly to its 16×16 window and to the 5 prefix tokens, and reads
  the rest of the frame through a fixed stratified sample weighted by `r`, under one softmax: the MEROS operator of the
  paper. q and k are rotated by the model's own RoPE table, applied with a fused kernel.
* **Cross-frame blocks** (H+: 11, 13, …, 31). In unbuffered streaming, the patch queries of the newest frame attend to
  the pooled prefix and to the patch keys of every cached frame. MEROS applies the same rule frame by frame: the prefix
  and, in every cached frame, the query's own 16×16 window are exact; the rest of every cached frame is read through
  the far sample of its cache slot, weighted by `r` (`meros/kernels/cross_frame.py`). A frame is packed once, when it
  enters the cache. With one cached frame this is exactly the operator above.
* **Unchanged.** The key-value cache and the pooled prefix are the official ones, call for call. In buffered clips the
  cross-frame blocks see all frames of the clip in one sequence; they keep exact attention there.

Frames must be multiples of 256 px in both directions (16 windows of 16 patches). The kernels, chosen automatically:

| GPU family | Blocks on one frame | Cross-frame blocks |
|---|---|---|
| Blackwell (B200, B300) | `sm100_128` / `sm100_64` (CuTe DSL), `tma_multislot`, `tma_r8`: fastest measured | `sm100`: the CuTe DSL kernel once per cached frame, merged by log-sum-exp |
| Hopper (H100, H200) | `tma_multislot`, `tma_r8` (Triton + TMA): fastest measured | `tma` (Triton + TMA) |
| Other CUDA GPUs (A100, L40S, ...) | `generic` (Triton) | `generic` (Triton) |

`handle.last_paths()` lists the kernels a run used, for example `['cross_frame_sm100', 'sm100_128']` on B300.

## Settings of Our Comparison Videos

Our streaming comparison videos of Depth Pro 2 use exactly the defaults of these scripts: Depth Pro 2-H+, 4096×2304
frames (Lanczos from 3840×2160), unbuffered streaming with `window=16`, MEROS `r=8` (seed 17) in all 32 blocks,
cross-frame blocks included, BF16, eager execution, no temporal smoothing. FlashAttention-2 is the official model with
PyTorch's `scaled_dot_product_attention` restricted to its FlashAttention-2 backend. Every frame goes through both
methods, and the playback follows the measured latencies, as in `demo.py`.

## Notes

* **Memory.** H+ at 4096×2304 with a 16-frame cache fits on 80 GB GPUs with both methods; the Blackwell kernels also keep
  packed copies of the cache. Use a smaller model, a smaller `--size` or a shorter `--window` on smaller GPUs.
* **Timing.** One step is the GPU pre-processing of a decoded uint8 frame plus the whole model. Video decoding and
  encoding are not included. The first frames of a run compile and select the kernels.
* **Licences.** Depth Pro 2 code and weights are Apple's, under their own licences (the weights for research use only);
  this folder only calls them. The MEROS code is Apache 2.0.
