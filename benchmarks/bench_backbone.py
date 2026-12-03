"""Whole-backbone latency: MEROS vs the model's own exact attention.

    # official DINOv3 (github.com/facebookresearch/dinov3) with a local checkpoint
    python benchmarks/bench_backbone.py --dinov3 dinov3_vitb16 --weights /path/dinov3_vitb16_pretrain_lvd1689m.pth --sizes 2048
    # Hugging Face vision models
    python benchmarks/bench_backbone.py --hf facebook/dinov2-base --sizes 2240
    python benchmarks/bench_backbone.py --hf google/siglip2-base-patch16-256 --sizes 2048
    # timm
    python benchmarks/bench_backbone.py --timm deit3_large_patch16_224.fb_in22k_ft_in1k --sizes 2048

Protocol: a random BF16 image at batch 1. All methods are timed in three rounds; every round builds each method afresh
and the order of the methods changes from round to round. A method makes 10 warm-up calls for image sides up to 2560 px,
5 below 6144 px and 2 from 6144 px on, then runs at least 20 calls and 2 s (3 calls from 6144 px on), each timed by CUDA
events. The latency is the median over all calls of the three rounds. Exact = the original model forward. MEROS = the same
model after ``meros.apply_meros`` (kernel path selected once per input size and budget), replayed from a whole-forward
CUDA graph.
"""
import argparse
import statistics
import time

import torch

import meros


def load(a):
    if a.dinov3:
        from pathlib import Path
        kw = dict(weights=a.weights) if a.weights else dict(pretrained=False)    # random weights are fine for timing
        model = torch.hub.load(a.dinov3_repo, a.dinov3, source="local" if Path(a.dinov3_repo).exists() else "github", **kw)
        return model, lambda m, x: m.forward_features(x)["x_norm_patchtokens"], m_patch(model)
    if a.hf:
        from transformers import AutoModel
        model = AutoModel.from_pretrained(a.hf, attn_implementation="sdpa", **({"mask_ratio": 0.0} if "mae" in a.hf else {}))
        model = getattr(model, "vision_model", model)
        kwargs = {"interpolate_pos_encoding": True} if any(s in a.hf.lower() for s in ("mae", "siglip", "clip", "vit-")) else {}
        return model, lambda m, x: m(pixel_values=x, **kwargs).last_hidden_state, m_patch(model)
    import timm
    model = timm.create_model(a.timm, pretrained=True, dynamic_img_size=True)
    return model, lambda m, x: m.forward_features(x), m_patch(model)


def m_patch(model):
    from meros.patch import _patch_size
    return _patch_size(model)


ROUNDS = 3


def timed(fn, side):
    """Timed calls of one round (ms)."""
    warm = 10 if side <= 2560 else 5 if side < 6144 else 2
    calls, min_s = (3, 0.0) if side >= 6144 else (20, 2.0)
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    times, end = [], time.time() + min_s
    while len(times) < calls or time.time() < end:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return times


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dinov3", help="official DINOv3 hub entry, e.g. dinov3_vitb16")
    src.add_argument("--hf", help="Hugging Face model id or local path")
    src.add_argument("--timm", help="timm model name")
    ap.add_argument("--dinov3-repo", default="facebookresearch/dinov3", help="GitHub repo or local clone of DINOv3")
    ap.add_argument("--weights", default=None, help="DINOv3 checkpoint path or URL")
    ap.add_argument("--sizes", type=int, nargs="+", default=[2048], help="square input side(s) in px")
    ap.add_argument("--r", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--path", default="auto")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    model, forward, patch = load(a)
    model = model.to("cuda", torch.bfloat16).eval().requires_grad_(False)
    print(f"# {torch.cuda.get_device_name()}  patch {patch}")
    for side in a.sizes:
        if side % (16 * patch):
            raise SystemExit(f"--sizes must be a multiple of {16 * patch} (16 x patch) for MEROS")
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(1, 3, side, side, generator=g, device="cuda", dtype=torch.bfloat16)
        methods = ["exact"] + [f"r{r}" for r in a.r]
        times = {m: [] for m in methods}
        info = {}
        with torch.no_grad():
            ref = forward(model, x).float()
            for rnd in range(ROUNDS):
                for m in methods[rnd % len(methods):] + methods[:rnd % len(methods)]:
                    if m == "exact":
                        times[m] += timed(lambda: forward(model, x), side)
                        continue
                    handle = meros.apply_meros(model, r=int(m[1:]), path=a.path)
                    runner = meros.CUDAGraphRunner(lambda: forward(model, x))
                    times[m] += timed(runner, side)
                    cos = torch.nn.functional.cosine_similarity(runner().float(), ref, dim=-1).mean().item()   # mean over tokens
                    info[m] = ("/".join(handle.last_paths()), cos)
                    del runner
                    handle.remove()
                    meros.reset()
                    torch.cuda.empty_cache()
        exact = statistics.median(times["exact"])
        line = f"{side:5d} px  exact {exact:9.2f} ms"
        for m in methods[1:]:
            ms = statistics.median(times[m])
            line += f"  {m} {ms:8.2f} ms ({exact / ms:5.2f}x, {info[m][0]}, cos {info[m][1]:.4f})"
        print(line, flush=True)


if __name__ == "__main__":
    main()
