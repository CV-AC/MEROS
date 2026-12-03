"""Environment check: ``python -m meros``.

Prints the software stack, the GPU and the MEROS kernel paths available on it, then runs every available path once on a
small DINOv3-B-like layer and compares it with the FP64 definition.
"""
import importlib.metadata as md
import platform
import sys


def main():
    import torch

    print(f"python {platform.python_version()}  torch {torch.__version__}  cuda {torch.version.cuda}")
    for name in ("triton", "nvidia-cutlass-dsl", "cuda-bindings", "transformers", "timm"):
        try:
            print(f"{name:20s} {md.version(name)}")
        except md.PackageNotFoundError:
            print(f"{name:20s} -")
    if not torch.cuda.is_available():
        print("no CUDA GPU: only the PyTorch reference path is available")
        return 0
    import meros

    cap = torch.cuda.get_device_capability()
    print(f"GPU {torch.cuda.get_device_name()}  compute capability {cap[0]}.{cap[1]}")
    grid, special, h, d = (64, 64), 5, 12, 64
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = [torch.randn(1, h, special + 4096, d, generator=g, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
    status = 0
    for r in (2, 4, 8):
        ix = meros.make_indices(grid, 0, h, r)
        ref = meros.dense_fp64_reference(q, k, v, grid=grid, num_special=special, r=r, sample_indices=ix)
        for path in meros.candidate_paths(q, r, special) + ["generic"]:
            try:
                out = meros.MerosOp(grid, special, 0, r, path=path)(q, k, v).double()
                torch.cuda.synchronize()
                rel = ((out - ref).norm() / ref.norm()).item()
                ok = rel < 1e-2
                status |= not ok
                print(f"r={r} {path:14s} rel. error vs FP64 {rel:.2e}  {'ok' if ok else 'FAIL'}")
            except Exception as e:                                   # pragma: no cover
                status = 1
                print(f"r={r} {path:14s} unavailable: {e!r}"[:200])
    print("all available paths ok" if status == 0 else "some paths failed")
    return status


if __name__ == "__main__":
    sys.exit(main())
