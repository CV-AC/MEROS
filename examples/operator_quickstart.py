"""MEROS as a function on q / k / v: a check against the FP64 definition (on a 1024 px layer) and one call at --side px.
Random q / k / v are used; they are not meant to resemble a trained model.

    python examples/operator_quickstart.py --side 2048 --r 8
"""
import argparse

import torch

import meros


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", type=int, default=2048, help="image side in px (patch 16)")
    ap.add_argument("--r", type=int, default=8)
    a = ap.parse_args()
    B, H, D, S = 1, 12, 64, 5                       # ViT-B/16 with CLS + 4 registers (DINOv3-B)
    rows = cols = a.side // 16
    g = torch.Generator(device="cuda").manual_seed(0)
    q, k, v = (torch.randn(B, H, S + rows * cols, D, generator=g, device="cuda", dtype=torch.bfloat16) for _ in range(3))

    # correctness: the FP64 dense definition needs O(T^2) memory, so check on a 64 x 64 grid (1024 px)
    cq, ck, cv = (torch.randn(B, H, S + 64 * 64, D, generator=g, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    check = meros.MerosOp((64, 64), num_special=S, layer=0, r=a.r)(cq, ck, cv).double()
    ix = meros.make_indices((64, 64), 0, H, a.r)
    ref = meros.dense_fp64_reference(cq, ck, cv, grid=(64, 64), num_special=S, r=a.r, sample_indices=ix)
    print(f"relative error vs the FP64 MEROS definition (1024 px): {((check - ref).norm() / ref.norm()).item():.2e}")

    op = meros.MerosOp((rows, cols), num_special=S, layer=0, r=a.r)
    op(q, k, v)                                     # first call: build samples, compile, pick the fastest path
    print(f"{a.side} px: kernel path {op.last_path}, keys read per patch query "
          f"{256 + S + (rows * cols - 256) // a.r} of {S + rows * cols}")


if __name__ == "__main__":
    main()
