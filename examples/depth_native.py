"""Monocular depth and point maps at native resolution with MEROS: Depth Anything V2 and MoGe (official code).

    # Depth Anything V2 (github.com/DepthAnything/Depth-Anything-V2, checkpoint depth_anything_v2_vitl.pth)
    python examples/depth_native.py --model dav2 --repo /path/Depth-Anything-V2 \
        --weights /path/depth_anything_v2_vitl.pth --image photo.jpg --r 8
    # MoGe-3 (github.com/microsoft/MoGe; MoGe-2 with --moge-version v2)
    python examples/depth_native.py --model moge --repo /path/MoGe \
        --weights Ruicheng/moge-3-vitg --image photo.jpg --r 8

Runs the model at native resolution (sides rounded to multiples of 224 px) with exact attention and with MEROS,
reports encoder latency and relative depth difference, and saves both depth maps side by side.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tasks" / "depth"))
from infer import main  # noqa: E402

if __name__ == "__main__":
    main()
