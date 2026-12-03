"""Point map from a depth map and pinhole intrinsics: PLY file and an oblique view.

    python tasks/depth/pointmap.py --depth out/Adirondack-perfect_meros_r8.npz --image Adirondack-perfect/im0.png
    python tasks/depth/pointmap.py --depth depth.npy --image photo.jpg --intrinsics 3997.7 3997.7 1176.7 1011.7

``--depth`` is a ``.npy`` array ``[H, W]`` in metres or a ``.npz`` file written by ``eval.py --save`` (``depth`` and,
for Middlebury, the intrinsics ``K``). The intrinsics refer to the pixel grid of the depth map; they come from the
``.npz`` file, from a Middlebury ``calib.txt`` (``--calib``) or from ``--intrinsics fx fy cx cy``. Pixels with a depth
that is not finite or not positive are left out. The script writes ``<depth>.ply`` (camera frame: x right, y down,
z forward, colours from the image) and ``<depth>_view.png``.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def backproject(depth, K):
    """Camera-frame points ``[H, W, 3]`` of a depth map ``[H, W]`` with intrinsics ``K`` (3 x 3, in pixels)."""
    v, u = np.mgrid[0:depth.shape[0], 0:depth.shape[1]]
    z = depth.astype(np.float64)
    x = (u - K[0, 2]) / K[0, 0] * z
    y = (v - K[1, 2]) / K[1, 1] * z
    return np.stack([x, y, z], -1)


def write_ply(path, points, colours):
    """Binary PLY with float32 ``x y z`` and uint8 ``red green blue`` per vertex."""
    vertex = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["r"], vertex["g"], vertex["b"] = colours[:, 0], colours[:, 1], colours[:, 2]
    header = ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(points)}\n"
              + "property float x\nproperty float y\nproperty float z\n"
              + "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(header.encode())
        vertex.tofile(f)


def rotation(yaw, pitch):
    """Rotation by ``yaw`` about the vertical axis, then by ``pitch`` about the horizontal axis (degrees)."""
    a, b = np.deg2rad(yaw), np.deg2rad(pitch)
    ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    rx = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    return rx @ ry


def render(points, colours, K, hw, yaw=-26.0, pitch=11.0, zoom=0.88, width=1400, splat=3, pivot_z=None,
           background=(255, 255, 255)):
    """Image of a point cloud ``[N, 3]`` with colours ``[N, 3]`` (uint8) from a rotated copy of the camera ``K`` of an
    ``hw = (H, W)`` image. The camera turns about the point at depth ``pivot_z`` on the optical axis (default: the
    median depth) and moves back for ``zoom < 1``. Each point covers ``splat x splat`` pixels and the nearest point
    wins (z-buffer)."""
    height = int(round(width * hw[0] / hw[1]))
    s = width / hw[1]
    if pivot_z is None:
        pivot_z = float(np.median(points[:, 2]))
    pivot = np.array([0.0, 0.0, pivot_z])
    q = (points - pivot) @ rotation(yaw, pitch).T + pivot
    q[:, 2] += pivot_z * (1 / zoom - 1)
    front = q[:, 2] > 1e-3
    q, col = q[front], colours[front]
    z = q[:, 2]
    u = (q[:, 0] / z * K[0, 0] + K[0, 2]) * s
    v = (q[:, 1] / z * K[1, 1] + K[1, 2]) * s
    order = np.argsort(-z)                                   # far to near: the last write to a pixel is the nearest
    u, v, z, col = np.round(u[order]).astype(np.int64), np.round(v[order]).astype(np.int64), z[order], col[order]
    img = np.empty((height * width, 3), np.uint8)
    img[:] = background
    zbuf = np.full(height * width, np.inf)
    for dy in range(-splat // 2 + 1, splat // 2 + 1):
        for dx in range(-splat // 2 + 1, splat // 2 + 1):
            uu, vv = u + dx, v + dy
            inside = (uu >= 0) & (uu < width) & (vv >= 0) & (vv < height)
            idx, zz, cc = vv[inside] * width + uu[inside], z[inside], col[inside]
            closer = zz < zbuf[idx]
            img[idx[closer]] = cc[closer]
            zbuf[idx[closer]] = zz[closer]
    return img.reshape(height, width, 3)


def calib_intrinsics(path):
    """Left camera matrix ``cam0=[fx 0 cx; 0 fy cy; 0 0 1]`` of a Middlebury 2014 ``calib.txt``."""
    for line in Path(path).read_text().splitlines():
        if line.startswith("cam0="):
            return np.array([row.split() for row in line[5:].strip("[] ").split(";")], dtype=np.float64)
    raise ValueError(f"{path}: no cam0 entry")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", required=True, help=".npy depth map or .npz file of eval.py --save")
    ap.add_argument("--image", required=True, help="RGB image for the point colours (resized to the depth map)")
    ap.add_argument("--calib", help="Middlebury calib.txt")
    ap.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"))
    ap.add_argument("--stride", type=int, default=1, help="keep every n-th pixel in both directions")
    ap.add_argument("--yaw", type=float, default=-26.0)
    ap.add_argument("--pitch", type=float, default=11.0)
    ap.add_argument("--zoom", type=float, default=0.88)
    ap.add_argument("--width", type=int, default=1400, help="width of the rendered view in px")
    ap.add_argument("--splat", type=int, default=3)
    ap.add_argument("--pivot", type=float, help="depth of the rotation centre in metres (default: median depth); "
                                                "pass the same value to render several depth maps from one camera")
    a = ap.parse_args()

    data = np.load(a.depth)
    K = None
    if isinstance(data, np.lib.npyio.NpzFile):
        depth = data["depth"].astype(np.float32)
        K = data["K"] if "K" in data.files else None
    else:
        depth = data.astype(np.float32)
    if a.calib:
        K = calib_intrinsics(a.calib)
    if a.intrinsics:
        fx, fy, cx, cy = a.intrinsics
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    if K is None:
        raise SystemExit("no intrinsics: pass --calib or --intrinsics")
    h, w = depth.shape
    rgb = np.asarray(Image.open(a.image).convert("RGB").resize((w, h), Image.BICUBIC))

    points = backproject(depth, K)[::a.stride, ::a.stride].reshape(-1, 3)
    colours = rgb[::a.stride, ::a.stride].reshape(-1, 3)
    valid = np.isfinite(points).all(1) & (points[:, 2] > 0)
    points, colours = points[valid], colours[valid]

    stem = Path(a.depth).with_suffix("")
    write_ply(f"{stem}.ply", points, colours)
    view = render(points, colours, K, (h, w), a.yaw, a.pitch, a.zoom, a.width, a.splat, a.pivot)
    Image.fromarray(view).save(f"{stem}_view.png")
    print(f"{len(points)} points -> {stem}.ply, {stem}_view.png")


if __name__ == "__main__":
    main()
