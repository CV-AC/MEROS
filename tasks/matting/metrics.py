"""Standard image matting metrics (Composition-1k definitions) evaluated inside the trimap unknown region (``trimap == 128``).

* **SAD**: ``sum |pred - gt| / 255 / 1000``
* **MSE**: ``mean ((pred - gt) / 255)^2`` over unknown pixels (reported in ``10^-3`` in the paper)
* **Grad**: Gaussian-derivative gradient error (``sigma = 1.4``) over unknown pixels, divided by 1000
* **Conn**: connectivity error with threshold step ``0.1`` (largest 4-connected component), divided by 1000
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve
from skimage.measure import label


def _gauss(x: float, sigma: float) -> float:
    return float(np.exp(-(x ** 2) / (2.0 * sigma ** 2)) / (sigma * np.sqrt(2.0 * np.pi)))


def _dgauss(x: float, sigma: float) -> float:
    return -x * _gauss(x, sigma) / (sigma ** 2)


def _gaussgradient(im: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    epsilon = 1e-2
    halfsize = int(np.ceil(sigma * np.sqrt(-2.0 * np.log(np.sqrt(2.0 * np.pi) * sigma * epsilon))))
    size = 2 * halfsize + 1
    hx = np.zeros((size, size), dtype=np.float64)
    for i in range(size):
        for j in range(size):
            hx[i, j] = _gauss(i - halfsize, sigma) * _dgauss(j - halfsize, sigma)
    hx = hx / np.sqrt(np.sum(np.abs(hx) * np.abs(hx)))
    hy = hx.transpose()
    return convolve(im, hx, mode="nearest"), convolve(im, hy, mode="nearest")


def _largest_cc(seg: np.ndarray) -> np.ndarray:
    lab = label(seg, connectivity=1)
    if lab.max() == 0:
        return np.zeros_like(seg, dtype=bool)
    return lab == (np.argmax(np.bincount(lab.flat)[1:]) + 1)


def sad(pred: np.ndarray, gt: np.ndarray, trimap: np.ndarray) -> float:
    return float(np.sum(np.abs(pred - gt) / 255.0 * (trimap == 128)) / 1000.0)


def mse(pred: np.ndarray, gt: np.ndarray, trimap: np.ndarray) -> float:
    return float(np.sum(((pred - gt) / 255.0) ** 2 * (trimap == 128)) / (np.sum(trimap == 128) + 1e-8))


def grad(pred: np.ndarray, gt: np.ndarray, trimap: np.ndarray) -> float:
    px, py = _gaussgradient(pred / 255.0, 1.4)
    tx, ty = _gaussgradient(gt / 255.0, 1.4)
    err = (np.sqrt(px ** 2 + py ** 2) - np.sqrt(tx ** 2 + ty ** 2)) ** 2
    return float(np.sum(err[trimap == 128]) / 1000.0)


def conn(pred: np.ndarray, gt: np.ndarray, trimap: np.ndarray, step: float = 0.1) -> float:
    p = pred / 255.0
    g = gt / 255.0
    steps = list(np.arange(0.0, 1.0 + step, step))
    l_map = np.full(p.shape, -1.0)
    for i in range(1, len(steps)):
        omega = _largest_cc(((p >= steps[i]) & (g >= steps[i])).astype(np.int32))
        flag = (l_map == -1.0) & (~omega)
        l_map[flag] = steps[i - 1]
    l_map[l_map == -1.0] = 1.0
    pd = p - l_map
    td = g - l_map
    pphi = 1.0 - pd * (pd >= 0.15)
    tphi = 1.0 - td * (td >= 0.15)
    return float(np.sum(np.abs(pphi - tphi) * (trimap == 128)) / 1000.0)


def all_metrics(pred: np.ndarray, gt: np.ndarray, trimap: np.ndarray, with_conn: bool = True) -> dict:
    """Compute matting metrics on float arrays ``pred, gt`` in ``[0, 255]`` and uint8 ``trimap`` in ``{0, 128, 255}``."""
    p, g = pred.astype(np.float64), gt.astype(np.float64)
    out = dict(SAD=sad(p, g, trimap), MSE=mse(p, g, trimap), Grad=grad(p, g, trimap))
    if with_conn:
        out["Conn"] = conn(p, g, trimap)
    return out
