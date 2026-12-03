"""CPU unit tests for downstream task utilities (segmentation, depth alignment, matting metrics)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]


def _import_from(subdir: str, module_name: str):
    path = str(REPO / subdir)
    if path not in sys.path:
        sys.path.insert(0, path)
    return __import__(module_name)


def test_segmentation_tile_starts_and_metrics():
    ds_mod = _import_from("tasks/segmentation", "datasets")
    ev_mod = _import_from("tasks/segmentation", "eval")

    assert ds_mod.tile_starts(2048, 2048, 1024) == [0]
    assert ds_mod.tile_starts(2160, 2048, 1024) == [0, 112]
    assert ds_mod.tile_starts(3840, 2048, 1024) == [0, 1024, 1792]
    assert ds_mod.tile_starts(5120, 2048, 1024) == [0, 1024, 2048, 3072]

    # DeepGlobe RGB decoding (urban=0, water=4, black=ignore=255)
    rgb = np.array([[[0, 255, 255], [0, 0, 255], [0, 0, 0]]], dtype=np.uint8)
    decoded = ds_mod.decode_mask("deepglobe", Image.fromarray(rgb))
    assert decoded.tolist() == [[0, 4, 255]]

    # Cityscapes labelId -> trainId (road 7 -> 0, car 26 -> 13, unlabeled 0 -> 255)
    cs = np.array([[7, 26, 0]], dtype=np.uint8)
    assert ds_mod.decode_mask("cityscapes", Image.fromarray(cs)).tolist() == [[0, 13, 255]]

    # mIoU ignores classes with union == 0
    cm = torch.tensor([[8, 2, 0], [0, 10, 0], [0, 0, 0]], dtype=torch.float64)
    m = ev_mod.compute_metrics(cm)
    expected = (8 / 10 + 10 / 12) / 2 * 100
    assert abs(m["miou"] - expected) < 1e-6
    assert m["per_class_iou"][2] is None


def test_depth_alignment_exact_recovery():
    align = _import_from("tasks/depth", "align")

    g = torch.Generator().manual_seed(0)
    gt = torch.rand(64, 64, generator=g) * 5.0 + 1.0
    valid = torch.ones_like(gt, dtype=torch.bool)
    valid[:4, :4] = False

    # Depth affine recovery: pred = (gt - 0.7) / 2.3 -> exact recovery of gt
    pred_depth = (gt - 0.7) / 2.3
    aligned_d = align.align_depth(pred_depth, gt, valid)
    m_d = align.depth_metrics(aligned_d, gt, valid)
    assert m_d["absrel"] < 1e-4
    assert m_d["rmse"] < 1e-4
    assert m_d["delta1"] == pytest.approx(1.0)

    # Disparity affine recovery: inv_pred = 3.0 / gt + 0.5 -> exact recovery of gt
    pred_disp = 3.0 / gt + 0.5
    aligned_i = align.align_disparity(pred_disp, gt, valid)
    m_i = align.depth_metrics(aligned_i, gt, valid)
    assert m_i["absrel"] < 1e-5
    assert m_i["rmse"] < 1e-5
    assert m_i["delta1"] == pytest.approx(1.0)


def test_matting_metrics_identity_and_error():
    pytest.importorskip("scipy")
    pytest.importorskip("skimage")
    mm = _import_from("tasks/matting", "metrics")

    gt = np.linspace(0, 255, 64 * 64, dtype=np.float64).reshape(64, 64)
    trimap = np.full((64, 64), 128, dtype=np.uint8)
    trimap[:8, :] = 0
    trimap[-8:, :] = 255

    zero = mm.all_metrics(gt, gt, trimap, with_conn=True)
    assert zero["SAD"] == 0.0
    assert zero["MSE"] == 0.0
    assert zero["Grad"] == 0.0
    assert zero["Conn"] == 0.0

    shifted = np.clip(gt + 25.5, 0, 255)
    err = mm.all_metrics(shifted, gt, trimap, with_conn=False)
    assert err["SAD"] > 0.0
    assert err["MSE"] > 0.0
