"""DIS5K metrics at the original image resolution.

* Max F-measure (beta^2 = 0.3, 256 thresholds), weighted F-measure, MAE, S-measure and mean E-measure come from
  ``pysodmetrics`` (classes Fmeasure, WeightedFmeasure, MAE, Smeasure, Emeasure with their defaults).
* HCE is computed by the official DIS code, ``IS-Net/hce_metric_main.py`` of github.com/xuebinqin/DIS, imported from
  the path given by the caller and called as its ``compute_hce`` does: ``relax_HCE(gt, pred, skeletonize(gt > 128))``
  with the defaults relax 5 and epsilon 2.0.

Inputs are uint8 grey maps: the prediction is round(255 * probability), the ground truth is read with
``cv2.IMREAD_GRAYSCALE``. Over a dataset, max F is the maximum of the mean per-image F curve, mean E is the mean of the
mean per-image E curve, and the other metrics are means over images.
"""
import importlib.util
import warnings

import numpy as np

_HCE = {}


def load_hce(path):
    """Import the official ``hce_metric_main.py`` from ``path`` (once per process)."""
    if path not in _HCE:
        import matplotlib
        matplotlib.use("Agg")
        spec = importlib.util.spec_from_file_location("dis_hce_metric_main", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _HCE[path] = module
    return _HCE[path]


def image_metrics(pred, gt, hce_script=None):
    """pred, gt: uint8 [H, W]. Returns (dict of scalars, F curve [256], E curve [256])."""
    import py_sod_metrics as sod
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fm, wfm, mae, sm, em = sod.Fmeasure(), sod.WeightedFmeasure(), sod.MAE(), sod.Smeasure(), sod.Emeasure()
        for m in (fm, wfm, mae, sm, em):
            m.step(pred=pred, gt=gt)
        fcurve = np.asarray(fm.get_results()["fm"]["curve"], dtype=np.float64)
        ecurve = np.asarray(em.get_results()["em"]["curve"], dtype=np.float64)
        out = dict(maxF_img=float(fcurve.max()), wF=float(wfm.get_results()["wfm"]), MAE=float(mae.get_results()["mae"]),
                   Sm=float(sm.get_results()["sm"]), Em_mean=float(ecurve.mean()))
    if hce_script:
        from skimage.morphology import skeletonize
        fp_points, fp_indep, fn_points, fn_indep = load_hce(hce_script).relax_HCE(gt, pred, skeletonize(gt > 128))
        out["HCE"] = float(fp_points + fp_indep + fn_points + fn_indep)
    return out, fcurve, ecurve


def worker(pred, gt_path, hce_script=None):
    """Process-pool entry: metrics of one uint8 prediction against the ground-truth file."""
    import cv2
    cv2.setNumThreads(1)
    gt = cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE)
    if gt is None or pred.shape != gt.shape:
        raise ValueError(f"{gt_path}: prediction {pred.shape} vs ground truth {None if gt is None else gt.shape}")
    out, fcurve, ecurve = image_metrics(pred, gt, hce_script)
    return out, fcurve.astype(np.float32), ecurve.astype(np.float32)


def dataset_metrics(per_image, fcurves, ecurves):
    """per_image / fcurves / ecurves: {image id: ...} as returned by ``image_metrics``."""
    ids = list(per_image)
    f = np.mean(np.stack([fcurves[i] for i in ids]).astype(np.float64), axis=0)
    e = np.mean(np.stack([ecurves[i] for i in ids]).astype(np.float64), axis=0)
    out = dict(maxF=float(f.max()), wF=float(np.mean([per_image[i]["wF"] for i in ids])),
               MAE=float(np.mean([per_image[i]["MAE"] for i in ids])), Sm=float(np.mean([per_image[i]["Sm"] for i in ids])),
               Em_mean=float(e.mean()), n_images=len(ids))
    if all("HCE" in per_image[i] for i in ids):
        out["HCE"] = float(np.mean([per_image[i]["HCE"] for i in ids]))
    return out
