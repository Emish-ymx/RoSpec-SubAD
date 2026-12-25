from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

def compute_recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= target_fpr)[0]
    if len(idx) == 0:
        return 0.0
    return float(tpr[idx[-1]])

def precompute_connected_components(masks: np.ndarray) -> list[list[np.ndarray]]:
    per_image: list[list[np.ndarray]] = []
    masks_bin = (masks > 0).astype(np.uint8)
    for i in range(masks_bin.shape[0]):
        comps: list[np.ndarray] = []
        if masks_bin[i].any():
            labeled, n_comp = ndimage.label(masks_bin[i])
            flat_lab = labeled.ravel()
            for c_id in range(1, n_comp + 1):
                idxs = np.flatnonzero(flat_lab == c_id)
                if idxs.size > 0:
                    comps.append(idxs)
        per_image.append(comps)
    return per_image

def fast_pixel_auroc(masks_bin: np.ndarray, amaps_f: np.ndarray, n_bins: int = 2048) -> float:
    m = masks_bin.ravel()
    s = amaps_f.ravel()
    pos_s = s[m == 1]
    neg_s = s[m == 0]
    if pos_s.size == 0 or neg_s.size == 0:
        return float("nan")
    lo = float(min(pos_s.min(), neg_s.min()))
    hi = float(max(pos_s.max(), neg_s.max()))
    if hi <= lo:
        return 0.5
    edges = np.linspace(lo, hi, n_bins + 1, dtype=np.float64)
    edges[0] = -np.inf
    edges[-1] = np.inf
    pos_h, _ = np.histogram(pos_s, bins=edges)
    neg_h, _ = np.histogram(neg_s, bins=edges)
    tps = np.concatenate([[0.0], np.cumsum(pos_h[::-1], dtype=np.float64)])
    fps = np.concatenate([[0.0], np.cumsum(neg_h[::-1], dtype=np.float64)])
    tpr = tps / pos_s.size
    fpr = fps / neg_s.size
    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(np.clip(trapz(tpr, fpr), 0.0, 1.0))

def compute_aupro(
    masks: np.ndarray,
    amaps: np.ndarray,
    max_fpr: float = 0.30,
    num_thresholds: int = 100,
    precomputed_comps: Sequence[Sequence[np.ndarray]] | None = None,
) -> float:
    masks_bin = (masks > 0).astype(np.uint8)
    amaps_f = amaps.astype(np.float32)

    if precomputed_comps is None:
        precomputed_comps = precompute_connected_components(masks_bin)

    amaps_flat = amaps_f.reshape(amaps_f.shape[0], -1)
    region_scores: list[np.ndarray] = []
    for i, comps in enumerate(precomputed_comps):
        if not comps:
            continue
        row_s = amaps_flat[i]
        for idxs in comps:
            region_scores.append(row_s[idxs])

    if not region_scores:
        return float("nan")

    normal_pixels = amaps_f[masks_bin == 0]
    n_normal = max(1, normal_pixels.size)

    lo = float(np.percentile(normal_pixels, 65.0))
    hi = float(max(amaps_f.max(), max(float(rs.max()) for rs in region_scores)))
    if hi <= lo:
        lo = float(amaps_f.min())
    if hi <= lo:
        hi = lo + 1e-6
    thresholds = np.linspace(hi, lo, num_thresholds, dtype=np.float32)

    th_asc = thresholds[::-1].astype(np.float64)
    edges = np.concatenate(([-np.inf], th_asc, [np.inf]))
    counts, _ = np.histogram(normal_pixels, bins=edges)
    fp_ge_asc = np.cumsum(counts[::-1])[::-1][1:]
    fprs = (fp_ge_asc / n_normal).astype(np.float64)

    pro_sum = np.zeros(num_thresholds, dtype=np.float64)
    for rs in region_scores:
        rc, _ = np.histogram(rs, bins=edges)
        tp_ge_asc = np.cumsum(rc[::-1])[::-1][1:]
        pro_sum += tp_ge_asc / max(1, rs.size)
    pros = pro_sum / len(region_scores)

    fprs = fprs[::-1]
    pros = pros[::-1]

    order = np.argsort(fprs)
    fprs = fprs[order]
    pros = pros[order]

    valid = fprs <= max_fpr
    x = fprs[valid]
    y = pros[valid]

    if x.size == 0:
        return 0.0
    if x[0] > 0.0:
        x = np.concatenate([[0.0], x])
        y = np.concatenate([[0.0], y])
    if x[-1] < max_fpr:
        above = np.where(fprs > max_fpr)[0]
        if above.size > 0:
            j = above[0]
            x0, y0 = x[-1], y[-1]
            x1, y1 = fprs[j], pros[j]
            y_end = y0 + (y1 - y0) * (max_fpr - x0) / max(x1 - x0, 1e-12)
        else:
            y_end = y[-1]
        x = np.concatenate([x, [max_fpr]])
        y = np.concatenate([y, [y_end]])

    trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    area = float(trapz(y, x))
    return float(np.clip(area / max_fpr, 0.0, 1.0))

def evaluate_predictions(
    image_labels: np.ndarray,
    image_scores: np.ndarray,
    pixel_masks: np.ndarray | None = None,
    pixel_maps: np.ndarray | None = None,
    compute_pro: bool = True,
    precomputed_comps: Sequence[Sequence[np.ndarray]] | None = None,
) -> dict[str, float]:
    y_true = np.asarray(image_labels, dtype=np.int32)
    y_score = np.asarray(image_scores, dtype=np.float64)

    res: dict[str, float] = {}
    if len(np.unique(y_true)) == 2:
        res["i_auroc"] = round(100.0 * float(roc_auc_score(y_true, y_score)), 4)
        res["i_aupr"] = round(100.0 * float(average_precision_score(y_true, y_score)), 4)
        res["rec_fpr1"] = round(100.0 * compute_recall_at_fpr(y_true, y_score, 0.01), 4)
        res["rec_fpr5"] = round(100.0 * compute_recall_at_fpr(y_true, y_score, 0.05), 4)
    else:
        res["i_auroc"] = float("nan")
        res["i_aupr"] = float("nan")
        res["rec_fpr1"] = float("nan")
        res["rec_fpr5"] = float("nan")

    if pixel_masks is not None and pixel_maps is not None:
        masks_bin = (pixel_masks > 0).astype(np.uint8)
        if masks_bin.any() and (masks_bin == 0).any():
            res["p_auroc"] = round(100.0 * fast_pixel_auroc(masks_bin, pixel_maps.astype(np.float32)), 4)
            if compute_pro:
                res["p_pro"] = round(
                    100.0 * compute_aupro(
                        masks_bin,
                        pixel_maps,
                        max_fpr=0.30,
                        precomputed_comps=precomputed_comps,
                    ),
                    4,
                )
        else:
            res["p_auroc"] = float("nan")
            if compute_pro:
                res["p_pro"] = float("nan")
    return res
