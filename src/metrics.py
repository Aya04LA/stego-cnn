"""Detection and segmentation metrics (plan section 8). Owner: Kaoutar (shared).

Threshold is chosen on validation with ``choose_threshold`` and then frozen.
"""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)


def choose_threshold(y, score):
    """Threshold that maximises balanced accuracy (Youden's J) on validation."""
    y, score = np.asarray(y), np.asarray(score)
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, score)
    j = tpr - fpr
    t = thr[int(np.argmax(j))]
    return float(min(t, np.max(score)))


def tpr_at_fpr(y, score, target=0.05):
    fpr, tpr, _ = roc_curve(y, score)
    ok = fpr <= target
    return float(tpr[ok].max()) if ok.any() else 0.0


def detection_metrics(y, score, threshold):
    y, score = np.asarray(y).astype(int), np.asarray(score, float)
    pred = (score >= threshold).astype(int)
    out = {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "threshold": float(threshold),
    }
    if len(np.unique(y)) == 2:
        out["auc"] = float(roc_auc_score(y, score))
        out["tpr_at_5fpr"] = tpr_at_fpr(y, score, 0.05)
    else:
        out["auc"] = float("nan")
        out["tpr_at_5fpr"] = float("nan")
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
    return out


def segmentation_metrics(mask_true, mask_pred):
    """Pixel F1, MCC and IoU (as in El Biach et al. 2021, eqs. 2-4)."""
    t = np.asarray(mask_true).astype(bool).ravel()
    p = np.asarray(mask_pred).astype(bool).ravel()
    tp = float(np.sum(t & p))
    tn = float(np.sum(~t & ~p))
    fp = float(np.sum(~t & p))
    fn = float(np.sum(t & ~p))
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 1.0
    iou = tp / (tp + fp + fn) if (tp + fp + fn) else 1.0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {"f1": f1, "iou": iou, "mcc": float(mcc), "fp_rate": fpr}


def mean_std(values):
    v = np.asarray(values, float)
    return float(v.mean()), float(v.std(ddof=0))
