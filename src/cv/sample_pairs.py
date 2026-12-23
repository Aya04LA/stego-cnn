"""Sample Pairs Analysis (Dumitrescu, Wu and Wang, IEEE TSP 2003).

LSB replacement can only swap 2k and 2k+1. In a clean photo, neighbouring pixels that differ
are about as often in one of two groups (X) as in the other (Y). Replacing LSBs breaks this
balance in a known way, and solving a quadratic equation gives the share of pixels used.
There is no training and nothing to tune.

    python -m src.cv.sample_pairs --config configs/sample_pairs.yaml
    python -m src.cv.sample_pairs --config configs/sample_pairs_duel.yaml   # after src.adaptive

``usage_map`` does the same inside a sliding window: a map of where the message is.
The window version is ours. Owner: Kaoutar (shared module, identical in both repositories).
"""
import argparse

import cv2
import numpy as np
import pandas as pd

from src.metrics import choose_threshold, compare_auc, detection_metrics
from src.utils import clear_outputs, load_config, load_gray, make_run_dir


# Chosen on the 300 validation photos (configs/localize_sample_pairs.yaml and sample_pairs.yaml).
MAP_WINDOW, MAP_THRESHOLD, MAP_MIN_SAME = 49, 0.45, 0.05
USAGE_THRESHOLD = 0.0566  # clean against 10 % random


def _groups(u, v):
    """Per pair of neighbours: in X, in Y, same pair of values {2k, 2k+1}."""
    even = (v & 1) == 0
    less, more = u < v, u > v
    return (even & less) | (~even & more), (even & more) | (~even & less), (u >> 1) == (v >> 1)


def _solve(x, y, same, n):
    """Smaller root of same/2 p^2 + (2x - n) p + (y - x) = 0.

    The two roots meet when the image is full, and noise can then make them complex: we keep
    the real part. Returns 0 where no pair of neighbours shares a pair of values.
    """
    x, y, same, n = (np.asarray(a, float) for a in (x, y, same, n))
    a, b, c = same / 2, 2 * x - n, y - x
    root = np.sqrt(np.maximum(b * b - 4 * a * c, 0))
    return np.where(a > 0, (-b - root) / np.where(a > 0, 2 * a, 1), 0.0)


def usage(img, mask=None):
    """Estimated share of pixels that carry data. Near 0 for a clean photo; can be below 0.

    With ``mask``, only pairs with both pixels inside it count."""
    img = np.asarray(img, np.uint8)
    t = np.zeros(4)
    keep = np.ones(img.shape, bool) if mask is None else np.asarray(mask, bool)
    for a, b in (((slice(None), slice(-1)), (slice(None), slice(1, None))),
                 ((slice(-1),), (slice(1, None),))):
        k = keep[a] & keep[b]
        x, y, same = _groups(img[a][k], img[b][k])
        t += (x.sum(), y.sum(), same.sum(), x.size)
    return float(_solve(*t))


def usage_map(img, window=MAP_WINDOW, min_same=MAP_MIN_SAME, with_reliable=False):
    """Estimated share of used pixels around each pixel, limited to 0..1.

    The estimate needs neighbours that share a pair of values. Where fewer than ``min_same`` of
    them do (strong texture), it is too noisy to use: the map says 0 there, and
    ``with_reliable=True`` also returns where it could be trusted."""
    img = np.asarray(img, np.uint8)
    h, w = img.shape
    sums = np.zeros((4, h, w), np.float32)
    for u, v in ((img[:, :-1], img[:, 1:]), (img[:-1], img[1:])):
        for k, g in enumerate(_groups(u, v)):
            sums[k, :g.shape[0], :g.shape[1]] += g
        sums[3, :u.shape[0], :u.shape[1]] += 1
    sums = [cv2.boxFilter(s, cv2.CV_64F, (window, window), normalize=False,
                          borderType=cv2.BORDER_CONSTANT) for s in sums]
    reliable = sums[2] >= min_same * np.maximum(sums[3], 1)
    out = np.where(reliable, np.clip(_solve(*sums), 0, 1), 0).astype(np.float32)
    return (out, reliable) if with_reliable else out


def evaluate(cfg):
    """Detection metrics on the usual test images; the threshold comes from validation."""
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, 0, cfg["splits_csv"])
    clear_outputs(run_dir)
    df = df[df.split.isin(["val", "test"])].copy()
    df["score"] = [usage(load_gray(p)) for p in df.path]
    rows, scores = [], []
    for placement in cfg["placements"]:
        for payload in cfg["payloads"]:
            d = df[(df.label == 0) | ((df.placement == placement) & np.isclose(df.payload, payload))]
            va, te = d[d.split == "val"], d[d.split == "test"]
            m = detection_metrics(te.label, te.score, choose_threshold(va.label, va.score))
            cover = te[te.label == 0].set_index("source_id").score.sort_index()
            stego = te[te.label == 1].set_index("source_id").score.sort_index()
            assert list(cover.index) == list(stego.index)
            ci = compare_auc(np.zeros(len(cover)), np.zeros(len(cover)), cover, stego)
            rows.append({"model": "sample_pairs", "placement": placement, "seed": 0,
                         "payload": payload, **m, "auc_low": 0.5 + ci["ci_low"],
                         "auc_high": 0.5 + ci["ci_high"],
                         "mean_estimate_cover": cover.mean(), "mean_estimate_stego": stego.mean()})
            scores.append(pd.DataFrame({"source_id": cover.index, "placement": placement,
                                        "payload": payload, "cover": cover.values,
                                        "stego": stego.values}))
    pd.concat(scores).to_csv(run_dir / "test_scores.csv", index=False)
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "metrics.csv", index=False)
    print(out[["placement", "payload", "auc", "auc_low", "auc_high", "accuracy", "tpr_at_5fpr",
               "mean_estimate_cover", "mean_estimate_stego"]].round(4).to_string(index=False))
    return out


def duel(cfg):
    """The duel (src.adaptive) with this test as the hunter. Run after the main duel, so
    exploratory: it is not one of the predictions. There is no training, so no round 3."""
    from src.adaptive import tier_map

    df = pd.read_csv(cfg["splits_csv"])
    df = df[df.split == "test"].sort_values("source_id")
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, 0, cfg["splits_csv"])
    clear_outputs(run_dir)

    def scores(d):
        out = []
        for p in d.path:
            img = load_gray(p)
            out.append((usage(img), usage(img, tier_map(img) == 0)))
        return np.array(out).T  # whole image, textured quarter

    cover, rows = scores(df[df.label == 0]), []
    ids = list(df[df.label == 0].source_id)
    for payload in cfg["payloads"]:
        s = {}
        for placement in ("random", "adaptive"):
            d = df[(df.placement == placement) & np.isclose(df.payload, payload)]
            assert list(d.source_id) == ids
            s[placement] = scores(d)
        arms = {"1": (cover[0], s["random"][0]), "2": (cover[0], s["adaptive"][0]),
                "4": (cover[1], s["adaptive"][1]), "control": (cover[1], s["random"][1])}
        for name, a, b in (("round 2 - round 1", "1", "2"), ("round 4 - round 2", "2", "4"),
                           ("round 4 - control", "control", "4"), ("round 4 - round 1", "1", "4")):
            rows.append({"payload": payload, "comparison": name,
                         **compare_auc(*arms[a], *arms[b], n_boot=cfg.get("n_boot", 1000))})
    out = pd.DataFrame(rows)
    out.to_csv(run_dir / "comparisons.csv", index=False)  # not metrics.csv: no AUC table row
    print(out.round(4).to_string(index=False))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    duel(cfg) if cfg.get("task") == "duel" else evaluate(cfg)


if __name__ == "__main__":
    main()
