"""Chi-square attack (Westfeld & Pfitzmann 1999) and block heatmaps. Owner: Kaoutar (shared).

LSB replacement equalises the counts of each pair of values (2k, 2k+1).
The test compares the even counts with the pair average; a p-value near 1
means the pairs are equalised, i.e. suspicious.

    python -m src.cv.chisquare --config configs/chisquare.yaml    # baseline AUC table
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import chi2

from src.metrics import choose_threshold, detection_metrics
from src.utils import load_config, load_gray, make_run_dir, pyplot


def chi_square_stat(block):
    """(statistic, degrees of freedom) for the pairs-of-values test."""
    h = np.bincount(np.asarray(block, np.uint8).ravel(), minlength=256).astype(float)
    even, odd = h[0::2], h[1::2]
    expected = (even + odd) / 2
    keep = expected >= 5
    if keep.sum() < 2:
        return 0.0, 0
    stat = np.sum((even[keep] - expected[keep]) ** 2 / expected[keep])
    return float(stat), int(keep.sum() - 1)


def chi_square_p(block):
    """Suspicion score; near 1 = suspicious. Returns 0.0 when there is too little data.

    This is the classic form, which uses only the even value of each pair. The statistic is
    then about half of a full chi-square, so perfectly equalised pairs give values very close
    to 1. Read it as a score: 0.99 does not mean "99 % sure that there is a message".
    """
    stat, dof = chi_square_stat(block)
    if dof == 0:
        return 0.0
    return float(chi2.sf(stat, dof))


def block_heatmap(img, block=16):
    """p-value per non-overlapping block, shape (H/block, W/block)."""
    h, w = img.shape
    out = np.zeros((h // block, w // block))
    for i in range(h // block):
        for j in range(w // block):
            out[i, j] = chi_square_p(img[i * block:(i + 1) * block, j * block:(j + 1) * block])
    return out


def cumulative_curve(img, steps=20):
    """Westfeld's sequential attack: p-value over growing prefixes of the
    raster-ordered pixels. It can fall some way after a sequential message ends, but clean
    images can also start near 1, so do not read a message length from it."""
    flat = img.ravel()
    xs = np.linspace(flat.size / steps, flat.size, steps).astype(int)
    return xs / flat.size, np.array([chi_square_p(flat[:n]) for n in xs])


def image_score(img, mode="whole"):
    """Detector score for one image.

    whole:      p-value of the whole image.
    block_mean: mean of the 16x16 block p-values. More local, but in our BOSSbase
                runs it was never clearly better than the whole image.
    """
    if mode == "block_mean":
        return float(block_heatmap(img).mean())
    return chi_square_p(img)


def pair_histogram_figure(cover, stego, path, lo=100, hi=140):
    """Histogram of cover vs stego over a value range, showing pair equalisation."""
    plt = pyplot()
    hc = np.bincount(cover.ravel(), minlength=256)[lo:hi]
    hs = np.bincount(stego.ravel(), minlength=256)[lo:hi]
    x = np.arange(lo, hi)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(x - 0.2, hc, 0.4, label="cover")
    ax.bar(x + 0.2, hs, 0.4, label="stego")
    ax.set_xlabel("pixel value")
    ax.set_ylabel("count")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def heatmap_figure(imgs_titles, path, block=16):
    plt = pyplot()
    rows = 2 if len(imgs_titles) == 7 else 1  # clean photo, then random above sequential
    cols = 4 if rows == 2 else len(imgs_titles)
    fig, axes = plt.subplots(rows, cols, figsize=(2.6 * cols, 2.8 * rows), squeeze=False)
    axes = axes.ravel()
    if rows == 2:
        axes[4].axis("off")
        axes = np.delete(axes, 4)
    for ax, (img, title) in zip(axes, imgs_titles):
        im = ax.imshow(block_heatmap(img, block), vmin=0, vmax=1, cmap="Blues")
        ax.set_title(title)
        ax.axis("off")
    fig.colorbar(im, ax=list(axes), fraction=0.025, label="chi-square p")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate(cfg, seed=0):
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])
    rows = []
    cache = {}

    def score(p):
        if p not in cache:
            cache[p] = image_score(load_gray(p), cfg.get("mode", "whole"))
        return cache[p]

    for placement in cfg.get("placements", ["random"]):
        for payload in cfg["payloads"]:
            sub = df[(df.label == 0) | (np.isclose(df.payload, payload) & (df.placement == placement))]
            va, te = sub[sub.split == "val"], sub[sub.split == "test"]
            thr = choose_threshold(va.label, [score(p) for p in va.path])
            s = np.array([score(p) for p in te.path])
            m = detection_metrics(te.label, s, thr)
            m.update(model=f"chisquare_{cfg.get('mode', 'whole')}", payload=payload,
                     placement=placement, seed=seed)
            rows.append(m)
            out = te[["source_id", "path", "label", "payload", "placement"]].copy()
            out["score"], out["pred"] = s, (s >= thr).astype(int)
            out.to_csv(run_dir / f"test_scores_{placement}_p{int(payload * 100):03d}.csv", index=False)
    # false positives on clean images (plan 5, B step 5)
    covers = df[(df.split == "test") & (df.label == 0)]
    fp = pd.DataFrame({"path": covers.path, "score": [score(p) for p in covers.path]})
    fp.sort_values("score", ascending=False).to_csv(run_dir / "clean_scores.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(run_dir / "metrics.csv", index=False)
    print(res[["placement", "payload", "auc", "accuracy", "tpr_at_5fpr"]].to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/chisquare.yaml")
    a = ap.parse_args()
    evaluate(load_config(a.config))


if __name__ == "__main__":
    main()
