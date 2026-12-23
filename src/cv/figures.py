"""Figures for the computer vision report, from real test photos (Owner: Aya).

    python -m src.cv.figures --splits data/splits.csv --out results/figures \
        --localizer results/localize_falsunet_s0/localizer.pt

The photo is the first test source, chosen by identifier before looking at any score.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv.classical import _quantize
from src.cv.spatial import bit_plane, local_variance, residual_map, texture_score
from src.filters import SRM_BANK
from src.utils import load_gray, pyplot


def show(ax, img, title, **kw):
    ax.imshow(img, **{"cmap": "gray", "interpolation": "nearest", **kw})
    ax.set_title(title)
    ax.axis("off")


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    pyplot().close(fig)


def bit_planes(cover, stego, path):
    """The top planes hold the picture, the last one looks like noise, with or without data."""
    plt = pyplot()
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.2))
    show(axes[0, 0], cover, "photo", vmin=0, vmax=255)
    names = {7: "plane 7 (most important)", 0: "plane 0 = LSB, clean"}
    for ax, k in zip([*axes[0, 1:], *axes[1, :4]], range(7, -1, -1)):
        show(ax, bit_plane(cover, k), names.get(k, f"plane {k}"))
    show(axes[1, 4], bit_plane(stego), "LSB with hidden data")
    save(fig, path)


def srm_residuals(cover, stego, path):
    """What each fixed filter leaves of the photo, on one common scale."""
    plt = pyplot()
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.8))
    show(axes[0, 0], stego, "photo with hidden data", vmin=0, vmax=255)
    for ax, name in zip(axes.ravel()[1:], SRM_BANK):
        show(ax, np.abs(residual_map(stego, name)), f"|{name}|", vmin=0, vmax=8)
    save(fig, path)


def texture(photos, path):
    """The smoothest and the most textured of the test photos given."""
    plt = pyplot()
    ranked = sorted(photos, key=texture_score)
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.3))
    for i, (img, name) in enumerate(((ranked[0], "smooth"), (ranked[-1], "textured"))):
        show(axes[2 * i], img, f"{name} photo", vmin=0, vmax=255)
        show(axes[2 * i + 1], np.log10(1 + local_variance(img)), "local variance (log)",
             cmap="Blues", vmin=0, vmax=3.5)
    save(fig, path)


def cooccurrence(cover, stego, path, T=3):
    """How often two neighbouring residuals take each pair of values."""
    plt = pyplot()
    n, maps = 2 * T + 1, []
    for img in (cover, stego):
        q = _quantize(residual_map(img, "kv"), T)
        a, b = q[:, :-1], q[:, 1:]
        maps.append(100 * np.bincount((a * n + b).ravel(), minlength=n * n).reshape(n, n) / a.size)
    diff = maps[1] - maps[0]
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    top, d = max(m.max() for m in maps), np.abs(diff).max()
    for ax, m, title, kw in zip(axes, [*maps, diff], ["clean", "with hidden data", "difference"],
                                [dict(cmap="Blues", vmin=0, vmax=top)] * 2
                                + [dict(cmap="RdBu_r", vmin=-d, vmax=d)]):
        im = ax.imshow(m, extent=(-T - .5, T + .5, T + .5, -T - .5), **kw)
        ax.set(title=title, xlabel="residual of the right neighbour", ylabel="residual")
        ax.set_xticks(range(-T, T + 1))
        ax.set_yticks(range(-T, T + 1))
        fig.colorbar(im, ax=ax, fraction=0.046, label="% of pairs" if m is not diff else "points")
    save(fig, path)


def localization(covers, checkpoint, path):
    """Same photo and same region as in the test: the truth and three ways to find it.

    ``covers`` are (id, path) of the test split; the photo is the first one that hides data."""
    from src.demo import outline, tint
    from src.cv.sample_pairs import MAP_THRESHOLD, usage_map
    from src.localize import RegionDataset, chisquare_map, load_localizer, probability_map

    ds = RegionDataset(covers, {})
    img, mask = next((x[0].numpy().astype(np.uint8), m.numpy() > 0)
                     for x, m in (ds[i] for i in range(len(ds))) if m.any())
    model, ck = load_localizer(checkpoint)
    prob, usage, chi = probability_map(model, img), usage_map(img), chisquare_map(img)
    plt = pyplot()
    fig, axes = plt.subplots(1, 5, figsize=(14.5, 3.4))
    show(axes[0], img, "photo with hidden data", vmin=0, vmax=255)
    show(axes[1], outline(tint(img, mask), mask), "true area")
    for ax, m, thr, title in ((axes[2], prob, ck["threshold"], "FalsUNetLite"),
                              (axes[3], usage, MAP_THRESHOLD, "Sample Pairs Analysis"),
                              (axes[4], chi, 0.5, "chi-square per block")):
        show(ax, outline(tint(img, m >= thr), mask), title)
    save(fig, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--localizer", help="localizer.pt, for the localization figure")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(a.splits)
    test = df[df.split == "test"].sort_values("source_id")
    covers = test[test.label == 0]
    first = test[test.source_id == covers.source_id.iloc[0]]
    cover = load_gray(covers.path.iloc[0])
    full = first[(first.label == 1) & (first.placement == "random")].sort_values("payload")
    stego = load_gray(full.path.iloc[-1])
    bit_planes(cover, stego, out / "bit_planes.png")
    srm_residuals(cover, stego, out / "srm_residuals.png")
    texture([load_gray(p) for p in covers.path[:20]], out / "texture_map.png")
    cooccurrence(cover, stego, out / "cooccurrence.png")
    if a.localizer:
        localization(list(zip(covers.source_id, covers.path)), a.localizer,
                     out / "localization_example.png")
    print("figures in", out)


if __name__ == "__main__":
    main()
