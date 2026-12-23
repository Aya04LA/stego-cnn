"""Texture-adaptive placement: hide where natural noise covers the change.

Extension of the frozen spec in ``src/stego.py``: same bit format, new pixel order.
Pixels are ranked by how badly their neighbours predict them (local energy of the second
differences) and cut into equal tiers (4 by default). The most
textured tier is filled first, in an order drawn from the key, then the next tier.
Plain variance is not used: it is also high on a smooth gradient, which is easy to predict
and therefore a bad place to hide.

The texture map uses ``pixel >> 1``. Embedding only changes the last bit, so the map of
the stego image equals the map of the cover and the receiver can rebuild the order.
Everything is integer arithmetic, so there is no rounding difference between machines.
An analyst can rebuild the map too: only the order inside a tier depends on the key.

    python -m src.adaptive --splits data/splits.csv --out-dir data

writes data/stego_adaptive/*.png, data/splits_adaptive.csv (the original rows plus the
adaptive ones; splits.csv is not modified) and an example figure.
Shared module, identical in both repositories.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.stego import decode, encode, message_length
from src.utils import load_gray

TIERS = 4
WINDOW = 7


def texture_map(img, win=WINDOW):
    """Sum of |second differences| of ``img >> 1`` over a win x win window (int64)."""
    x = np.pad((img >> 1).astype(np.int64), win // 2 + 1, mode="reflect")
    mid = 2 * x[1:-1, 1:-1]
    e = np.abs(mid - x[1:-1, :-2] - x[1:-1, 2:]) + np.abs(mid - x[:-2, 1:-1] - x[2:, 1:-1])
    c = np.pad(e.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return c[win:, win:] - c[:-win, win:] - c[win:, :-win] + c[:-win, :-win]


def tier_map(img, tiers=TIERS):
    """Tier of each pixel: 0 = most textured. Tiers have equal size (+-1 pixel)."""
    ranked = np.argsort(-texture_map(img).ravel(), kind="stable")
    out = np.empty(img.size, np.int64)
    for t, idx in enumerate(np.array_split(ranked, tiers)):
        out[idx] = t
    return out.reshape(img.shape)


def adaptive_order(img, key, tiers=TIERS):
    rng = np.random.default_rng(key)
    t = tier_map(img, tiers).ravel()
    return np.concatenate([rng.permutation(np.flatnonzero(t == k)) for k in range(tiers)])


def encode_adaptive(img, message, key):
    order = adaptive_order(img, key)
    flat = img.flatten()
    flat[order] = encode(flat[order][None, :], message, None)[0]
    return flat.reshape(img.shape)


def decode_adaptive(img, key):
    return decode(img.flatten()[adaptive_order(img, key)][None, :], None)


def build_adaptive(splits, out_dir):
    """Adaptive twin of every random stego image: same message, same key, new positions."""
    df = pd.read_csv(splits)
    out = Path(out_dir) / "stego_adaptive"
    out.mkdir(parents=True, exist_ok=True)
    covers = df[df.label == 0].set_index("source_id").path
    rows = []
    for r in df[(df.label == 1) & (df.placement == "random")].to_dict("records"):
        cover = load_gray(covers[r["source_id"]])
        key = int(r["seed"])
        # build_dataset draws the message from the same seed, so this is the same message
        msg = np.random.default_rng(key).bytes(message_length(cover, r["payload"]))
        path = out / f"{r['source_id']}_adaptive_{round(r['payload'] * 100):03d}.png"
        cv2.imwrite(str(path), encode_adaptive(cover, msg, key))
        rows.append({**r, "path": path.as_posix(), "placement": "adaptive"})
    res = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
    res.to_csv(Path(out_dir) / "splits_adaptive.csv", index=False)
    return res


def figure(df, path):
    """Same message, two hiding places, at the smallest payload."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sid = sorted(df[df.split == "test"].source_id.unique())[0]  # chosen before any score is seen
    d = df[df.source_id == sid]
    cover = load_gray(d[d.label == 0].path.iloc[0])
    st = d[(d.label == 1) & (d.payload == d[d.label == 1].payload.min())].set_index("placement").path
    panels = [(cover, "cover"), (TIERS - 1 - tier_map(cover), "texture tiers (bright = textured)"),
              (cover != load_gray(st["random"]), "changed pixels: random"),
              (cover != load_gray(st["adaptive"]), "changed pixels: adaptive")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray", interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="data/splits.csv")
    ap.add_argument("--out-dir", default="data")
    a = ap.parse_args()
    df = build_adaptive(a.splits, a.out_dir)
    figure(df, Path(a.out_dir) / "adaptive_example.png")
    print(df.groupby(["placement", "payload"]).size())


if __name__ == "__main__":
    main()
