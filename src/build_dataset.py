"""Build cover/stego PNGs and the metadata CSV (plan section 3).

    python -m src.build_dataset --config configs/dataset.yaml
    python -m src.build_dataset --config configs/dataset.yaml --synthetic 200

Rules enforced here:
* 256x256 center crop, never resized (interpolation destroys LSB statistics).
* Everything saved as PNG (lossless).
* Split by source image; a source and all its stego versions share a split.
* Stego images carry random bytes, not repeated text.

Owner: Kaoutar (shared module, identical in both repositories).
"""
import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.stego import encode, message_length
from src.utils import load_config

IMG_EXT = {".pgm", ".png", ".tif", ".tiff", ".bmp"}
COLUMNS = ["source_id", "split", "path", "label", "payload", "placement", "seed"]


def center_crop(img, size=256):
    h, w = img.shape[:2]
    if h < size or w < size:
        raise ValueError(f"image {h}x{w} smaller than crop {size}")
    top, left = (h - size) // 2, (w - size) // 2
    return img[top:top + size, left:left + size]


def synthetic_image(rng, size=256):
    """Mix of smooth gradients and texture, so tests run without BOSSbase."""
    y, x = np.mgrid[0:size, 0:size].astype(np.float32)
    base = 128 + 60 * np.sin(x / rng.uniform(10, 60) + rng.uniform(0, 6)) \
        * np.cos(y / rng.uniform(10, 60))
    texture = cv2.GaussianBlur(rng.normal(0, rng.uniform(2, 25), (size, size)).astype(np.float32),
                               (0, 0), rng.uniform(0.5, 2))
    mask = (x > rng.uniform(0, size)).astype(np.float32)
    img = base + texture * mask + rng.normal(0, 1.0, (size, size))
    return np.clip(img, 0, 255).astype(np.uint8)


def assign_splits(source_ids, fractions, seed):
    ids = np.array(sorted(source_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(round(fractions["train"] * n))
    n_val = int(round(fractions["val"] * n))
    split = {}
    for i, sid in enumerate(ids):
        split[sid] = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
    return split


def stable_seed(*parts):
    """Deterministic 32-bit seed from strings (independent of PYTHONHASHSEED)."""
    h = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(h[:4], "big")


def build(cfg, synthetic=0):
    out = Path(cfg["out_dir"])
    seed = int(cfg["seed"])
    size = int(cfg.get("crop", 256))
    (out / "cover").mkdir(parents=True, exist_ok=True)
    (out / "stego").mkdir(parents=True, exist_ok=True)

    sources = {}
    if synthetic:
        rng = np.random.default_rng(seed)
        for i in range(synthetic):
            sources[f"syn{i:05d}"] = synthetic_image(rng, size)
    else:
        files = sorted(p for p in Path(cfg["raw_dir"]).iterdir() if p.suffix.lower() in IMG_EXT)
        files = files[: int(cfg.get("n_sources", len(files)))]
        if not files:
            raise SystemExit(f"no images found in {cfg['raw_dir']}")
        for p in files:
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            sources[p.stem] = center_crop(img, size)

    split = assign_splits(sources.keys(), cfg["splits"], seed)
    rows = []
    for sid, cover in sources.items():
        cpath = out / "cover" / f"{sid}.png"
        cv2.imwrite(str(cpath), cover)
        rows.append([sid, split[sid], cpath.as_posix(), 0, 0.0, "none", seed])
        for placement in cfg.get("placements", ["random"]):
            for payload in cfg["payloads"]:
                s = stable_seed(seed, sid, placement, payload)
                rng = np.random.default_rng(s)
                msg = rng.bytes(message_length(cover, payload))
                key = s if placement == "random" else None
                stego = encode(cover, msg, key)
                spath = out / "stego" / f"{sid}_{placement}_{round(payload * 100):03d}.png"
                cv2.imwrite(str(spath), stego)
                rows.append([sid, split[sid], spath.as_posix(), 1, float(payload), placement, s])

    df = pd.DataFrame(rows, columns=COLUMNS)
    df.to_csv(out / "splits.csv", index=False, lineterminator="\n")  # same hash on Windows
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/dataset.yaml")
    ap.add_argument("--synthetic", type=int, default=0,
                    help="generate N synthetic sources instead of reading raw_dir")
    args = ap.parse_args()
    df = build(load_config(args.config), args.synthetic)
    print(df.groupby(["split", "label"]).size())


if __name__ == "__main__":
    main()
