"""Optional localization track (plan section 6b).

    python -m src.localize --config configs/localize_falsunet.yaml --test
    python -m src.localize --config configs/localize_edits.yaml --test     # edited photos

Random LSBs are embedded inside one random rectangle so the true mask is
known; a fraction of images stay clean with an empty mask. Splits come from
the same splits.csv (by source). Val/test regions are fixed per source with a
deterministic seed; train regions are re-drawn every epoch.
Loss: weighted BCE, pos_weight = unmarked / marked pixels, computed on train.

With ``task: edits`` the same networks learn to find edited regions (src.edits) instead of
hidden data. These runs also answer "was this photo edited?" with one score per image.
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.build_dataset import stable_seed
from src.cv.sample_pairs import usage_map
from src.edits import KINDS, sample_edit
from src.metrics import choose_threshold, detection_metrics, segmentation_metrics
from src.models.cnn import n_params
from src.models.localizer import LOCALIZERS, weighted_bce
from src.train_cnn import augment
from src.utils import (clear_outputs, copy_config, finished_run, load_config, load_gray,
                       make_run_dir, seed_everything)


def embed_region(img, rng, min_side=64, max_side=160):
    """Random LSBs inside one rectangle. Returns (stego, mask).

    The mask marks the whole region, including the ~half of its pixels whose
    LSB did not change."""
    h, w = img.shape
    rh, rw = rng.integers(min_side, max_side + 1, size=2)
    top = rng.integers(0, h - rh + 1)
    left = rng.integers(0, w - rw + 1)
    out, mask = img.copy(), np.zeros_like(img)
    area = (slice(top, top + rh), slice(left, left + rw))
    out[area] = (out[area] & 0xFE) | rng.integers(0, 2, (rh, rw), dtype=np.uint8)
    mask[area] = 1
    return out, mask


class RegionDataset(Dataset):
    def __init__(self, covers, cfg, train=False, seed=0):
        self.covers = covers  # list of (source_id, path)
        self.cfg, self.train = cfg, train
        self.rng = np.random.default_rng(seed)
        self.cache = {}

    def __len__(self):
        return len(self.covers)

    def sample(self, i, rng):
        sid, p = self.covers[i]
        if p not in self.cache:
            self.cache[p] = load_gray(p)
        img = self.cache[p]
        if rng.random() < self.cfg.get("clean_fraction", 0.25):
            return img, np.zeros_like(img)
        return embed_region(img, rng, self.cfg.get("min_side", 64), self.cfg.get("max_side", 160))

    def __getitem__(self, i):
        if self.train:
            rng = self.rng
        else:  # fixed region per source for val/test
            rng = np.random.default_rng(stable_seed("region", self.covers[i][0]))
        img, mask = self.sample(i, rng)
        if self.train:
            img, mask = augment([img, mask], self.rng)
        return (torch.from_numpy(img.astype(np.float32))[None],
                torch.from_numpy(mask.astype(np.float32)))


class EditDataset(RegionDataset):
    """Clean and edited photos. ``info[i]`` holds (kind, JPEG quality) of the last sample i."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.info = {}

    def load(self, i):
        p = self.covers[i][1]
        if p not in self.cache:
            self.cache[p] = load_gray(p)
        return self.cache[p]

    def sample(self, i, rng):
        donor = (i + int(rng.integers(1, len(self)))) % len(self)  # another photo, same split
        img, mask, *self.info[i] = sample_edit(self.load(i), self.load(donor), rng,
                                               self.cfg.get("clean_fraction", 0.5),
                                               self.cfg.get("jpeg_fraction", 0.5))
        return img, mask


TASKS = {"lsb": RegionDataset, "edits": EditDataset}


def covers_of(df, split):
    d = df[(df.split == split) & (df.label == 0)]
    return list(zip(d.source_id, d.path))


def pos_weight_from_train(ds, n=200, seed=0):
    rng = np.random.default_rng(seed)
    marked = total = 0
    for _ in range(n):
        _, m = ds.sample(int(rng.integers(len(ds))), rng)
        marked += m.sum()
        total += m.size
    return float((total - marked) / max(marked, 1))


@torch.no_grad()
def predict(model, ds, device, bs=8):
    model.eval()
    probs, masks = [], []
    for x, m in DataLoader(ds, batch_size=bs):
        probs.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
        masks.append(m.numpy())
    return np.concatenate(probs), np.concatenate(masks)


def summarize(probs, masks, thr):
    stego = masks.reshape(len(masks), -1).max(1) > 0
    out = {}
    if stego.any():
        m = segmentation_metrics(masks[stego], probs[stego] >= thr)
        out.update(pixel_f1=m["f1"], pixel_iou=m["iou"], pixel_mcc=m["mcc"],
                   outside_fp_pixel_rate=m["fp_rate"])  # marked outside the area, same photos
    if (~stego).any():
        out["clean_fp_pixel_rate"] = float((probs[~stego] >= thr).mean())
    return out


def image_scores(probs):
    """One score per image: mean of its 1 % most suspicious pixels."""
    flat = np.sort(np.asarray(probs).reshape(len(probs), -1), axis=1)
    return flat[:, -max(flat.shape[1] // 100, 1):].mean(1)


def summarize_edits(probs, masks, thr, image_thr, info):
    """Image-level "was it edited?" metrics, then pixel metrics per kind and with/without JPEG."""
    kinds = np.array([k for k, _ in info])
    compressed = np.array([q > 0 for _, q in info])
    m = detection_metrics(kinds != "clean", image_scores(probs), image_thr)
    out = {f"image_{k}": m[k] for k in ("n", "auc", "accuracy", "recall", "tpr_at_5fpr", "tn", "fp")}
    groups = {k.replace("-", "_"): kinds == k for k in KINDS}
    groups.update(jpeg=compressed & (kinds != "clean"), no_jpeg=~compressed & (kinds != "clean"))
    for name, sel in groups.items():
        if sel.any():
            out[f"{name}_n"] = int(sel.sum())
            out[f"{name}_pixel_f1"] = segmentation_metrics(masks[sel], probs[sel] >= thr)["f1"]
            out[f"{name}_flagged"] = float((image_scores(probs[sel]) >= image_thr).mean())
    edited = kinds != "clean"
    if edited.any():  # what "mark every pixel" would score
        out["all_marked_f1"] = segmentation_metrics(masks[edited], np.ones_like(masks[edited]))["f1"]
    return out


def _starts(length, tile, step):
    """Where the tiles begin: every ``step`` pixels, the last one flush with the edge."""
    return [*range(0, length - tile, step), length - tile]


@torch.no_grad()
def probability_map(model, img, tile=256, margin=56):
    """Probability per pixel for an image of any size, computed in overlapping tiles.

    Tiles stay inside the photo: a mirrored border would look like an edit. The network sees
    about 50 pixels around each point, so ``margin`` pixels are dropped where two tiles meet.
    Only a side shorter than one tile is completed with its mirror image."""
    model.eval()
    h, w = img.shape
    big = cv2.copyMakeBorder(img, 0, max(tile - h, 0), 0, max(tile - w, 0), cv2.BORDER_REFLECT)
    out = np.zeros(big.shape, np.float32)
    step = tile - 2 * margin
    for y in _starts(big.shape[0], tile, step):
        for x in _starts(big.shape[1], tile, step):
            t = big[y:y + tile, x:x + tile].astype(np.float32)
            p = torch.sigmoid(model(torch.from_numpy(t)[None, None]))[0].numpy()
            top, left = margin if y else 0, margin if x else 0
            out[y + top:y + tile, x + left:x + tile] = p[top:, left:]
    return out[:h, :w]


def load_localizer(path):
    """(model, checkpoint) from a localizer.pt file, ready to use on the CPU."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = LOCALIZERS[ck["model"]](**ck.get("model_kw", {}))
    model.load_state_dict(ck["state"])
    return model.eval(), ck


def choose_pixel_threshold(probs, masks):
    best, best_t = -1, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        f1 = summarize(probs, masks, t).get("pixel_f1", 0)
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


def run(cfg, seed, cfg_path, do_test=False, force=False):
    done = None if force else finished_run(cfg["results_dir"], cfg["name"], cfg, seed,
                                           cfg["splits_csv"], do_test)
    if done is not None:
        return done.iloc[0].to_dict()
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])
    clear_outputs(run_dir)
    copy_config(cfg_path, run_dir)
    task = cfg.get("task", "lsb")
    data = TASKS[task]
    tr = data(covers_of(df, "train"), cfg, train=True, seed=seed)
    va = data(covers_of(df, "val"), cfg)
    pw = pos_weight_from_train(tr, seed=seed)
    model_kw = cfg.get("model_kw", {})
    model = LOCALIZERS[cfg["model"]](**model_kw).to(device)
    print(f"{cfg['model']}: {n_params(model):,} params, pos_weight={pw:.2f}")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    dl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    amp = device.type == "cuda" and cfg.get("amp", False)  # half precision: about twice as fast
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, best_state, bad, log = -1, None, 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, m in dl:
            x, m = x.to(device), m.to(device)
            opt.zero_grad()
            with torch.autocast("cuda", enabled=amp):
                logits = model(x)
            loss = weighted_bce(logits.float(), m, pw)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
        p_v, m_v = predict(model, va, device)
        f1 = summarize(p_v, m_v, 0.5).get("pixel_f1", 0)
        log.append({"epoch": epoch, "loss": tot / max(len(dl), 1), "val_pixel_f1": f1,
                    "sec": time.time() - t0})
        print(f"  epoch {epoch:3d} loss {log[-1]['loss']:.4f} val_f1 {f1:.4f}")
        if f1 > best + 1e-4:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            torch.save({"model": cfg["model"], "model_kw": model_kw, "task": task, "epoch": epoch,
                        "state": best_state, "threshold": 0.5}, run_dir / "unfinished.pt")
        else:
            bad += 1
            if bad >= cfg.get("patience", 10):
                break
    if best_state:
        model.load_state_dict(best_state)
    p_v, m_v = predict(model, va, device)
    thr = choose_pixel_threshold(p_v, m_v)
    ck = {"model": cfg["model"], "model_kw": model_kw, "task": task, "state": model.state_dict(), "threshold": thr}
    if task == "edits":
        ck["image_threshold"] = choose_threshold(m_v.reshape(len(m_v), -1).max(1), image_scores(p_v))
    torch.save(ck, run_dir / "localizer.pt")
    (run_dir / "unfinished.pt").unlink(missing_ok=True)
    row = {"model": cfg["model"], "seed": seed, "pos_weight": pw, "threshold": thr,
           "params": n_params(model), **{f"val_{k}": v for k, v in summarize(p_v, m_v, thr).items()}}
    if do_test:
        te = data(covers_of(df, "test"), cfg)
        p_t, m_t = predict(model, te, device)
        row.update({f"test_{k}": v for k, v in summarize(p_t, m_t, thr).items()})
        if task == "edits":
            info = [te.info[i] for i in range(len(te))]
            row.update({f"test_{k}": v for k, v in summarize_edits(
                p_t, m_t, thr, ck["image_threshold"], info).items()})
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)
    pd.DataFrame([row]).to_csv(run_dir / "metrics.csv", index=False)
    print(row)
    return row


def chisquare_map(img, block=16):
    from src.cv.chisquare import block_heatmap
    return np.kron(block_heatmap(img, block), np.ones((block, block))).astype(np.float32)


def run_formula(cfg, cfg_path, do_test=False):
    """The same task without a network: a formula applied around each pixel, or per block.

    Same regions, same metrics. Every setting and the threshold are chosen on validation."""
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, 0, cfg["splits_csv"])
    clear_outputs(run_dir)
    copy_config(cfg_path, run_dir)
    if cfg["model"] == "sample_pairs":
        f, options = usage_map, [{"window": w, "min_same": m} for w in cfg["windows"]
                                 for m in cfg.get("min_same", [0.0])]
    else:
        f, options = chisquare_map, [{"block": b} for b in cfg["blocks"]]

    def maps(split, kw):
        ds = RegionDataset(covers_of(df, split), cfg)
        pairs = [ds[i] for i in range(len(ds))]
        return (np.stack([f(x[0].numpy().astype(np.uint8), **kw) for x, _ in pairs]),
                np.stack([m.numpy() for _, m in pairs]))

    tried = []
    for kw in options:
        p, m = maps("val", kw)
        thr = choose_pixel_threshold(p, m)
        tried.append((summarize(p, m, thr), kw, thr))
        print(f"  {kw}: threshold {thr:.2f}, val {tried[-1][0]}")
    val, kw, thr = max(tried, key=lambda t: t[0]["pixel_f1"])
    row = {"model": cfg["model"], "seed": 0, **kw, "threshold": thr, "params": 0,
           **{f"val_{k}": v for k, v in val.items()}}
    if do_test:
        row.update({f"test_{k}": v for k, v in summarize(*maps("test", kw), thr).items()})
    pd.DataFrame([row]).to_csv(run_dir / "metrics.csv", index=False)
    print(row)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--force", action="store_true", help="train again even if this run is finished")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if cfg["model"] in ("sample_pairs", "chisquare"):
        run_formula(cfg, args.config, args.test)
        return
    for s in args.seeds or cfg.get("seeds", [0]):
        run(cfg, s, args.config, args.test, args.force)


if __name__ == "__main__":
    main()
