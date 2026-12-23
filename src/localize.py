"""Optional localization track (plan section 6b).

    python -m src.localize --config configs/localize_falsunet.yaml --test

Random LSBs are embedded inside one random rectangle so the true mask is
known; a fraction of images stay clean with an empty mask. Splits come from
the same splits.csv (by source). Val/test regions are fixed per source with a
deterministic seed; train regions are re-drawn every epoch.
Loss: weighted BCE, pos_weight = unmarked / marked pixels, computed on train.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.build_dataset import stable_seed
from src.metrics import segmentation_metrics
from src.models.cnn import n_params
from src.models.localizer import LOCALIZERS, weighted_bce
from src.train_cnn import augment
from src.utils import clear_outputs, copy_config, load_config, load_gray, make_run_dir, seed_everything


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
        out.update(pixel_f1=m["f1"], pixel_iou=m["iou"], pixel_mcc=m["mcc"])
    if (~stego).any():
        out["clean_fp_pixel_rate"] = float((probs[~stego] >= thr).mean())
    return out


def choose_pixel_threshold(probs, masks):
    best, best_t = -1, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        f1 = summarize(probs, masks, t).get("pixel_f1", 0)
        if f1 > best:
            best, best_t = f1, float(t)
    return best_t


def run(cfg, seed, cfg_path, do_test=False):
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])
    clear_outputs(run_dir)
    copy_config(cfg_path, run_dir)
    tr = RegionDataset(covers_of(df, "train"), cfg, train=True, seed=seed)
    va = RegionDataset(covers_of(df, "val"), cfg)
    pw = pos_weight_from_train(tr, seed=seed)
    model = LOCALIZERS[cfg["model"]]().to(device)
    print(f"{cfg['model']}: {n_params(model):,} params, pos_weight={pw:.2f}")
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.999))
    dl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    best, best_state, bad, log = -1, None, 0, []
    for epoch in range(cfg["epochs"]):
        model.train()
        t0, tot = time.time(), 0.0
        for x, m in dl:
            x, m = x.to(device), m.to(device)
            opt.zero_grad()
            loss = weighted_bce(model(x), m, pw)
            loss.backward()
            opt.step()
            tot += loss.item()
        p_v, m_v = predict(model, va, device)
        f1 = summarize(p_v, m_v, 0.5).get("pixel_f1", 0)
        log.append({"epoch": epoch, "loss": tot / max(len(dl), 1), "val_pixel_f1": f1,
                    "sec": time.time() - t0})
        print(f"  epoch {epoch:3d} loss {log[-1]['loss']:.4f} val_f1 {f1:.4f}")
        if f1 > best + 1e-4:
            best, bad = f1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 10):
                break
    if best_state:
        model.load_state_dict(best_state)
    p_v, m_v = predict(model, va, device)
    thr = choose_pixel_threshold(p_v, m_v)
    torch.save({"model": cfg["model"], "state": model.state_dict(), "threshold": thr},
               run_dir / "localizer.pt")
    row = {"model": cfg["model"], "seed": seed, "pos_weight": pw, "threshold": thr,
           "params": n_params(model), **{f"val_{k}": v for k, v in summarize(p_v, m_v, thr).items()}}
    if do_test:
        p_t, m_t = predict(model, RegionDataset(covers_of(df, "test"), cfg), device)
        row.update({f"test_{k}": v for k, v in summarize(p_t, m_t, thr).items()})
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)
    pd.DataFrame([row]).to_csv(run_dir / "metrics.csv", index=False)
    print(row)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    for s in args.seeds or cfg.get("seeds", [0]):
        run(cfg, s, args.config, args.test)


if __name__ == "__main__":
    main()
