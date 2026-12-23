"""Train and evaluate the CNN detectors A0 / A1 / A2 (plan section 6, 8).

    python -m src.train_cnn --config configs/cnn_a1.yaml              # train + val
    python -m src.train_cnn --config configs/cnn_a1.yaml --test       # + final test numbers
    python -m src.train_cnn --config configs/cnn_a1.yaml --overfit 16 # sanity check (plan 12)

Recipe: BCEWithLogits, AdamW, batches of cover/stego *pairs* from the same
source, flips + 90 degree rotations only (same transform for both images of a
pair), early stopping on validation AUC, curriculum 100% -> 50% -> 10%.
The threshold is chosen on validation and frozen before the test set is read.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.cv.spatial import texture_score, texture_split
from src.metrics import choose_threshold, detection_metrics
from src.models.cnn import build_model, n_params
from src.utils import (clear_outputs, copy_config, finished_run, load_config, load_gray, make_run_dir,
                       seed_everything)


def make_pairs(df, split, payload, placement="random"):
    d = df[df.split == split]
    covers = d[d.label == 0].set_index("source_id")["path"]
    stegos = d[(d.label == 1) & np.isclose(d.payload, payload) & (d.placement == placement)]
    stegos = stegos.set_index("source_id")["path"]
    ids = sorted(set(covers.index) & set(stegos.index))
    return [(sid, covers[sid], stegos[sid]) for sid in ids]


def augment(imgs, rng):
    k = int(rng.integers(4))
    flip = bool(rng.integers(2))
    out = []
    for im in imgs:
        im = np.rot90(im, k)
        if flip:
            im = np.fliplr(im)
        out.append(np.ascontiguousarray(im))
    return out


class PairDataset(Dataset):
    """Yields (2, 1, H, W) float tensors [cover, stego] and labels [0, 1]."""

    def __init__(self, pairs, train=False, seed=0, cache=True):
        self.pairs, self.train = pairs, train
        self.seed, self.epoch = seed, 0  # set epoch before each pass over the data
        self.cache = {} if cache else None

    def __len__(self):
        return len(self.pairs)

    def _load(self, p):
        if self.cache is None:
            return load_gray(p)
        if p not in self.cache:
            self.cache[p] = load_gray(p)
        return self.cache[p]

    def __getitem__(self, i):
        _, c, s = self.pairs[i]
        imgs = [self._load(c), self._load(s)]
        if self.train:
            # own generator per epoch and image: a shared one is copied by every loader worker,
            # which then repeats the same flips
            imgs = augment(imgs, np.random.default_rng((self.seed, self.epoch, i)))
        x = torch.from_numpy(np.stack(imgs)).float().unsqueeze(1)
        return x, torch.tensor([0.0, 1.0])


def collate(batch):
    xs, ys = zip(*batch)
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def predict(model, pairs, device, batch_pairs=16):
    """Scores for each pair: returns (labels, scores, source_ids, paths)."""
    model.eval()
    dl = DataLoader(PairDataset(pairs), batch_size=batch_pairs, collate_fn=collate)
    ys, ss = [], []
    for x, y in dl:
        ss.append(model(x.to(device)).float().cpu().numpy())
        ys.append(y.numpy())
    sids = [sid for sid, _, _ in pairs for _ in (0, 1)]
    paths = [p for _, c, s in pairs for p in (c, s)]
    return np.concatenate(ys), np.concatenate(ss), sids, paths


def train_stage(model, train_pairs, val_pairs, cfg, device, seed, log):
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    ds = PairDataset(train_pairs, train=True, seed=seed)
    dl = DataLoader(ds, batch_size=cfg["batch_pairs"], shuffle=True, collate_fn=collate,
                    num_workers=cfg.get("workers", 0),
                    generator=torch.Generator().manual_seed(seed))
    best_auc, best_state, bad = -1.0, None, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        ds.epoch = epoch
        t0, tot, n = time.time(), 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        y_v, s_v, _, _ = predict(model, val_pairs, device)
        auc = detection_metrics(y_v, s_v, 0.0)["auc"]
        log.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_auc": auc,
                    "sec": time.time() - t0})
        print(f"  epoch {epoch:3d} loss {tot / max(n, 1):.4f} val_auc {auc:.4f}")
        if auc > best_auc + 1e-4:
            best_auc, bad = auc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.get("patience", 10):
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return best_auc


def overfit_check(cfg, df, device, n_pairs, seed):
    """Plan 12.1: a correct pipeline must overfit a handful of pairs."""
    pairs = make_pairs(df, "train", cfg["curriculum"][0]["payload"], cfg.get("placement", "random"))
    pairs = pairs[:n_pairs]
    model = build_model(cfg["model"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x, y = collate([PairDataset(pairs)[i] for i in range(len(pairs))])
    x, y = x.to(device), y.to(device)
    for step in range(cfg.get("overfit_steps", 300)):
        model.train()
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        acc = ((model(x) > 0).float() == y).float().mean().item()
    print(f"overfit {len(pairs)} pairs: final loss {loss.item():.4f}, train acc {acc:.3f}")
    return acc


def evaluate_test(model, df, cfg, payload, thr, device, run_dir, tag, tex_thr):
    pairs = make_pairs(df, "test", payload, cfg.get("placement", "random"))
    y, s, sids, paths = predict(model, pairs, device)
    m = detection_metrics(y, s, thr)
    tex = np.array([texture_score(load_gray(p)) for p in paths])
    cls, _ = texture_split(tex, tex_thr)
    pred = (s >= thr).astype(int)
    for c in ("smooth", "textured"):
        sel = cls == c
        m[f"acc_{c}"] = float((pred[sel] == y[sel]).mean()) if sel.any() else float("nan")
    log = pd.DataFrame({"source_id": sids, "path": paths, "label": y.astype(int), "score": s,
                        "pred": pred, "payload": payload, "texture": cls, "texture_score": tex,
                        "model": cfg["model"]})
    log.to_csv(run_dir / f"test_scores_{tag}.csv", index=False)
    log[log.pred != log.label].to_csv(run_dir / f"errors_{tag}.csv", index=False)
    return m


def run(cfg, seed, cfg_path, do_test=False, force=False):
    done = None if force else finished_run(cfg["results_dir"], cfg["name"], cfg, seed,
                                           cfg["splits_csv"], do_test)
    if done is not None:
        return done
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])
    clear_outputs(run_dir)
    copy_config(cfg_path, run_dir)
    placement = cfg.get("placement", "random")
    model = build_model(cfg["model"]).to(device)
    print(f"{cfg['model']}: {n_params(model):,} parameters on {device}")

    # texture threshold fixed on validation covers, never on test
    val_cov = df[(df.split == "val") & (df.label == 0)]["path"]
    _, tex_thr = texture_split([texture_score(load_gray(p)) for p in val_cov])

    summary, log, t0 = [], [], time.time()
    for st in cfg["curriculum"]:
        p = st["payload"]
        print(f"stage payload={p}")
        stage_cfg = {**cfg, **st}
        tr = make_pairs(df, "train", p, placement)
        va = make_pairs(df, "val", p, placement)
        stage_log = []
        best = train_stage(model, tr, va, stage_cfg, device, seed, stage_log)
        log += [{**r, "payload": p} for r in stage_log]
        y_v, s_v, _, _ = predict(model, va, device)
        thr = choose_threshold(y_v, s_v)  # frozen from here on
        tag = f"p{int(p * 100):03d}"
        torch.save({"model": cfg["model"], "state": model.state_dict(), "threshold": thr,
                    "payload": p}, run_dir / f"model_{tag}.pt")
        row = {"model": cfg["model"], "placement": placement, "seed": seed, "payload": p,
               "val_auc": best, "threshold": thr, "params": n_params(model)}
        if do_test:
            m = evaluate_test(model, df, cfg, p, thr, device, run_dir, tag, tex_thr)
            row.update({f"test_{k}": v for k, v in m.items()})
        summary.append(row)
    pd.DataFrame(log).to_csv(run_dir / "train_log.csv", index=False)
    res = pd.DataFrame(summary)
    res["train_sec_total"] = time.time() - t0
    res.to_csv(run_dir / "metrics.csv", index=False)
    print(res.to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--test", action="store_true", help="also report final test metrics")
    ap.add_argument("--overfit", type=int, default=0, metavar="N_PAIRS")
    ap.add_argument("--force", action="store_true", help="train again even if this run is finished")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.overfit:
        seed_everything(0)
        df = pd.read_csv(cfg["splits_csv"])
        acc = overfit_check(cfg, df, torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                            args.overfit, 0)
        need = cfg.get("overfit_min_acc", 0.95)
        if acc < need:
            raise SystemExit(f"overfit check failed: accuracy {acc:.3f}, needed {need}")
        return
    for s in args.seeds or cfg.get("seeds", [0]):
        run(cfg, s, args.config, args.test, args.force)


if __name__ == "__main__":
    main()
