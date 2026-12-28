"""Classical residual-histogram detector (plan 5, Person A, step 3).

For each residual (KV, first- and second-order differences):
round, clip to [-T, T], take the histogram and the horizontal + vertical
co-occurrence matrices of neighbouring residual values. Concatenate and
train a logistic regression (or linear SVM) on train, threshold on val.

    python -m src.cv.classical --config configs/classical.yaml
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.filters import SRM_BANK, residual
from src.metrics import choose_threshold, detection_metrics
from src.utils import clear_outputs, load_config, load_gray, make_run_dir, seed_everything

DEFAULT_FILTERS = ("kv", "d1_h", "d1_v", "d2_h", "d2_v")


def _quantize(r, T):
    return (np.clip(np.round(r), -T, T) + T).astype(np.int64)


def residual_features(img, filters=DEFAULT_FILTERS, T=3):
    n = 2 * T + 1
    feats = []
    for name in filters:
        q = _quantize(residual(img, SRM_BANK[name]), T)
        feats.append(np.bincount(q.ravel(), minlength=n) / q.size)
        for a, b in ((q[:, :-1], q[:, 1:]), (q[:-1, :], q[1:, :])):
            co = np.bincount((a * n + b).ravel(), minlength=n * n) / a.size
            feats.append(co)
    return np.concatenate(feats).astype(np.float32)


def features_for(df, **kw):
    return np.stack([residual_features(load_gray(p), **kw) for p in df["path"]])


def make_model(kind="logreg", C=1.0, seed=0):
    if kind == "svm":
        return make_pipeline(StandardScaler(), LinearSVC(C=C, random_state=seed, max_iter=20000))
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000, random_state=seed))


def score(model, X):
    return model.decision_function(X)


def select(df, payload, placement="random"):
    """Covers plus the stego versions at one payload/placement."""
    return df[(df.label == 0) | ((df.payload == payload) & (df.placement == placement))]


def run(cfg, seed):
    seed_everything(seed)
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])
    clear_outputs(run_dir)
    kw = dict(filters=tuple(cfg.get("filters", DEFAULT_FILTERS)), T=int(cfg.get("T", 3)))
    rows = []
    for payload in cfg["payloads"]:
        sub = select(df, payload, cfg.get("placement", "random"))
        tr, va, te = (sub[sub.split == s] for s in ("train", "val", "test"))
        model = make_model(cfg.get("model", "logreg"), cfg.get("C", 1.0), seed)
        model.fit(features_for(tr, **kw), tr.label)
        thr = choose_threshold(va.label, score(model, features_for(va, **kw)))
        s_te = score(model, features_for(te, **kw))
        m = detection_metrics(te.label, s_te, thr)
        m.update(payload=payload, model="residual_hist_" + cfg.get("model", "logreg"), seed=seed)
        rows.append(m)
        out = te[["source_id", "path", "label", "payload", "placement"]].copy()
        out["score"] = s_te
        out["pred"] = (s_te >= thr).astype(int)
        out.to_csv(run_dir / f"test_scores_p{int(payload * 100):03d}.csv", index=False)
    res = pd.DataFrame(rows)
    res.to_csv(run_dir / "metrics.csv", index=False)
    print(res[["payload", "auc", "accuracy", "tpr_at_5fpr"]].to_string(index=False))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/classical.yaml")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    for s in args.seeds or cfg.get("seeds", [0]):
        run(cfg, s)


if __name__ == "__main__":
    main()
