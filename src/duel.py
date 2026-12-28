"""The duel, Aya's side: can the residual hunter find texture-adaptive hiding?

    python -m src.adaptive                              # once, writes data/splits_adaptive.csv
    python -m src.duel --config configs/duel.yaml

Round 1  random hiding, hunter trained on random hiding (reference)
Round 2  adaptive hiding, same hunter, not retrained
Round 3  adaptive hiding, hunter retrained on it
Round 4  adaptive hiding, retrained hunter that also knows the texture map
Control  round 4 hunter on random hiding: the gain that is not specific to adaptive hiding
Winner   round 4 minus control: above 0 means the hider should have stayed random
Exploratory  round 4 minus round 1: our best hunter of adaptive hiding against our best hunter
         of random hiding. Added after the first results, so it is not a prediction.

The predictions are in PREDICTIONS.md and were written before the first run.
"""
import argparse

import numpy as np
import pandas as pd

from src.adaptive import tier_map
from src.cv.classical import DEFAULT_FILTERS, _quantize, make_model, residual_features, score
from src.filters import SRM_BANK, residual
from src.metrics import compare_auc
from src.utils import load_config, load_gray, make_run_dir, seed_everything

COMPARISONS = [("P1", "1", "2"), ("P2a", "2", "3"), ("P2b", "1", "3"), ("P3", "3", "4"),
               ("control", "1", "control"), ("winner", "control", "4"), ("exploratory", "1", "4")]


def masked_features(img, mask, filters=DEFAULT_FILTERS, T=3):
    """``residual_features`` counted only on pixels (and pixel pairs) inside ``mask``."""
    n, feats = 2 * T + 1, []
    for name in filters:
        q = _quantize(residual(img, SRM_BANK[name]), T)
        feats.append(np.bincount(q[mask], minlength=n) / max(mask.sum(), 1))
        for a, b, m in ((q[:, :-1], q[:, 1:], mask[:, :-1] & mask[:, 1:]),
                        (q[:-1], q[1:], mask[:-1] & mask[1:])):
            feats.append(np.bincount((a * n + b)[m], minlength=n * n) / max(m.sum(), 1))
    return np.concatenate(feats).astype(np.float32)


def extract(df, payloads):
    """{(split, placement, payload): (plain, map-aware)}, rows sorted by source.

    Row i is the same source image in every array of a split. Validation is not needed.
    """
    out = {}
    d = df[(df.split != "val") & ((df.label == 0) | (df.placement.isin(["random", "adaptive"])
                                                     & df.payload.isin(payloads)))]
    covers = d[d.label == 0].groupby("split").source_id.apply(sorted)
    for (split, placement, payload), g in d.groupby(["split", "placement", "payload"],
                                                    dropna=False):
        if sorted(g.source_id) != covers[split] or g.source_id.duplicated().any():
            raise ValueError(f"{split} {placement} {payload}: need one image per cover source")
        plain, aware = [], []
        for p in g.sort_values("source_id").path:
            img = load_gray(p)
            plain.append(residual_features(img))
            aware.append(masked_features(img, tier_map(img) == 0))
        plain = np.stack(plain)
        name = "cover" if (g.label == 0).all() else placement
        out[split, name, payload] = (plain, np.hstack([plain, np.stack(aware)]))
    return out


def run(cfg, seed=0):
    seed_everything(seed)
    df = pd.read_csv(cfg["splits_csv"])
    run_dir = make_run_dir(cfg["results_dir"], cfg["name"], cfg, seed, cfg["splits_csv"])
    for old in ("rounds.csv", "comparisons.csv", "test_scores.csv"):  # never old scores by new settings
        (run_dir / old).unlink(missing_ok=True)
    F = extract(df, cfg["payloads"])
    test_ids = sorted(df[(df.split == "test") & (df.label == 0)].source_id)  # row order of F
    rounds, comps, scores = [], [], []
    for payload in cfg["payloads"]:
        def fit(placement, k):
            c, s = F["train", "cover", 0.0][k], F["train", placement, payload][k]
            y = np.r_[np.zeros(len(c)), np.ones(len(s))]
            return make_model("logreg", cfg.get("C", 1.0), seed).fit(np.vstack([c, s]), y)

        def test(model, placement, k):
            return (score(model, F["test", "cover", 0.0][k]),
                    score(model, F["test", placement, payload][k]))

        plain_random = fit("random", 0)
        S = {"1": test(plain_random, "random", 0), "2": test(plain_random, "adaptive", 0),
             "3": test(fit("adaptive", 0), "adaptive", 0),
             "4": test(fit("adaptive", 1), "adaptive", 1),
             "control": test(fit("random", 1), "random", 1)}
        for r, (c, s) in S.items():
            rounds.append({"round": r, "payload": payload,
                           "auc": compare_auc(c, s, c, s, n_boot=1)["auc_a"]})
            scores.append(pd.DataFrame({"round": r, "payload": payload, "source_id": test_ids,
                                        "cover": c, "stego": s}))
        for name, a, b in COMPARISONS:
            comps.append({"prediction": name, "from": a, "to": b, "payload": payload,
                          **compare_auc(*S[a], *S[b], n_boot=cfg.get("n_boot", 1000))})
    rounds, comps = pd.DataFrame(rounds), pd.DataFrame(comps)
    rounds.to_csv(run_dir / "rounds.csv", index=False)
    comps.to_csv(run_dir / "comparisons.csv", index=False)
    pd.concat(scores).to_csv(run_dir / "test_scores.csv", index=False)
    print(rounds.pivot(index="round", columns="payload", values="auc").round(4).to_string())
    print(comps.round(4).to_string(index=False))
    return rounds, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/duel.yaml")
    a = ap.parse_args()
    run(load_config(a.config))


if __name__ == "__main__":
    main()
