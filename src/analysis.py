"""Person A analysis: figures and errors by image content and payload.

    python -m src.analysis figures   --splits data/splits.csv --out results/figures
    python -m src.analysis errors    --runs results/cnn_a1_s0 results/cnn_a2_s0 --out results/errors
    python -m src.analysis table     --runs results/*_s* --out results/main_table.csv

``figures``: running-example panel, residual histograms cover vs stego, PSNR/SSIM per payload.
``errors``:  accuracy by payload x texture (smooth / textured) from test_scores_*.csv.
``table``:   AUC mean +- std over seeds per model, payload and placement.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.cv.spatial import figure_panel, imperceptibility
from src.filters import KV, residual
from src.utils import finished_runs, load_gray, pyplot


def figures(splits, out, example=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(splits)
    test = df[df.split == "test"]
    # running example: chosen by id before looking at any score (first test source by default)
    sid = example or sorted(test.source_id.unique())[0]
    rows = df[df.source_id.astype(str) == str(sid)]  # --example is text, BOSSbase ids are ints
    cover = load_gray(rows[rows.label == 0].path.iloc[0])
    st = rows[(rows.label == 1) & (rows.placement == "random")].sort_values("payload")
    stego = load_gray(st.path.iloc[-1])
    figure_panel(cover, stego, out / f"running_example_{sid}.png")

    plt = pyplot()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bins = np.arange(-6.5, 7.5, 1)
    for img, lab in ((cover, "cover"), (stego, f"stego {st.payload.iloc[-1]:.0%}")):
        ax.hist(np.round(residual(img, KV)).ravel(), bins=bins, histtype="step", density=True,
                label=lab, linewidth=1.5)
    ax.set_xlabel("rounded KV residual")
    ax.set_ylabel("density")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "residual_hist.png", dpi=150)
    plt.close(fig)

    recs = []
    for _, r in test[test.label == 1].iterrows():
        c = load_gray(test[(test.source_id == r.source_id) & (test.label == 0)].path.iloc[0])
        recs.append({"payload": r.payload, "placement": r.placement,
                     **imperceptibility(c, load_gray(r.path))})
    imp = pd.DataFrame(recs).groupby(["placement", "payload"]).agg(["mean", "std"])
    imp.to_csv(out / "psnr_ssim.csv")
    print(imp)


def errors(runs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for r in finished_runs(runs):
        for f in glob.glob(str(Path(r) / "test_scores_*.csv")):
            d = pd.read_csv(f)
            d["run"] = Path(r).name
            if "texture" in d:  # only the CNN runs log it
                frames.append(d)
    if not frames:
        raise SystemExit("no CNN test_scores_*.csv found; train with --test first")
    d = pd.concat(frames)
    d["correct"] = (d.pred == d.label).astype(float)
    # covers have payload 0 in the logs of each stage; group by the stage payload
    tab = d.groupby(["run", "payload", "texture"])["correct"].mean().unstack("texture")
    tab.to_csv(out / "accuracy_by_payload_texture.csv")
    print(tab)
    d[d.correct == 0].to_csv(out / "all_errors.csv", index=False)


def check_same_settings(runs):
    """Runs of one experiment may differ only in their seed (and in where files are)."""
    seen = {}
    for r in runs:
        if not (r / "run.json").exists():
            continue
        meta = json.loads((r / "run.json").read_text(encoding="utf-8"))
        cfg = {k: v for k, v in meta["config"].items()
               if k not in ("seeds", "results_dir", "features_cache", "splits_csv")}
        first = seen.setdefault(meta["name"], cfg)
        if first != cfg:
            keys = sorted(k for k in {*first, *cfg} if first.get(k) != cfg.get(k))
            raise SystemExit(f"{meta['name']}: these runs have different settings ({', '.join(keys)}); "
                             "do not average them")


def table(runs, out):
    rows, done = [], finished_runs(runs)
    check_same_settings(done)
    for r in done:
        m = pd.read_csv(r / "metrics.csv")
        m["run"] = r.name
        m["experiment"] = re.sub(r"_s\d+$", "", r.name)  # cnn_a2 and cnn_a2_tuned stay apart
        if "payload" in m:  # localization runs have pixel scores, not one AUC per payload
            rows.append(m)
    if not rows:
        raise SystemExit("none of these runs has one AUC per payload")
    m = pd.concat(rows)
    # deep models write test_auc (they also log val_auc); baselines write auc on test
    m["final_auc"] = m["test_auc"] if "test_auc" in m else float("nan")
    if "auc" in m:
        m["final_auc"] = m["final_auc"].fillna(m["auc"])
    if "placement" not in m:
        m["placement"] = "random"
    m["placement"] = m["placement"].fillna("random")  # runs that do not log it used random
    g = (m.groupby(["experiment", "model", "payload", "placement"])["final_auc"].agg(["mean", "std", "count"])
         .reset_index().rename(columns={"mean": "test_auc_mean", "std": "test_auc_std"}))
    g.to_csv(out, index=False)
    print(g.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("figures")
    f.add_argument("--splits", default="data/splits.csv")
    f.add_argument("--out", default="results/figures")
    f.add_argument("--example", default=None)
    e = sub.add_parser("errors")
    e.add_argument("--runs", nargs="+", required=True)
    e.add_argument("--out", default="results/errors")
    t = sub.add_parser("table")
    t.add_argument("--runs", nargs="+", required=True)
    t.add_argument("--out", default="results/main_table.csv")
    a = ap.parse_args()
    if a.cmd == "figures":
        figures(a.splits, a.out, a.example)
    elif a.cmd == "errors":
        errors(a.runs, a.out)
    else:
        table(a.runs, a.out)


if __name__ == "__main__":
    main()
