"""Config, seeding, run folders and image IO. Shared by both tracks."""
import glob
import hashlib
import json
import random
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml


def load_config(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def load_gray(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def pyplot():
    """matplotlib with one quiet style and colour-blind-safe colours for every figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "axes.prop_cycle": plt.cycler(color=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                             "#008a17", "#6a4ce2", "#ec4647"]),
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b5b5b5",
        "axes.labelcolor": "#191919", "xtick.color": "#5c5c5c", "ytick.color": "#5c5c5c",
        "axes.grid": False, "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "font.size": 10, "axes.titlesize": 11, "legend.frameon": False, "lines.linewidth": 2})
    return plt


def load_metadata(path):
    return pd.read_csv(path)


def file_sha(path, n=12):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def sources_sha(splits_csv):
    """Hash of "which photo is in which split". The adaptive table of the duel has more rows
    than the usual one, so another file hash, but the same photos in the same splits."""
    d = pd.read_csv(splits_csv)[["source_id", "split"]].drop_duplicates()
    text = "|".join(sorted(f"{a},{b}" for a, b in zip(d.source_id, d.split)))
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def environment():
    """Commit, library versions and device, so that a result can be traced to what made it."""
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                         cwd=Path(__file__).parent) if shutil.which("git") else None
    env = {"commit": git.stdout.strip() if git else "", "python": platform.python_version(),
           "numpy": np.__version__}
    try:
        import torch
        env.update(torch=torch.__version__, device="cuda" if torch.cuda.is_available() else "cpu")
    except ImportError:
        pass
    return env


def clear_outputs(run_dir):
    """Delete the results of an earlier run in this folder before training again.

    metrics.csv is written last, so a folder without it is an unfinished run. Without this,
    a run that stops midway would leave old scores next to its new settings.
    """
    for pattern in ("metrics.csv", "train_log.csv", "test_scores_p*.csv", "errors_p*.csv",
                    "model_p*.pt", "localizer.pt"):
        for f in Path(run_dir).glob(pattern):
            f.unlink()


def make_run_dir(results_dir, name, cfg, seed, splits_csv=None):
    """results/<name>_s<seed>/ with the config, seed and splits.csv hash."""
    run = Path(results_dir) / f"{name}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "seed": seed, "started": datetime.now().isoformat(timespec="seconds"),
            "config": cfg, "environment": environment()}
    if splits_csv and Path(splits_csv).exists():
        meta["splits_sha"] = file_sha(splits_csv)
        meta["sources_sha"] = sources_sha(splits_csv)
    (run / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run


def finished_run(results_dir, name, cfg, seed, splits_csv, tested=False):
    """metrics.csv of this exact run if it is already complete, else None.

    Same settings and same data split. With ``tested``, it must hold test scores too. This is
    what lets a notebook cell be run again after a disconnect without losing finished seeds.
    """
    run = Path(results_dir) / f"{name}_s{seed}"
    if not ((run / "metrics.csv").exists() and (run / "run.json").exists()):
        return None
    meta = json.loads((run / "run.json").read_text(encoding="utf-8"))
    paths = ("seeds", "results_dir", "features_cache", "splits_csv")  # these do not change a result
    old, new = ({k: v for k, v in c.items() if k not in paths}
                for c in (meta["config"], json.loads(json.dumps(cfg))))
    if old != new or meta.get("splits_sha") != file_sha(splits_csv):
        return None
    m = pd.read_csv(run / "metrics.csv")
    if tested and not any(c.startswith("test_") for c in m):
        return None
    print(f"{run.name}: already finished with these settings, kept (--force trains it again)")
    return m


def finished_runs(patterns):
    """Run folders that may be averaged together.

    Expands ``results/*_s*`` (Windows shells do not), skips folders without metrics.csv, and
    refuses to mix data splits, or QUICK and full runs of the same experiment.
    """
    runs = sorted({m for p in patterns for m in glob.glob(str(p))})
    done = [Path(r) for r in runs if (Path(r) / "metrics.csv").exists()]
    if not done:
        raise SystemExit("no metrics.csv found in: " + ", ".join(map(str, patterns)))
    skipped = [Path(r).name for r in runs if Path(r) not in done]
    if skipped:
        print("skipped, no metrics.csv (unfinished, or not a training run):", ", ".join(skipped))
    metas, budgets = [], {}
    for r in done:
        if (r / "run.json").exists():
            meta = json.loads((r / "run.json").read_text(encoding="utf-8"))
            metas.append(meta)
            budget = [meta["config"].get(k) for k in ("curriculum", "epochs", "patience")]
            if budgets.setdefault(meta["name"], budget) != budget:
                raise SystemExit(f"{meta['name']}: these runs were trained for different lengths "
                                 "(QUICK and full?); do not average them")
    key = "sources_sha" if all("sources_sha" in m for m in metas) else "splits_sha"  # older runs
    if len({m.get(key) for m in metas}) > 1:
        raise SystemExit("these runs use different data splits; do not put them in one table")
    return done


def copy_config(path, run_dir):
    shutil.copy(path, Path(run_dir) / "config.yaml")
