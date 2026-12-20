"""Config, seeding, run folders and image IO. Shared by both tracks."""
import hashlib
import json
import random
import shutil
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


def load_metadata(path):
    return pd.read_csv(path)


def file_sha(path, n=12):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:n]


def make_run_dir(results_dir, name, cfg, seed, splits_csv=None):
    """results/<name>_s<seed>/ with the config, seed and splits.csv hash."""
    run = Path(results_dir) / f"{name}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    meta = {"name": name, "seed": seed, "started": datetime.now().isoformat(timespec="seconds"),
            "config": cfg}
    if splits_csv and Path(splits_csv).exists():
        meta["splits_sha"] = file_sha(splits_csv)
    (run / "run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return run


def copy_config(path, run_dir):
    shutil.copy(path, Path(run_dir) / "config.yaml")
