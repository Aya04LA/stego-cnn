import numpy as np
import pandas as pd
from PIL import Image

from src.analysis import figures


def test_figures_accepts_numeric_example_id(tmp_path):
    """BOSSbase ids are read from CSV as integers, but --example arrives as text."""
    rng = np.random.default_rng(0)
    rows = []
    for sid, split in ((7, "test"), (12, "test"), (3, "val")):
        for label, payload, placement in ((0, 0.0, "none"), (1, 1.0, "random"),
                                          (1, 1.0, "sequential")):
            p = tmp_path / f"{sid}_{label}_{placement}.png"
            Image.fromarray(rng.integers(90, 150, (64, 64)).astype(np.uint8)).save(p)
            rows.append(dict(source_id=sid, split=split, label=label, payload=payload,
                             placement=placement, path=str(p)))
    csv = tmp_path / "splits.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    figures(csv, tmp_path / "fig", example="12")
    assert (tmp_path / "fig" / "running_example_12.png").exists()
