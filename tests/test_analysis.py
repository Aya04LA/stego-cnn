import numpy as np
import pandas as pd
from PIL import Image

from src.analysis import figures, table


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


def test_table_keeps_placements_apart(tmp_path):
    """The adaptive A2 must not be averaged with the random A2; old runs have no placement."""
    for name, auc, extra in (("cnn_a2_s0", 0.9, {}), ("cnn_a2_s1", 0.7, {"placement": "random"}),
                             ("cnn_a2_adaptive_s0", 0.5, {"placement": "adaptive"})):
        (tmp_path / name).mkdir()
        pd.DataFrame([{"model": "A2", "payload": 0.1, "test_auc": auc, **extra}]).to_csv(
            tmp_path / name / "metrics.csv", index=False)
    (tmp_path / "duel_s0").mkdir()  # no metrics.csv there, must be skipped
    out = tmp_path / "t.csv"
    table(sorted(tmp_path.glob("*_s*")), out)
    got = pd.read_csv(out).set_index("placement").test_auc_mean
    assert np.isclose(got["random"], 0.8) and np.isclose(got["adaptive"], 0.5)
    table([tmp_path / "cnn_a2_s0"], out)  # only old runs
    assert pd.read_csv(out).placement.tolist() == ["random"]


def test_report_figures(tmp_path, monkeypatch):
    import torch
    from src.build_dataset import build
    from src.cv import figures as cv_figures
    from src.models.localizer import LOCALIZERS
    build({"out_dir": str(tmp_path), "seed": 0, "crop": 192, "payloads": [1.0],
           "placements": ["random"], "splits": {"train": 0.2, "val": 0.2, "test": 0.6}}, synthetic=5)
    torch.save({"model": "dilated", "state": LOCALIZERS["dilated"]().state_dict(), "threshold": 0.5},
               tmp_path / "loc.pt")
    monkeypatch.setattr("sys.argv", ["x", "--splits", str(tmp_path / "splits.csv"), "--out",
                                     str(tmp_path / "f"), "--localizer", str(tmp_path / "loc.pt")])
    cv_figures.main()
    assert {p.name for p in (tmp_path / "f").iterdir()} == {
        "bit_planes.png", "srm_residuals.png", "texture_map.png", "cooccurrence.png",
        "localization_example.png"}


def _fake_run(folder, name, seed, auc, **config):
    import json
    run = folder / f"{name}_s{seed}"
    run.mkdir()
    pd.DataFrame([{"model": "A2", "payload": 0.1, "test_auc": auc}]).to_csv(run / "metrics.csv", index=False)
    (run / "run.json").write_text(json.dumps({"name": name, "splits_sha": "x", "config": config}))


def test_table_averages_seeds_only(tmp_path):
    import pytest
    _fake_run(tmp_path, "cnn_a2", 0, 0.9, lr=1e-3)
    _fake_run(tmp_path, "cnn_a2", 1, 0.7, lr=1e-3)
    _fake_run(tmp_path, "cnn_a2_tuned", 0, 0.5, lr=1e-2)
    out = tmp_path / "t.csv"
    table([tmp_path / "*_s*"], out)
    got = pd.read_csv(out).set_index("experiment")
    assert np.isclose(got.test_auc_mean["cnn_a2"], 0.8) and got["count"]["cnn_a2"] == 2
    assert got["count"]["cnn_a2_tuned"] == 1
    _fake_run(tmp_path, "cnn_a2", 2, 0.1, lr=1e-1)
    with pytest.raises(SystemExit, match="lr"):
        table([tmp_path / "*_s*"], out)


def test_interrupted_classical_run_leaves_no_old_scores(tmp_path, monkeypatch):
    import pytest
    from src.build_dataset import build
    from src.cv import classical
    build({"out_dir": str(tmp_path), "seed": 0, "crop": 64, "payloads": [1.0], "placements": ["random"],
           "splits": {"train": 0.5, "val": 0.25, "test": 0.25}}, synthetic=8)
    cfg = {"name": "c", "results_dir": str(tmp_path / "r"), "splits_csv": str(tmp_path / "splits.csv"), "payloads": [1.0]}
    classical.run(cfg, 0)
    assert (tmp_path / "r" / "c_s0" / "metrics.csv").exists()

    def stop(*a, **k):
        raise KeyboardInterrupt
    monkeypatch.setattr(classical, "make_model", stop)
    with pytest.raises(KeyboardInterrupt):
        classical.run({**cfg, "C": 1e-6}, 0)
    assert not (tmp_path / "r" / "c_s0" / "metrics.csv").exists()
