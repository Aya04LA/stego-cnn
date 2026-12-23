import numpy as np
import pandas as pd
import pytest

from src.build_dataset import assign_splits, build, center_crop
from src.metrics import choose_threshold, detection_metrics, segmentation_metrics
from src.stego import decode
from src.utils import load_gray


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    cfg = {"out_dir": str(out), "seed": 3, "crop": 64,
           "splits": {"train": 0.6, "val": 0.2, "test": 0.2},
           "payloads": [1.0, 0.1], "placements": ["random", "sequential"]}
    return build(cfg, synthetic=10)


def test_no_source_in_two_splits(tiny):
    assert (tiny.groupby("source_id").split.nunique() == 1).all()


def test_counts_and_columns(tiny):
    assert list(tiny.columns) == ["source_id", "split", "path", "label", "payload", "placement", "seed"]
    assert (tiny.label == 0).sum() == 10 and (tiny.label == 1).sum() == 40


def test_stego_decodes_with_recorded_key(tiny):
    for _, r in tiny[tiny.label == 1].iterrows():
        key = int(r.seed) if r.placement == "random" else None
        assert decode(load_gray(r.path), key) is not None


def test_center_crop_no_resize():
    a = np.arange(300 * 400).reshape(300, 400)
    c = center_crop(a, 256)
    assert c.shape == (256, 256) and c[0, 0] == a[22, 72]


def test_splits_deterministic():
    ids = [f"s{i}" for i in range(100)]
    s1 = assign_splits(ids, {"train": .7, "val": .15, "test": .15}, 0)
    assert s1 == assign_splits(ids, {"train": .7, "val": .15, "test": .15}, 0)
    assert pd.Series(s1).value_counts()["train"] == 70


def test_detection_metrics_perfect():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    t = choose_threshold(y, s)
    m = detection_metrics(y, s, t)
    assert m["auc"] == 1.0 and m["accuracy"] == 1.0 and m["tpr_at_5fpr"] == 1.0


def test_segmentation_metrics():
    t = np.zeros((4, 4), bool); t[:2] = True
    m = segmentation_metrics(t, t)
    assert m["f1"] == 1.0 and m["iou"] == 1.0 and m["mcc"] == pytest.approx(1.0)
    m = segmentation_metrics(t, ~t)
    assert m["f1"] == 0.0 and m["mcc"] == pytest.approx(-1.0)


def test_tpr_counts_at_most_5_percent_false_alarms():
    from src.metrics import tpr_at_fpr
    y = np.r_[np.zeros(100), np.ones(10)]
    covers = np.arange(100)
    assert tpr_at_fpr(y, np.r_[covers, np.full(10, 94.5)]) == 1.0  # 5 covers score higher
    assert tpr_at_fpr(y, np.r_[covers, np.full(10, 93.5)]) == 0.0  # 6 covers score higher


def test_bootstrap_interval_is_95_percent():
    """Here the AUC is the mean of 400 coin flips, so its interval is 2 x 1.96 x 0.025 wide."""
    from src.metrics import compare_auc
    zero, coin = np.zeros(400), np.tile([-1.0, 1.0], 200)
    r = compare_auc(zero, zero, zero, coin, n_boot=4000)
    assert r["diff"] == 0 and r["ci_high"] - r["ci_low"] == pytest.approx(0.098, abs=0.008)


def test_finished_runs_refuses_mixtures(tmp_path):
    import json
    from src.utils import finished_runs
    def make(name, epochs, splits="a", done=True):
        d = tmp_path / name
        d.mkdir()
        meta = {"name": name.rsplit("_s", 1)[0], "splits_sha": splits, "config": {"epochs": epochs}}
        (d / "run.json").write_text(json.dumps(meta))
        if done:
            (d / "metrics.csv").write_text("model\n")
    make("a_s0", 50)
    make("a_s1", 50)
    make("a_s2", 50, done=False)
    make("b_s0", 3)
    assert [r.name for r in finished_runs([tmp_path / "*_s*"])] == ["a_s0", "a_s1", "b_s0"]
    make("a_s3", 3)
    with pytest.raises(SystemExit, match="different lengths"):
        finished_runs([tmp_path / "*_s*"])
    make("c_s0", 3, splits="b")
    with pytest.raises(SystemExit, match="different data splits"):
        finished_runs([tmp_path / "[bc]_s0"])
    with pytest.raises(SystemExit, match="no metrics.csv"):
        finished_runs([tmp_path / "nothing*"])
