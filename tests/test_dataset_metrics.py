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
