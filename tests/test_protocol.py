"""The rules behind every number: train only for fitting, validation for the threshold."""
import numpy as np
import pandas as pd
import pytest
import torch

import src.cv.classical as classical
import src.localize as localize
import src.train_cnn as train_cnn
from src.build_dataset import build
from src.metrics import choose_threshold
from src.models.cnn import build_model
from src.utils import load_config, load_gray


@pytest.fixture
def data(tmp_path):
    build({"out_dir": str(tmp_path), "seed": 0, "crop": 64, "payloads": [1.0, 0.1],
           "placements": ["random", "sequential"],
           "splits": {"train": 0.4, "val": 0.3, "test": 0.3}}, synthetic=16)
    return tmp_path


def ids(df, split):
    return sorted(df[(df.split == split) & (df.label == 0)].source_id)


def test_pairs_match_source_split_payload_and_label(data):
    df = pd.read_csv(data / "splits.csv").set_index("path", drop=False)
    pairs = train_cnn.make_pairs(df, "val", 0.1, "sequential")
    assert [p[0] for p in pairs] == ids(df, "val")
    for sid, c, s in pairs:
        assert (df.source_id[c], df.label[c]) == (sid, 0)
        assert (df.source_id[s], df.payload[s], df.placement[s]) == (sid, 0.1, "sequential")
    x, y = train_cnn.PairDataset(pairs)[0]
    assert y.tolist() == [0, 1]
    assert np.array_equal(x[0, 0].numpy(), load_gray(pairs[0][1]))
    assert np.array_equal(x[1, 0].numpy(), load_gray(pairs[0][2]))


def test_augmentation_is_shared_by_the_pair_and_changes_each_epoch(data):
    pairs = train_cnn.make_pairs(pd.read_csv(data / "splits.csv"), "train", 1.0)
    ds = train_cnn.PairDataset(pairs, train=True, seed=0)
    epochs = []
    for ds.epoch in range(6):
        for i in range(len(ds)):
            x = ds[i][0]
            assert (x[0] - x[1]).abs().max() <= 1  # the two images stay aligned
        epochs.append(torch.cat([ds[i][0][:1] for i in range(len(ds))]))
    assert not all(torch.equal(epochs[0], e) for e in epochs[1:])
    ds.epoch = 0
    assert torch.equal(ds[0][0][0], epochs[0][0])  # same seed and epoch: same transform


def test_best_epoch_is_restored(data, monkeypatch):
    pairs = train_cnn.make_pairs(pd.read_csv(data / "splits.csv"), "train", 1.0)[:2]
    states, y = [], np.array([0.0, 1.0])

    def fake_predict(model, *a):  # perfect after the first epoch, wrong after the second
        states.append({k: v.clone() for k, v in model.state_dict().items()})
        return y, (y if len(states) == 1 else -y), None, None

    monkeypatch.setattr(train_cnn, "predict", fake_predict)
    model = build_model("A1")
    cfg = {"lr": 0.01, "weight_decay": 0, "batch_pairs": 2, "epochs": 2}
    assert train_cnn.train_stage(model, pairs, pairs, cfg, "cpu", 0, []) == 1.0
    now = model.state_dict()
    assert all(torch.equal(now[k], states[0][k]) for k in now)
    assert any(not torch.equal(now[k], states[1][k]) for k in now)


def test_cnn_fits_on_train_and_picks_threshold_on_validation(data, monkeypatch):
    df = pd.read_csv(data / "splits.csv")
    seen, real = [], train_cnn.train_stage
    monkeypatch.setattr(train_cnn, "train_stage", lambda m, tr, va, *a: (
        seen.append(([p[0] for p in tr], [p[0] for p in va])), real(m, tr, va, *a))[1])
    cfg = {**load_config("configs/cnn_smoke.yaml"), "splits_csv": str(data / "splits.csv"),
           "results_dir": str(data), "curriculum": [{"payload": 1.0, "epochs": 1}]}
    train_cnn.run(cfg, 0, "configs/cnn_smoke.yaml", do_test=True)
    assert seen == [(ids(df, "train"), ids(df, "val"))]
    run = data / "cnn_smoke_s0"
    ck = torch.load(run / "model_p100.pt")
    model = build_model(ck["model"])
    model.load_state_dict(ck["state"])
    y, s, _, _ = train_cnn.predict(model, train_cnn.make_pairs(df, "val", 1.0), "cpu")
    assert ck["threshold"] == pytest.approx(choose_threshold(y, s), abs=1e-5)
    scores = pd.read_csv(run / "test_scores_p100.csv")
    assert sorted(set(scores.source_id)) == ids(df, "test")


def test_baseline_fits_on_train_and_picks_threshold_on_validation(data, monkeypatch):
    """Features are replaced by row numbers, so the calls show which images were used."""
    df = pd.read_csv(data / "splits.csv")
    calls = {}

    class Model:
        def fit(self, X, y):
            calls["fit"] = X

    monkeypatch.setattr(classical, "features_for", lambda d, **kw: d.index.to_numpy())
    monkeypatch.setattr(classical, "make_model", lambda *a: Model())
    monkeypatch.setattr(classical, "score", lambda m, X: X.astype(float))
    monkeypatch.setattr(classical, "choose_threshold",
                        lambda y, s: calls.update(val=s) or choose_threshold(y, s))
    classical.run({"name": "c", "splits_csv": str(data / "splits.csv"), "results_dir": str(data),
                   "payloads": [0.1], "placement": "sequential"}, 0)
    for split, used in (("train", calls["fit"]), ("val", calls["val"])):
        rows = df.loc[used.astype(int)]
        assert set(rows.split) == {split} and len(rows) == 2 * len(ids(df, split))
        stego = rows[rows.label == 1]
        assert set(stego.payload) == {0.1} and set(stego.placement) == {"sequential"}


def test_localizer_picks_threshold_on_validation(data, monkeypatch):
    df = pd.read_csv(data / "splits.csv")
    mark = {"val": 0.25, "test": 0.75}
    split_of = df[df.label == 0].set_index("source_id").split

    def fake_predict(model, ds, *a, **k):
        p = mark[split_of[ds.covers[0][0]]]
        return np.full((2, 4, 4), p), np.ones((2, 4, 4))

    seen = []
    monkeypatch.setattr(localize, "predict", fake_predict)
    monkeypatch.setattr(localize, "choose_pixel_threshold", lambda p, m: seen.append(p.max()) or 0.5)
    cfg = {**load_config("configs/localize_smoke.yaml"), "splits_csv": str(data / "splits.csv"),
           "results_dir": str(data), "epochs": 1, "min_side": 16, "max_side": 32}
    row = localize.run(cfg, 0, "configs/localize_smoke.yaml", do_test=True)
    assert seen == [0.25] and row["test_pixel_f1"] == 1.0
