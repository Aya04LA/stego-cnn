import numpy as np
import pytest

import src.duel as duel
from src.adaptive import build_adaptive, tier_map
from src.build_dataset import build
from src.cv.classical import residual_features
from src.duel import extract, masked_features, run
from src.utils import load_gray

CFG = {"seed": 0, "crop": 64, "payloads": [1.0, 0.1], "placements": ["random"],
       "splits": {"train": 0.5, "val": 0.2, "test": 0.3}}


def test_full_mask_equals_plain_features():
    img = np.random.default_rng(0).integers(0, 256, (64, 64), dtype=np.uint8)
    assert np.allclose(masked_features(img, np.ones_like(img, bool)), residual_features(img))


def test_duel_runs_end_to_end(tmp_path):
    build({**CFG, "out_dir": str(tmp_path)}, synthetic=12)
    build_adaptive(tmp_path / "splits.csv", tmp_path)
    rounds, comps = run({"name": "duel", "splits_csv": str(tmp_path / "splits_adaptive.csv"),
                         "results_dir": str(tmp_path / "r"), "payloads": [1.0, 0.1], "n_boot": 20})
    assert set(rounds["round"]) == {"1", "2", "3", "4", "control"} and len(rounds) == 10
    assert rounds.auc.between(0, 1).all()
    assert (comps.ci_low <= comps.ci_high).all()
    auc = rounds.set_index(["round", "payload"]).auc
    diff = comps.set_index(["prediction", "payload"])["diff"]
    for name, a, b in (("P1", "1", "2"), ("P2a", "2", "3"), ("P2b", "1", "3"), ("P3", "3", "4"),
                       ("control", "1", "control"), ("winner", "control", "4"),
                       ("exploratory", "1", "4")):  # as defined in PREDICTIONS.md
        assert np.isclose(diff[name, 0.1], auc[b, 0.1] - auc[a, 0.1])


def test_extract_pairs_rows_by_source(tmp_path):
    build({**CFG, "out_dir": str(tmp_path)}, synthetic=12)
    df = build_adaptive(tmp_path / "splits.csv", tmp_path)
    want, got = extract(df, [0.1]), extract(df.sample(frac=1, random_state=0), [0.1])
    assert set(want) == set(got) and not any(k[0] == "val" for k in want)
    assert all(np.array_equal(want[k][1], got[k][1]) for k in want)
    first = df[(df.split == "test") & (df.placement == "adaptive") & (df.payload == 0.1)]
    img = load_gray(first.sort_values("source_id").path.iloc[0])
    assert np.array_equal(want["test", "adaptive", 0.1][1][0],
                          np.r_[residual_features(img), masked_features(img, tier_map(img) == 0)])
    lost = first.index[0]
    for bad in (df.drop(lost), df.loc[[*df.index, lost]]):
        with pytest.raises(ValueError):
            extract(bad, [0.1])


def test_each_round_trains_and_tests_on_the_right_images(tmp_path, monkeypatch):
    """Every array holds its own name, so the calls show which images each round used."""
    build({**CFG, "out_dir": str(tmp_path)}, synthetic=12)
    build_adaptive(tmp_path / "splits.csv", tmp_path)

    def fake_extract(df, payloads):
        n = df[df.label == 0].groupby("split").size()
        names = [("cover", 0.0)] + [(pl, p) for pl in ("random", "adaptive") for p in payloads]
        return {(s, pl, p): [np.full((n[s], 1), f"{s} {pl} {p} {k}") for k in ("plain", "map")]
                for s in ("train", "test") for pl, p in names}

    class Model:
        def fit(self, X, y):
            self.seen = [set(X[y == v, 0]) for v in (0, 1)]
            return self

    calls = []
    monkeypatch.setattr(duel, "extract", fake_extract)
    monkeypatch.setattr(duel, "make_model", lambda *a: Model())
    monkeypatch.setattr(duel, "score",
                        lambda m, X: calls.append((*m.seen, set(X[:, 0]))) or np.zeros(len(X)))
    run({"name": "d", "splits_csv": str(tmp_path / "splits_adaptive.csv"),
         "results_dir": str(tmp_path / "r"), "payloads": [0.1], "n_boot": 2})
    want = []
    for train, test, k in (("random", "random", "plain"), ("random", "adaptive", "plain"),
                           ("adaptive", "adaptive", "plain"), ("adaptive", "adaptive", "map"),
                           ("random", "random", "map")):
        seen = ({f"train cover 0.0 {k}"}, {f"train {train} 0.1 {k}"})
        want += [(*seen, {f"test cover 0.0 {k}"}), (*seen, {f"test {test} 0.1 {k}"})]
    assert calls == want
