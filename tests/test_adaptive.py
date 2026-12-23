import numpy as np
import pandas as pd
import pytest

from src.adaptive import (adaptive_order, build_adaptive, decode_adaptive, encode_adaptive,
                          figure, texture_map, tier_map)
from src.build_dataset import build, synthetic_image
from src.metrics import compare_auc
from src.stego import decode, message_length
from src.utils import load_gray

img = synthetic_image(np.random.default_rng(3), 64)


def test_texture_map_matches_direct_sum():
    x = (img >> 1).astype(int)
    for i, j in ((10, 10), (5, 50), (30, 31)):  # away from the border
        want = sum(abs(2 * x[a, b] - x[a, b - 1] - x[a, b + 1])
                   + abs(2 * x[a, b] - x[a - 1, b] - x[a + 1, b])
                   for a in range(i - 3, i + 4) for b in range(j - 3, j + 4))
        assert texture_map(img)[i, j] == want


def test_texture_map_prefers_noise_to_a_smooth_ramp():
    ramp = np.tile(np.arange(0, 128, 4, dtype=np.uint8), (32, 1))  # high variance, predictable
    noise = np.random.default_rng(0).integers(96, 106, (32, 32)).astype(np.uint8)
    m = texture_map(np.hstack([ramp, noise]))
    assert m[:, 4:28].max() < m[:, 36:60].min()


@pytest.mark.parametrize("payload", [1.0, 0.5, 0.1])
def test_map_survives_embedding_and_message_decodes(payload):
    msg = np.random.default_rng(0).bytes(message_length(img, payload))
    st = encode_adaptive(img, msg, 7)
    assert np.array_equal(tier_map(st), tier_map(img))
    assert np.abs(st.astype(int) - img).max() == 1
    assert decode_adaptive(st, 7) == msg
    assert decode_adaptive(st, 8) is None
    assert decode(st, 7) is None  # the random-placement decoder must not read it


def test_small_message_stays_in_the_most_textured_tier():
    st = encode_adaptive(img, bytes(message_length(img, 0.1)), 7)
    assert (st != img).any()
    assert (tier_map(img)[st != img] == 0).all()


def test_tiers_go_from_most_to_least_textured():
    m, t = texture_map(img), tier_map(img)
    for k in range(3):
        assert m[t == k].min() >= m[t == k + 1].max()
    assert (np.diff(t.ravel()[adaptive_order(img, 5)]) >= 0).all()


def test_order_visits_every_pixel_once():
    assert np.array_equal(np.sort(adaptive_order(img, 1)), np.arange(img.size))
    flat = np.full((32, 32), 255, np.uint8)  # all ties
    assert np.array_equal(np.sort(adaptive_order(flat, 1)), np.arange(flat.size))


def test_build_adaptive_keeps_original_rows_and_messages(tmp_path):
    cfg = {"out_dir": str(tmp_path), "seed": 0, "crop": 64, "payloads": [1.0, 0.1],
           "splits": {"train": 0.4, "val": 0.2, "test": 0.4}, "placements": ["random", "sequential"]}
    build(cfg, synthetic=5)
    before = (tmp_path / "splits.csv").read_bytes()
    res = build_adaptive(tmp_path / "splits.csv", tmp_path)
    assert (tmp_path / "splits.csv").read_bytes() == before
    old = pd.read_csv(tmp_path / "splits.csv")
    assert list(res.path[:len(old)]) == list(old.path)
    ada = res[res.placement == "adaptive"]
    rnd = res[res.placement == "random"].set_index(["source_id", "payload"])
    assert len(ada) == len(rnd) == 10
    for r in ada.itertuples():
        twin = rnd.loc[(r.source_id, r.payload)]
        assert r.split == twin.split
        msg = decode_adaptive(load_gray(r.path), int(r.seed))
        assert msg is not None and msg == decode(load_gray(twin.path), int(twin.seed))
    figure(res, tmp_path / "f.png")
    assert (tmp_path / "f.png").exists()


def test_compare_auc():
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0)
    c, s = rng.normal(0, 1, 200).round(1), rng.normal(1, 1, 200).round(1)  # rounding makes ties
    r = compare_auc(c, s, c, c, n_boot=200)
    assert r["auc_a"] == pytest.approx(roc_auc_score(np.r_[np.zeros(200), np.ones(200)], np.r_[c, s]))
    assert r["auc_b"] == pytest.approx(0.5)
    assert r["ci_high"] < 0
    same = compare_auc(c, s, c, s, n_boot=50)
    with pytest.raises(ValueError):
        compare_auc(c, s, c, s[:-1])
    assert same["diff"] == same["ci_low"] == same["ci_high"] == 0
