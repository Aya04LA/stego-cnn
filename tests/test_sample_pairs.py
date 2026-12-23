import numpy as np
import pandas as pd
import cv2
import pytest

from src.build_dataset import build, synthetic_image
from src.cv import sample_pairs
from src.cv.sample_pairs import usage, usage_map
from src.demo import EXAMPLES, hide_in_area, hide_random, load_example
from src.utils import load_config
from pathlib import Path

PHOTOS = Path(__file__).resolve().parents[1] / "app" / "examples"


def by_hand(img):
    """The definition of the 2003 paper, pair by pair."""
    x = y = same = n = 0
    img = img.astype(int)
    h, w = img.shape
    for i in range(h):
        for j in range(w):
            for a, b in ((i, j + 1), (i + 1, j)):
                if a < h and b < w:
                    u, v = img[i, j], img[a, b]
                    n += 1
                    x += (v % 2 == 0 and u < v) or (v % 2 == 1 and u > v)
                    y += (v % 2 == 0 and u > v) or (v % 2 == 1 and u < v)
                    same += u // 2 == v // 2
    return min(np.roots([same / 2, 2 * x - n, y - x]).real)


def test_matches_the_definition():
    img = load_example(PHOTOS, "Photographer")[:40, :50]
    assert usage(img) == pytest.approx(by_hand(img), abs=1e-9)
    assert usage_map(img, window=201)[20, 20] == pytest.approx(np.clip(by_hand(img), 0, 1), abs=1e-5)


@pytest.mark.parametrize("name", ["Photographer", "Brick wall"])
def test_estimates_the_share_of_used_pixels(name):
    cover = load_example(PHOTOS, name)
    assert abs(usage(cover)) < 0.05
    for payload in (0.1, 0.5, 1.0):
        assert usage(hide_random(cover, payload)) == pytest.approx(payload, abs=0.06)


def test_flat_and_tiny_images_do_not_crash():
    for img in (np.zeros((30, 30), np.uint8), np.full((1, 1), 7, np.uint8), np.full((2, 3), 255, np.uint8)):
        assert np.isfinite(usage(img))
        assert usage_map(img).shape == img.shape and np.isfinite(usage_map(img)).all()


def test_mask_limits_the_pairs():
    cover = load_example(PHOTOS, "Brick wall")
    stego, area = hide_in_area(cover, 160)
    assert usage(stego, area) > 0.9 and abs(usage(cover, area)) < 0.05
    assert usage(stego, np.ones(cover.shape, bool)) == usage(stego)


def test_map_points_at_the_area():
    cover = load_example(PHOTOS, "Brick wall")
    stego, area = hide_in_area(cover, 112)
    m = usage_map(stego)
    assert m[area].mean() > 0.6 > 0.15 > m[~area].mean()


def test_unreliable_places_are_zero():
    noise = np.random.default_rng(0).integers(0, 256, (120, 120), np.uint8)
    m, ok = usage_map(noise, min_same=0.1, with_reliable=True)
    assert not ok.any() and m.max() == 0


def test_evaluation_uses_validation_for_the_threshold(tmp_path, monkeypatch):
    cfg = {**load_config("configs/smoke.yaml"), "out_dir": str(tmp_path)}
    build(cfg, synthetic=20)
    seen = []
    choose = sample_pairs.choose_threshold
    monkeypatch.setattr(sample_pairs, "choose_threshold",
                        lambda y, s: seen.append(len(y)) or choose(y, s))
    df = pd.read_csv(tmp_path / "splits.csv")
    out = sample_pairs.evaluate({"name": "sp", "splits_csv": str(tmp_path / "splits.csv"),
                                 "results_dir": str(tmp_path), "payloads": [1.0],
                                 "placements": ["random"]})
    assert seen == [2 * df[df.split == "val"].source_id.nunique()]
    assert out.n.tolist() == [2 * df[df.split == "test"].source_id.nunique()]
