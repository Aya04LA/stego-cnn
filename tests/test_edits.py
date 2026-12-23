import cv2
import numpy as np
import pandas as pd
import pytest
import torch

import src.localize as localize
from src.build_dataset import synthetic_image
from src.edits import KINDS, make_edit, moved, random_region, sample_edit
from src.models.localizer import LOCALIZERS
from src.utils import load_config


def photos(n=2, size=128):
    rng = np.random.default_rng(0)
    return [synthetic_image(rng, size) for _ in range(n)]


def test_regions_are_inside_and_have_the_asked_area():
    rng = np.random.default_rng(1)
    for _ in range(100):
        m = random_region((256, 256), rng, 0.02, 0.2)
        assert set(np.unique(m)) == {0, 1}
        assert 0.012 < m.mean() < 0.24


@pytest.mark.parametrize("kind", KINDS)
def test_edit_changes_only_the_marked_region(kind):
    img, donor = photos()
    before = img.copy()
    for seed in range(8):
        out, mask = make_edit(img, donor, kind, np.random.default_rng(seed))
        near = cv2.dilate(mask, np.ones((17, 17), np.uint8))  # softened edges reach a few pixels
        assert np.array_equal(out[near == 0], img[near == 0])
        assert (out[mask == 1] != img[mask == 1]).mean() > 0.5
    assert np.array_equal(img, before)


def test_moved_puts_the_origin_on_the_target():
    img = photos(1)[0]
    out = moved(img, img.shape, target=(40, 50), origin=(70, 30))
    assert np.array_equal(out[45:56, 35:46], img[25:36, 65:76])
    turned = moved(img, img.shape, (40, 50), (70, 30), scale=1.3, angle=15)
    assert abs(int(turned[50, 40]) - int(img[30, 70])) <= 1


def test_copy_move_comes_from_the_same_photo_and_splice_from_the_donor():
    dark, bright = np.full((128, 128), 20, np.uint8), np.full((128, 128), 220, np.uint8)
    out, _ = make_edit(dark, bright, "copy-move", np.random.default_rng(0))
    assert out.max() == 20
    outs = [make_edit(dark, bright, "splice", np.random.default_rng(s))[0].max() for s in range(5)]
    assert max(outs) > 60


def test_clean_and_edited_get_the_same_processing():
    """JPEG or blur must not tell the two classes apart."""
    img, donor = photos(size=64)
    rows = [sample_edit(img, donor, np.random.default_rng(s)) for s in range(600)]
    clean = np.array([k == "clean" for *_, k, _ in rows])
    comp = np.array([q > 0 for *_, q in rows])
    assert abs(clean.mean() - 0.5) < 0.07
    assert abs(comp[clean].mean() - comp[~clean].mean()) < 0.1
    assert all(m.max() == (k != "clean") for _, m, k, _ in rows)


@pytest.fixture
def covers(tmp_path):
    rows = []
    for i, img in enumerate(photos(12)):
        p = tmp_path / f"{i}.png"
        cv2.imwrite(str(p), img)
        rows.append([f"s{i}", "train" if i < 4 else "val" if i < 8 else "test", str(p), 0])
    df = pd.DataFrame(rows, columns=["source_id", "split", "path", "label"])
    df.to_csv(tmp_path / "splits.csv", index=False)
    return df


def test_donor_is_another_photo_of_the_same_split(covers, monkeypatch):
    ds = localize.EditDataset(localize.covers_of(covers, "val"), {}, seed=0)
    used = []
    monkeypatch.setattr(localize, "sample_edit",
                        lambda img, donor, *a: used.append((img, donor)) or (img, img * 0, "clean", 0))
    for i in range(4):
        for s in range(6):
            ds.sample(i, np.random.default_rng(s))
    assert all(not np.array_equal(a, b) for a, b in used)
    assert set(ds.cache) == {p for _, p in ds.covers}


def test_validation_edits_are_fixed(covers):
    a, b = (localize.EditDataset(localize.covers_of(covers, "val"), {}) for _ in range(2))
    for i in range(4):
        assert torch.equal(a[i][0], b[i][0]) and torch.equal(a[i][1], b[i][1])
    assert a.info == b.info


def test_edit_run_writes_metrics_and_a_loadable_model(covers, tmp_path):
    cfg = {**load_config("configs/localize_edits_smoke.yaml"),
           "splits_csv": str(tmp_path / "splits.csv"), "results_dir": str(tmp_path)}
    row = localize.run(cfg, 0, "configs/localize_edits_smoke.yaml", do_test=True)
    assert row["test_image_n"] == 4
    model, ck = localize.load_localizer(tmp_path / "localize_edits_smoke_s0" / "localizer.pt")
    assert ck["task"] == "edits" and 0 <= ck["image_threshold"] <= 1
    assert not model.training


def test_edit_summary_counts_by_kind():
    masks = np.zeros((4, 10, 10))
    masks[1:, :5] = 1
    probs = np.where(masks > 0, 0.9, 0.1)
    probs[3] = 0.1  # missed removal
    info = [("clean", 0), ("splice", 80), ("copy-move", 0), ("removal", 0)]
    m = localize.summarize_edits(probs, masks, 0.5, 0.5, info)
    assert m["splice_pixel_f1"] == m["copy_move_pixel_f1"] == m["jpeg_pixel_f1"] == 1
    assert m["removal_pixel_f1"] == 0 and m["removal_flagged"] == 0
    assert m["image_recall"] == pytest.approx(2 / 3) and m["image_fp"] == 0
    assert m["all_marked_f1"] == pytest.approx(2 / 3)


@pytest.mark.parametrize("shape", [(256, 256), (100, 90), (300, 520), (192, 193)])
def test_probability_map_keeps_the_size(shape):
    torch.manual_seed(0)
    model = LOCALIZERS["dilated"]()
    p = localize.probability_map(model, np.random.default_rng(0).integers(0, 256, shape, np.uint8))
    assert p.shape == shape and p.min() >= 0 and p.max() <= 1


def test_tiles_give_the_same_map_as_one_pass():
    torch.manual_seed(0)
    model = LOCALIZERS["dilated"]().eval()  # sees 19 pixels around each pixel, less than the margin
    img = np.random.default_rng(0).integers(0, 256, (300, 400), np.uint8)
    with torch.no_grad():
        whole = torch.sigmoid(model(torch.from_numpy(img.astype(np.float32))[None, None]))[0].numpy()
    tiles = localize.probability_map(model, img)
    assert np.allclose(tiles[32:-32, 32:-32], whole[32:-32, 32:-32], atol=1e-5)
