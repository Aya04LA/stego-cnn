import numpy as np
import pytest
import torch

from src.gradcam import gradcam
from src.localize import embed_region
from src.models.cnn import build_model, n_params
from src.models.localizer import LOCALIZERS, weighted_bce


@pytest.mark.parametrize("name", ["A0", "A1", "A2"])
def test_cnn_shapes(name):
    m = build_model(name).eval()
    x = torch.randint(0, 256, (2, 1, 64, 64)).float()
    assert m(x).shape == (2,)
    assert n_params(m) > 0


def test_hpf_is_fixed():
    m = build_model("A2")
    assert "hpf" not in dict(m.named_parameters())


@pytest.mark.parametrize("name", ["dilated", "falsunet"])
def test_localizer_shapes(name):
    m = LOCALIZERS[name]().eval()
    x = torch.randint(0, 256, (2, 1, 64, 64)).float()
    out = m(x)
    assert out.shape == (2, 64, 64)
    loss = weighted_bce(out, torch.zeros(2, 64, 64), 3.0)
    assert torch.isfinite(loss)


def test_embed_region_mask():
    img = np.random.default_rng(0).integers(0, 256, (256, 256), dtype=np.uint8)
    st, mask = embed_region(img, np.random.default_rng(1))
    changed = st != img
    assert not changed[mask == 0].any()
    assert 64 * 64 <= mask.sum() <= 160 * 160


def test_gradcam_is_right_when_visitors_overlap():
    """The demo shares one model between sessions."""
    from concurrent.futures import ThreadPoolExecutor
    torch.manual_seed(0)
    model = build_model("A2").eval()
    images = [np.random.default_rng(i).integers(0, 255, (96, 96), np.uint8) for i in range(6)]
    alone = [gradcam(model, im)[1] for im in images]
    with ThreadPoolExecutor(3) as pool:
        together = [cam for _, cam in pool.map(lambda im: gradcam(model, im), images)]
    for a, b in zip(alone, together):
        assert np.allclose(a, b, atol=1e-4)


def test_localizer_mask_turns_with_its_image(tmp_path):
    """Data augmentation must flip the photo and the true area together."""
    from src.localize import RegionDataset
    from PIL import Image
    flat = tmp_path / "flat.png"
    Image.fromarray(np.full((192, 192), 100, np.uint8)).save(flat)  # any 101 is hidden data
    ds = RegionDataset([("a", str(flat))], {"clean_fraction": 0}, train=True)
    for _ in range(12):
        img, mask = (t.numpy().squeeze() for t in ds[0])
        assert not (img != 100)[mask == 0].any()
        assert 0.4 < (img != 100)[mask == 1].mean() < 0.6


def test_gradcam_runs():
    m = build_model("A1")
    img = np.random.default_rng(0).integers(0, 256, (64, 64)).astype(np.uint8)
    score, cam = gradcam(m, img)
    assert cam.shape == (64, 64) and 0 <= cam.min() and cam.max() <= 1


def test_a1_overfits_tiny_batch():
    """Plan 12.1: the model must be able to memorise a few cover/stego pairs."""
    # Natural-like synthetic covers: on pure uniform noise a +-1 LSB change is
    # statistically invisible, so that would not test the pipeline.
    from src.build_dataset import synthetic_image
    from src.stego import encode, message_length
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    covers = [synthetic_image(rng, 64) for _ in range(4)]
    imgs, ys = [], []
    for c in covers:
        s = encode(c, rng.bytes(message_length(c, 1.0)), 1)
        imgs += [c, s]
        ys += [0.0, 1.0]
    x = torch.from_numpy(np.stack(imgs)).float().unsqueeze(1)
    y = torch.tensor(ys)
    m = build_model("A1")
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(150):
        m.train(); opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x), y)
        loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        acc = ((m(x) > 0).float() == y).float().mean().item()
    assert acc >= 0.75


def test_a2_uses_every_filter():
    from src.filters import srm_stack
    hpf = build_model("A2").hpf[:, 0]
    assert len(hpf) == 7 and torch.allclose(hpf, torch.from_numpy(srm_stack()))
    assert (hpf.abs().amax(dim=(1, 2)) > 0).all()
