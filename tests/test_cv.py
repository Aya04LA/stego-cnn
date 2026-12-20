import numpy as np

from src.cv.classical import residual_features
from src.cv.spatial import amplified_difference, bit_plane, imperceptibility, texture_split
from src.filters import KV, residual, srm_stack
from src.stego import encode

rng = np.random.default_rng(1)
img = rng.integers(0, 256, (64, 64), dtype=np.uint8)


def test_kv_kills_constant_and_linear():
    flat = np.full((32, 32), 100, np.uint8)
    assert np.allclose(residual(flat, KV), 0, atol=1e-4)
    ramp = np.tile(np.arange(32, dtype=np.uint8), (32, 1))
    assert np.abs(residual(ramp, KV)[4:-4, 4:-4]).max() < 1e-3


def test_srm_bank_zero_sum():
    assert np.allclose(srm_stack().sum(axis=(1, 2)), 0, atol=1e-6)


def test_bit_plane_and_difference():
    st = encode(img, b"abc", 1)
    assert set(np.unique(bit_plane(img))) <= {0, 255}
    d = amplified_difference(img, st)
    assert d.max() in (0, 127)


def test_imperceptibility_high_psnr():
    m = imperceptibility(img, encode(img, b"x" * 200, 2))
    assert m["psnr"] > 50


def test_residual_features_shape_and_sum():
    f = residual_features(img, filters=("kv",), T=3)
    assert f.shape == (7 + 49 + 49,)
    assert np.isclose(f[:7].sum(), 1.0)


def test_texture_split():
    cls, t = texture_split([1, 2, 3, 4])
    assert list(cls) == ["smooth", "smooth", "textured", "textured"]
