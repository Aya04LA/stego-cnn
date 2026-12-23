import numpy as np
import pytest

from src.stego import capacity, decode, encode, message_length

rng = np.random.default_rng(0)
img = rng.integers(0, 256, (256, 256), dtype=np.uint8)


def test_roundtrip():
    for key in (None, 42):
        assert decode(encode(img, b"hello", key), key) == b"hello"


def test_clean_image_rejected():
    assert decode(img, 42) is None


def test_wrong_key_rejected():
    assert decode(encode(img, b"hello", 42), 43) is None


def test_empty_message():
    out = decode(encode(img, b"", 42), 42)
    assert out == b"" and out is not None


def test_rounding_and_too_small_payload():
    assert message_length(img, 0.1) == 807
    with pytest.raises(ValueError):
        message_length(img, 0.001)
    with pytest.raises(ValueError):
        message_length(img, 1.5)


def test_full_capacity():
    msg = rng.bytes(message_length(img, 1.0))
    assert decode(encode(img, msg, 1), 1) == msg


def test_too_long_rejected():
    with pytest.raises(ValueError):
        encode(img, b"x" * (capacity(img) + 1))


def test_pixels_change_by_at_most_one():
    out = encode(img, b"x" * 100, 7)
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1


def test_input_not_modified():
    before = img.copy()
    encode(img, b"abc", 3)
    assert np.array_equal(img, before)


def test_rejects_color_and_float():
    with pytest.raises(ValueError):
        encode(np.zeros((8, 8, 3), np.uint8), b"")
    with pytest.raises(ValueError):
        encode(np.zeros((64, 64), np.float32), b"")


def test_tiny_image_decode_is_none():
    assert decode(np.zeros((4, 4), np.uint8)) is None


def test_key_order_is_stable():
    """Old images can be decoded only if NumPy keeps this order for a given key."""
    import hashlib
    order = np.random.default_rng(42).permutation(65536).astype(np.int64)
    assert hashlib.sha256(order.tobytes()).hexdigest()[:16] == "9234d6c4d2e657ef"


def test_clear_outputs_keeps_only_the_settings(tmp_path):
    from src.utils import clear_outputs
    for name in ("metrics.csv", "test_scores_p010.csv", "model_p100.pt", "run.json"):
        (tmp_path / name).write_text("old")
    clear_outputs(tmp_path)
    assert [f.name for f in tmp_path.iterdir()] == ["run.json"]
