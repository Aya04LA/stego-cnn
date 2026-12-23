"""Helpers for the two demo apps: examples, uploads and maps.

The experiments hide random bytes, so the demo must too: ordinary text is not
random (its bits are uneven), and the chi-square attack can miss it even when the
image is full.
Owner: Aya (shared module, identical in both repositories).
"""
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.build_dataset import center_crop
from src.stego import encode, message_length

EXAMPLES = {
    "Photographer": "camera.png",
    "Brick wall": "brick.png",
    "Gravel (hard case)": "gravel.png",
}
PAYLOADS = {"100 %": 1.0, "50 %": 0.5, "10 %": 0.1}


def load_example(folder, name, files=EXAMPLES):
    img = cv2.imread(str(Path(folder) / files[name]), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"example image missing: {files[name]}")
    return img


def hide_random(img, payload, key=42, seed=0):
    """Hide random bytes filling ``payload`` (0 to 1) of the image, as in the experiments."""
    n = message_length(img, payload)
    return encode(img, np.random.default_rng(seed).bytes(n), key)


def model_view(img, size=256):
    """The central crop the models were trained on, or None if the image is too small.

    It also keeps a large photo from filling the memory of the demo server.
    """
    return center_crop(img, size) if min(img.shape) >= size else None


def verdict(score, threshold):
    return "stego" if score >= threshold else "cover"


def outcome(score, threshold, is_stego):
    """Name the four possible outcomes, so a wrong answer is shown as wrong."""
    flagged = score >= threshold
    if is_stego:
        return "correct: message detected" if flagged else "wrong: message missed"
    return "wrong: false alarm" if flagged else "correct: clean image"


def load_card(path):
    """Facts about the shipped checkpoint (models/card.json)."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


MAX_PIXELS = 25_000_000  # 5000 x 5000: enough for a phone photo, safe for a small server


def read_photo(file):
    """Open an upload. Returns (grayscale uint8 array, was_converted).

    Raises ValueError with a sentence that can be shown to the user."""
    try:
        im = Image.open(file)
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("This image is too large. Use one under 25 megapixels.")
        if im.mode.startswith("I") or im.mode == "F":  # converting these to 8 bits destroys them
            raise ValueError("This image has more than 8 bits per pixel. Save it as an 8-bit PNG.")
        return np.array(im.convert("L"), dtype=np.uint8), im.mode != "L"
    except (OSError, SyntaxError, Image.DecompressionBombError) as e:
        raise ValueError("This file could not be read as an image.") from e


def hide_in_area(img, side, seed=0):
    """Random bits in one square of the image. Returns (stego, area mask).

    As in the localization experiments: the mask marks the whole area, although about half of
    its pixels keep their value."""
    rng = np.random.default_rng(seed)
    side = min(side, *img.shape)
    top, left = (int(rng.integers(0, n - side + 1)) for n in img.shape)
    area = (slice(top, top + side), slice(left, left + side))
    out, mask = img.copy(), np.zeros(img.shape, bool)
    out[area] = (out[area] & 0xFE) | rng.integers(0, 2, (side, side), dtype=np.uint8)
    mask[area] = True
    return out, mask


def tint(img, strength, color=(255, 60, 60), most=0.65):
    """The photo in gray with ``strength`` (0 to 1 per pixel) painted over it."""
    a = most * np.clip(np.asarray(strength, np.float32), 0, 1)[..., None]
    return (np.stack([img] * 3, -1) * (1 - a) + np.array(color, np.float32) * a).astype(np.uint8)


def outline(rgb, mask, color=(80, 220, 255)):
    """Draw the border of ``mask`` on an RGB image."""
    edges, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(rgb.copy(), edges, -1, color, 2)


def found(truth, marked):
    """(share of the true area that was marked, share of the rest wrongly marked)."""
    truth, marked = np.asarray(truth, bool), np.asarray(marked, bool)
    return (float(marked[truth].mean()) if truth.any() else 0.0,
            float(marked[~truth].mean()) if (~truth).any() else 0.0)
