"""Helpers for the "Try an example" tab of the demos.

The experiments hide random bytes, so the demo must too: ordinary text is not
random (its bits are uneven), and the chi-square attack can miss it even when the
image is full.
Owner: Aya (shared module, identical in both repositories).
"""
import json
from pathlib import Path

import cv2
import numpy as np

from src.build_dataset import center_crop
from src.stego import encode, message_length

EXAMPLES = {
    "Photographer": "camera.png",
    "Brick wall": "brick.png",
    "Gravel (hard case)": "gravel.png",
}
PAYLOADS = {"100 %": 1.0, "50 %": 0.5, "10 %": 0.1}


def load_example(folder, name):
    img = cv2.imread(str(Path(folder) / EXAMPLES[name]), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"example image missing: {EXAMPLES[name]}")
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
