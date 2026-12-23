"""Edited photos with a known mask, to train and test an edit localizer.

The three kinds are the ones El Biach et al. (2021) list for NIST'16: a region pasted from
another photo (splice), a region copied inside the same photo (copy-move), and a region
erased and filled in (removal). We make them ourselves from the dataset covers, so the true
mask is known and donors always come from the same split. They are simpler than the work of a
person with a photo editor.

A model could cheat by learning how the files were made. To prevent that, every image, clean
or edited, goes through the same optional blur before the edit (donors too) and the same optional JPEG
compression after it.
Used by src.localize with ``task: edits``. Owner: Aya.
"""
import cv2
import numpy as np

KINDS = ("splice", "copy-move", "removal")


def random_region(shape, rng, min_area=0.02, max_area=0.2):
    """Binary mask: a rotated ellipse, a rotated rectangle or an irregular blob."""
    h, w = shape
    area = rng.uniform(min_area, max_area) * h * w
    aspect = np.exp(rng.uniform(-0.7, 0.7))
    a, b = np.sqrt(area * aspect / np.pi), np.sqrt(area / aspect / np.pi)  # half axes
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    form = rng.integers(3)
    if form == 0:
        r = np.ones_like(t)
    elif form == 1:
        r = np.sqrt(np.pi) / 2 / np.maximum(np.abs(np.cos(t)), np.abs(np.sin(t)))
    else:
        r = 1 + sum(rng.uniform(-0.25, 0.25) / k * np.cos(k * t + rng.uniform(0, 6.3))
                    for k in range(2, 6))
    x, y, turn = a * r * np.cos(t), b * r * np.sin(t), rng.uniform(0, np.pi)
    x, y = x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn)
    cx = rng.uniform(min(a, w / 2), max(w - a, w / 2))
    cy = rng.uniform(min(b, h / 2), max(h - b, h / 2))
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(np.stack([x + cx, y + cy], 1)).astype(np.int32)], 1)
    return mask


def moved(src, shape, target, origin, scale=1.0, angle=0.0):
    """View of ``src`` where the point ``origin`` lands on ``target`` (both x, y)."""
    c, s = np.cos(np.radians(angle)) / scale, np.sin(np.radians(angle)) / scale
    inverse = np.array([[c, -s, origin[0] - c * target[0] + s * target[1]],
                        [s, c, origin[1] - s * target[0] - c * target[1]]])
    return cv2.warpAffine(src, inverse, shape[::-1], flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REFLECT_101)


def make_edit(img, donor, kind, rng, mask=None):
    """Return (edited image, mask). For copy-move the mask marks the pasted copy only.

    Copying or filling a flat area can change nothing: such an edit is drawn again."""
    for _ in range(20):
        out, m = _draw_edit(img, donor, kind, rng, mask)
        if (out != img)[m > 0].mean() >= 0.1:
            break
    return out, m


def _draw_edit(img, donor, kind, rng, mask):
    if mask is None:
        mask = random_region(img.shape, rng)
    if kind == "removal":
        method = cv2.INPAINT_TELEA if rng.random() < 0.5 else cv2.INPAINT_NS
        return cv2.inpaint(img, mask, 3, method), mask
    if kind not in KINDS:
        raise ValueError(f"unknown edit: {kind}")
    ys, xs = np.nonzero(mask)
    target = np.array([int(xs.mean()), int(ys.mean())])
    src = donor if kind == "splice" else img
    h, w = src.shape
    for _ in range(100):  # a copy must come from somewhere else in the photo
        origin = np.array([rng.integers(w // 5, w - w // 5), rng.integers(h // 5, h - h // 5)])
        if kind == "splice" or np.hypot(*(origin - target)) >= min(h, w) / 6:
            break
    scale, angle = (rng.uniform(0.7, 1.4), rng.uniform(-20, 20)) if rng.random() < 0.5 else (1.0, 0.0)
    patch = moved(src, img.shape, target, origin, scale, angle).astype(np.float32)
    inside = mask > 0
    if kind == "splice":  # an editor matches the brightness, more or less
        patch += rng.uniform(0, 1) * (img[inside].mean() - patch[inside].mean())
    alpha = mask.astype(np.float32)
    if rng.random() < 0.7:  # softened edge
        alpha = cv2.GaussianBlur(alpha, (0, 0), rng.uniform(0.5, 2.0))
    out = alpha * patch + (1 - alpha) * img
    return np.clip(np.round(out), 0, 255).astype(np.uint8), mask


def jpeg(img, quality):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])[1],
                        cv2.IMREAD_GRAYSCALE)


def sample_edit(img, donor, rng, clean_fraction=0.5, jpeg_fraction=0.5):
    """One example: (image, mask, kind, JPEG quality or 0). Clean images are kind ``clean``."""
    img, donor = (cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 0.8)) if rng.random() < 0.3 else x
                  for x in (img, donor))
    if rng.random() < clean_fraction:
        kind, mask = "clean", np.zeros_like(img)
    else:
        kind = KINDS[rng.integers(len(KINDS))]
        img, mask = make_edit(img, donor, kind, rng)
    quality = 0
    if rng.random() < jpeg_fraction:
        quality = int(rng.integers(70, 101))
        img = jpeg(img, quality)
    return img, mask, kind, quality
