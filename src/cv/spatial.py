"""Person A spatial analysis (plan 5, Person A, steps 1, 2, 4, 5).

Bit planes, amplified differences, high-pass residuals, texture maps and
imperceptibility metrics. PSNR / SSIM need the original image, so they are
reported for invisibility only and are never used as detector features.
"""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from src.filters import KV, SRM_BANK, residual


def bit_plane(img, k=0):
    """Bit plane k (0 = LSB) scaled to 0/255 for display."""
    return (((img >> k) & 1) * 255).astype(np.uint8)


def amplified_difference(cover, stego, gain=127):
    """|stego - cover| * gain, so +-1 changes become visible."""
    d = np.abs(stego.astype(np.int16) - cover.astype(np.int16))
    return np.clip(d * gain, 0, 255).astype(np.uint8)


def residual_map(img, name="kv"):
    return residual(img, SRM_BANK[name])


def local_variance(img, win=7):
    f = img.astype(np.float32)
    mean = cv2.blur(f, (win, win))
    sq = cv2.blur(f * f, (win, win))
    return np.maximum(sq - mean * mean, 0)


def texture_score(img):
    """Median local variance: one scalar per image for smooth/textured split."""
    return float(np.median(local_variance(img)))


def texture_split(scores, threshold=None):
    """Label each image 'smooth' or 'textured'. Threshold defaults to the median,
    and should be computed on train or validation, never on test."""
    scores = np.asarray(scores, float)
    t = float(np.median(scores)) if threshold is None else threshold
    return np.where(scores <= t, "smooth", "textured"), t


def imperceptibility(cover, stego):
    return {
        "psnr": float(peak_signal_noise_ratio(cover, stego, data_range=255)),
        "ssim": float(structural_similarity(cover, stego, data_range=255)),
        "changed_pixels": float(np.mean(cover != stego)),
    }


def figure_panel(cover, stego, path=None):
    """Cover | stego | LSB plane | amplified difference | KV residual."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [(cover, "cover"), (stego, "stego"), (bit_plane(stego), "stego LSB plane"),
              (amplified_difference(cover, stego), "|diff| x127"),
              (np.abs(residual(stego, KV)), "|KV residual|")]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4))
    for ax, (im, title) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return fig
