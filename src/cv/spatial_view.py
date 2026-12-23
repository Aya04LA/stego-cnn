"""Two small views used by both demos (shared, identical in both repositories)."""
import numpy as np

from src.filters import KV, residual


def bit_plane(img, k=0):
    """Bit plane k (0 = LSB) scaled to 0/255 for display."""
    return (((img >> k) & 1) * 255).astype(np.uint8)


def noise_view(img, gain=30):
    """Absolute KV residual, brightened: what is left once the picture is filtered out."""
    return np.clip(np.abs(residual(img, KV)) * gain, 0, 255).astype(np.uint8)
