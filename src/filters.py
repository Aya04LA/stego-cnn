"""Fixed high-pass filters shared by the CV features and the networks.

KV is the 5x5 "KV" kernel; the SRM bank adds first- and second-order
differences (Fridrich & Kodovsky 2012). Owner: Aya (shared).
"""
import cv2
import numpy as np

KV = np.array([[-1, 2, -2, 2, -1],
               [2, -6, 8, -6, 2],
               [-2, 8, -12, 8, -2],
               [2, -6, 8, -6, 2],
               [-1, 2, -2, 2, -1]], np.float32) / 12


def _pad5(k):
    k = np.asarray(k, np.float32)
    out = np.zeros((5, 5), np.float32)
    r0 = (5 - k.shape[0]) // 2
    c0 = (5 - k.shape[1]) // 2
    out[r0:r0 + k.shape[0], c0:c0 + k.shape[1]] = k
    return out


# All kernels padded to 5x5 so they stack into one conv layer.
SRM_BANK = {
    "kv": KV,
    "d1_h": _pad5([[0, 0, 0], [0, -1, 1], [0, 0, 0]]),
    "d1_v": _pad5([[0, 0, 0], [0, -1, 0], [0, 1, 0]]),
    "d2_h": _pad5([[0, 0, 0], [1, -2, 1], [0, 0, 0]]) / 2,
    "d2_v": _pad5([[0, 1, 0], [0, -2, 0], [0, 1, 0]]) / 2,
    "d2_d": _pad5([[1, 0, 0], [0, -2, 0], [0, 0, 1]]) / 2,
    "sq3x3": _pad5([[-1, 2, -1], [2, -4, 2], [-1, 2, -1]]) / 4,
}


def residual(img, kernel=KV):
    """High-pass residual of a 0..255 image (no /255 scaling)."""
    return cv2.filter2D(img.astype(np.float32), -1, kernel,
                        borderType=cv2.BORDER_REFLECT)


def srm_stack():
    """(n_filters, 5, 5) float32 array, KV first."""
    return np.stack(list(SRM_BANK.values())).astype(np.float32)
