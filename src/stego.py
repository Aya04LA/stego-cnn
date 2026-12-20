"""LSB replacement encoder / decoder (frozen spec, plan section 4).

Bit format: MAGIC (4 bytes) | LENGTH (4 bytes, big endian) | MESSAGE | CRC32 (4 bytes)
Placement:  key=None -> sequential from the top left; key=int -> pixel order
            from np.random.default_rng(key).permutation.

The key only chooses pixel positions. It is NOT encryption.
Owner: Aya (shared module, identical in both repositories).
"""
import zlib

import numpy as np

MAGIC = b"STG1"
OVERHEAD = 12  # magic + length + crc


def _order(n, key):
    if key is None:  # sequential placement
        return np.arange(n)
    return np.random.default_rng(key).permutation(n)


def _check(img):
    if not isinstance(img, np.ndarray) or img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError("expected a grayscale uint8 image")


def encode(img, message: bytes, key=None):
    """Return a copy of ``img`` with ``message`` hidden in its LSBs."""
    _check(img)
    payload = (MAGIC + len(message).to_bytes(4, "big") + message
               + zlib.crc32(message).to_bytes(4, "big"))
    bits = np.unpackbits(np.frombuffer(payload, dtype=np.uint8))
    if bits.size > img.size:
        raise ValueError("message too long for this image")
    flat = img.flatten()  # flatten() returns a copy
    idx = _order(flat.size, key)[:bits.size]
    flat[idx] = (flat[idx] & 0xFE) | bits
    return flat.reshape(img.shape)


def decode(img, key=None):
    """Return the message, or None if no valid message is found.

    An empty message is valid and returns b"". Always test ``is None``.
    """
    _check(img)
    flat = img.flatten()
    if flat.size < OVERHEAD * 8:
        return None
    order = _order(flat.size, key)

    def read(start, n_bytes):
        idx = order[start * 8:(start + n_bytes) * 8]
        return np.packbits(flat[idx] & 1).tobytes()

    if read(0, 4) != MAGIC:
        return None
    length = int.from_bytes(read(4, 4), "big")
    if length > flat.size // 8 - OVERHEAD:
        return None
    message = read(8, length)
    crc = int.from_bytes(read(8 + length, 4), "big")
    return message if zlib.crc32(message) == crc else None


def message_length(img, payload):
    """Message bytes needed to reach a payload fraction (0 to 1). Rounds down."""
    if not 0 <= payload <= 1:
        raise ValueError("payload out of range")
    n = int(img.size * payload) // 8 - OVERHEAD
    if n < 0:
        raise ValueError("payload too small for the header")
    return n


def capacity(img):
    """Largest message (bytes) that fits in ``img``."""
    return message_length(img, 1.0)
