"""Whole-image difference hashes for visual review, never automatic exclusion."""
import numpy as np
from PIL import Image


def difference_hash(image: Image.Image, side: int = 16) -> int:
    """Use side x side horizontal brightness comparisons, packed into an integer."""
    if side < 1:
        raise ValueError("Hash side must be positive")
    small = image.convert("L").resize((side + 1, side), Image.Resampling.LANCZOS)
    pixels = np.asarray(small)
    bits = pixels[:, 1:] > pixels[:, :-1]
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def hamming_distance(left: int, right: int) -> int:
    """Count positions at which the bits differ."""
    return (left ^ right).bit_count()
