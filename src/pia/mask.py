"""Mask: which pixels belong to the map."""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage


def dilate(m: NDArray[np.bool_], radius: int) -> NDArray[np.bool_]:
    """Grow m by a disk; or-ing shifted copies is much faster than scipy here."""
    out = np.zeros_like(m)
    row = m.copy()  # m widened by dx to both sides
    h, dx = len(m), 0
    for dy in range(radius, -1, -1):
        while (dx + 1) ** 2 + dy**2 <= radius**2:
            dx += 1
            row[:, dx:] |= m[:, :-dx]
            row[:, :-dx] |= m[:, dx:]
        out[dy:] |= row[: h - dy]
        out[: h - dy] |= row[dy:]
    return out


def auto(labels: NDArray[np.uint8], gap: int) -> NDArray[np.bool_]:
    """Largest connected region of classified pixels, after closing gaps and filling holes.

    Closing with radius gap bridges lines up to twice as wide.
    """
    if not labels.any():
        return np.zeros(labels.shape, dtype=bool)
    # pad so the closing does not erode at the image border and the background is connected
    pad = 2 * gap + 1
    m = ~dilate(~dilate(np.pad(labels > 0, pad), gap), gap)
    background, _ = ndimage.label(~m)
    m = background != background[0, 0]  # background regions not reaching the border are holes
    regions, n = ndimage.label(m)
    if n > 1:
        m = regions == np.bincount(regions.ravel())[1:].argmax() + 1
    return m[pad:-pad, pad:-pad]
