"""Mask: which pixels belong to the map."""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

GAP = 3  # pixels; closing radius, bridges lines up to twice as wide


def dilate(m: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Grow m by a disk of radius GAP; or-ing shifted copies is much faster than scipy here."""
    out = np.zeros_like(m)
    h = len(m)
    for dy in range(GAP + 1):
        row = m.copy()
        for dx in range(1, int((GAP**2 - dy**2) ** 0.5) + 1):
            row[:, dx:] |= m[:, :-dx]
            row[:, :-dx] |= m[:, dx:]
        out[dy:] |= row[: h - dy]
        out[: h - dy] |= row[dy:]
    return out


def auto(labels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Largest connected region of classified pixels, after closing small gaps and filling holes."""
    if not labels.any():
        return np.zeros(labels.shape, dtype=bool)
    # pad so the closing does not erode at the image border and the background is connected
    pad = 2 * GAP
    m = ~dilate(~dilate(np.pad(labels > 0, pad)))
    background, _ = ndimage.label(~m)
    m = background != background[0, 0]  # background regions not reaching the border are holes
    regions, n = ndimage.label(m)
    if n > 1:
        m = regions == np.bincount(regions.ravel())[1:].argmax() + 1
    return m[pad:-pad, pad:-pad]
