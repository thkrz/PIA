"""Mask: which pixels belong to the map."""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

GAP = 3  # pixels; closing radius, bridges lines up to twice as wide


def auto(labels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """Largest connected region of classified pixels, after closing small gaps and filling holes."""
    m = labels > 0
    if not m.any():
        return m
    y, x = np.ogrid[-GAP : GAP + 1, -GAP : GAP + 1]
    disk = x**2 + y**2 <= GAP**2
    # pad so the closing does not erode at the image border
    m = np.pad(m, GAP)
    m = ndimage.binary_closing(m, structure=disk)[GAP:-GAP, GAP:-GAP]
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    return m
