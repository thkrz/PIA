"""Nearest-seed colour classification.

Every pixel gets the label of the closest seed (legend) colour, measured as
CIEDE2000 difference, if that difference is below eps; otherwise label 0.
Seeds are labelled 1..k in the order given.

The work is done once per distinct colour instead of once per pixel, so
changing eps afterwards is only a threshold and a lookup.
"""

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .color import ciede2000, srgb_to_lab


class Classifier:
    def __init__(self, rgb: NDArray[np.uint8]):
        self.shape = rgb.shape[:2]
        key = (
            rgb[..., 0].astype(np.uint32) << 16
            | rgb[..., 1].astype(np.uint32) << 8
            | rgb[..., 2].astype(np.uint32)
        ).ravel()
        keys, self._inverse = np.unique(key, return_inverse=True)
        colors = np.stack([keys >> 16, (keys >> 8) & 255, keys & 255], axis=1)
        self._lab = srgb_to_lab(colors)
        self.seeds(np.empty((0, 3)))

    def seeds(self, seeds: NDArray) -> None:
        """Set the seed colours (k x 3, sRGB 0..255)."""
        if len(seeds) == 0:
            self._nearest = np.zeros(len(self._lab), dtype=np.uint8)
            self._dist = np.full(len(self._lab), np.inf)
            return
        d = ciede2000(self._lab[:, None, :], srgb_to_lab(seeds)[None, :, :])
        self._all = d
        self._nearest = (d.argmin(axis=1) + 1).astype(np.uint8)
        self._dist = d.min(axis=1)

    def __call__(self, eps: float) -> NDArray[np.uint8]:
        """Label image for threshold eps (ΔE00)."""
        lut = np.where(self._dist < eps, self._nearest, 0).astype(np.uint8)
        return lut[self._inverse].reshape(self.shape)

    def nearest(self, row: int, col: int) -> tuple[int, float]:
        """Nearest seed label and its ΔE00 for one pixel."""
        i = self._inverse[row * self.shape[1] + col]
        return int(self._nearest[i]), float(self._dist[i])

    def residual(self, labels: NDArray[np.uint8]) -> NDArray[np.float64]:
        """ΔE00 between each pixel and the seed of its label; NaN where the label is 0."""
        out = np.full(self.shape, np.nan)
        m = labels > 0
        out[m] = self._all[self._inverse.reshape(self.shape)[m], labels[m] - 1]
        return out


def pick(rgb: NDArray[np.uint8], row: int, col: int, radius: int = 2) -> NDArray[np.uint8]:
    """Seed colour at a pixel: per-channel median of the surrounding patch."""
    h, w = rgb.shape[:2]
    patch = rgb[max(row - radius, 0) : min(row + radius + 1, h), max(col - radius, 0) : min(col + radius + 1, w)]
    return np.median(patch.reshape(-1, 3), axis=0).round().astype(np.uint8)


def fill(labels: NDArray[np.uint8], mask: NDArray[np.bool_]) -> NDArray[np.uint8]:
    """Fill unlabelled pixels inside mask from the nearest labelled pixel inside mask.

    Pixels outside the mask become 0.
    """
    out = np.where(mask, labels, 0)
    if not out.any():
        return out
    box = ndimage.find_objects(mask.astype(np.uint8))[0]  # the map's extent, the rest stays 0
    src = out[box]
    idx = ndimage.distance_transform_edt(src == 0, return_distances=False, return_indices=True)
    out[box] = np.where(mask[box], src[tuple(idx)], 0)
    return out
