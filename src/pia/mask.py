"""Masks: which pixels belong to the map.

A mask method is any function ``labels -> bool array`` and is registered in
METHODS under the name stored in the project file. Manual edits (polygons)
are applied on top of whatever the method returns, so methods can be swapped
without losing them.
"""

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageDraw
from scipy import ndimage

Polygon = Sequence[tuple[float, float]]  # (col, row) vertices in pixel coordinates


def none(labels: NDArray[np.uint8]) -> NDArray[np.bool_]:
    """The whole image is map."""
    return np.ones(labels.shape, dtype=bool)


def auto(labels: NDArray[np.uint8], radius: int = 3) -> NDArray[np.bool_]:
    """Largest connected region of classified pixels, after closing small gaps and filling holes."""
    m = labels > 0
    if not m.any():
        return m
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = x**2 + y**2 <= radius**2
    # pad so the closing does not erode at the image border
    m = np.pad(m, radius)
    m = ndimage.binary_closing(m, structure=disk)[radius:-radius, radius:-radius]
    m = ndimage.binary_fill_holes(m)
    lab, n = ndimage.label(m)
    if n > 1:
        m = lab == np.bincount(lab.ravel())[1:].argmax() + 1
    return m


METHODS: dict[str, Callable[[NDArray[np.uint8]], NDArray[np.bool_]]] = {
    "auto": auto,
    "none": none,
}


def rasterize(shape: tuple[int, int], polygons: Sequence[Polygon]) -> NDArray[np.bool_]:
    im = Image.new("1", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(im)
    for p in polygons:
        if len(p) >= 3:
            # pixel coordinates are corner based, PIL draws pixel centres
            draw.polygon([(x - 0.5, y - 0.5) for x, y in p], fill=1)
    return np.array(im, dtype=bool)


def edit(base: NDArray[np.bool_], add: Sequence[Polygon], sub: Sequence[Polygon]) -> NDArray[np.bool_]:
    """(base | add) & ~sub"""
    return (base | rasterize(base.shape, add)) & ~rasterize(base.shape, sub)
