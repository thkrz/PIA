"""An opened image with its project and the derived rasters (no GUI)."""

from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from pyproj import CRS

from . import classify, geo, mask, project
from .project import Project


def read_rgb(path: str | Path) -> NDArray[np.uint8]:
    with Image.open(path) as im:
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            # transparent pixels are white paper
            bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
            im = Image.alpha_composite(bg, im.convert("RGBA"))
        return np.array(im.convert("RGB"))


class Document:
    def __init__(self, path: str | Path):
        """Open an image, or a project file; an existing project next to the image is loaded."""
        path = Path(path)
        if path.name.endswith(".pia.toml"):
            self.path = path
            self.project = project.load(path)
            image = path.parent / self.project.image
        else:
            self.path = project.path_for(path)
            self.project = project.load(self.path) if self.path.exists() else Project(image=path.name)
            image = path
        self.rgb = read_rgb(image)
        self.classifier = classify.Classifier(self.rgb)
        self.classify()

    @property
    def shape(self) -> tuple[int, int]:
        return self.rgb.shape[:2]

    # --- classification uses the colours as of the last classify()

    def classify(self) -> None:
        """Apply the project colours to the classifier."""
        self.classes = [list(c) for c in self.project.colors]
        self.classifier.seeds(np.array(self.classes).reshape(-1, 3))
        self.reset()

    def reset(self) -> None:
        """Drop the derived rasters; needed after a change of eps or gap."""
        self._labels = self._mask = self._result = None

    @property
    def stale(self) -> bool:
        """Colours changed since the last classify()."""
        return self.classes != self.project.colors

    def auto_eps(self) -> None:
        """Set eps a little below the point where the mask leaks into the page."""
        if self.stale:
            self.classify()

        def area(eps: float) -> int:
            return int(mask.auto(self.classifier(eps), self.project.gap).sum())

        # the area only grows with eps and jumps at the leak: bisect towards the larger increase
        lo, hi = 0.0, 50.0
        a, b = area(lo), area(hi)
        while hi - lo > 0.25:
            mid = (lo + hi) / 2
            m = area(mid)
            if b - m >= m - a:
                lo, a = mid, m
            else:
                hi, b = mid, m
        if lo < 2:
            raise ValueError("the mask leaks at any ΔE00: is a class as white as the paper? See the README")
        self.project.eps = round(lo - 2, 1)  # the leak often starts just before the jump
        self.reset()

    # --- derived rasters, computed on demand

    @property
    def labels(self) -> NDArray[np.uint8]:
        if self._labels is None:
            self._labels = self.classifier(self.project.eps)
        return self._labels

    @property
    def mask(self) -> NDArray[np.bool_]:
        if self._mask is None:
            self._mask = mask.auto(self.labels, self.project.gap)
        return self._mask

    @property
    def result(self) -> NDArray[np.uint8]:
        if self._result is None:
            self._result = classify.fill(self.labels, self.mask)
        return self._result

    # --- georeferencing

    def gcps(self) -> list[geo.Gcp]:
        p = self.project
        return geo.gcps(p.xticks, p.yticks, p.points)

    def georef(self) -> tuple[list[geo.Gcp], CRS, CRS, float]:
        """GCPs, source CRS, target CRS and cell size; ValueError says what is missing or wrong."""
        p, g = self.project, self.gcps()
        src = geo.parse_crs(p.crs)
        geo.check(g, src)
        dst = geo.parse_crs(p.target_crs) if p.target_crs else geo.target_crs(src, g)
        pixel = geo.pixel_size(src, dst, g)
        cell = p.cell_size if p.cell_size > 0 else geo.cell_size(pixel, dst)
        h, w = self.shape
        if cell > pixel * min(h, w):
            raise ValueError(f"the map is smaller than one cell ({cell:g}): check cell size, CRS and GCPs")
        if h * w * (pixel / cell) ** 2 > 1e9:
            raise ValueError(f"cell size {cell:g} is too small: the output would exceed 1 GB")
        return g, src, dst, cell

    def save(self) -> Path:
        project.save(self.project, self.path)
        return self.path

    def export(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path else self.path.parent / (Path(self.project.image).stem + ".tif")
        if self.stale:
            self.classify()
        if not self.classes:
            raise ValueError("no classes: pick the legend colours first [C]")
        if not self.result.any():
            raise ValueError("no pixel matches the legend colours: raise ΔE00 max or pick them again")
        g, src, dst, cell = self.georef()
        geo.export(str(path), self.result, g, src, dst, cell, self.classes)
        return path
