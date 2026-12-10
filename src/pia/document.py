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
        self._labels = self._base = self._mask = self._result = None

    @property
    def stale(self) -> bool:
        """Colours changed since the last classify()."""
        return self.classes != self.project.colors

    # --- changes; each invalidates what depends on it

    def eps_changed(self) -> None:
        self._labels = self._base = self._mask = self._result = None

    def mask_changed(self) -> None:
        self._base = self._mask = self._result = None

    def edits_changed(self) -> None:
        self._mask = self._result = None

    # --- derived rasters, computed on demand

    @property
    def labels(self) -> NDArray[np.uint8]:
        if self._labels is None:
            self._labels = self.classifier(self.project.eps)
        return self._labels

    @property
    def mask(self) -> NDArray[np.bool_]:
        if self._base is None:
            self._base = mask.METHODS[self.project.mask](self.labels)
        if self._mask is None:
            self._mask = mask.edit(self._base, self.project.mask_add, self.project.mask_sub)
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

    def crs(self) -> tuple[CRS, CRS]:
        src = CRS.from_user_input(self.project.crs)
        dst = self.project.target_crs
        return src, CRS.from_user_input(dst) if dst else geo.target_crs(src, self.gcps())

    def cell_size(self) -> float:
        if self.project.cell_size > 0:
            return self.project.cell_size
        return geo.cell_size(*self.crs(), self.gcps())

    def save(self) -> Path:
        project.save(self.project, self.path)
        return self.path

    def export(self, path: str | Path | None = None) -> Path:
        path = Path(path) if path else self.path.parent / (Path(self.project.image).stem + ".tif")
        if self.stale:
            self.classify()
        src, dst = self.crs()
        geo.export(str(path), self.result, self.gcps(), src, dst, self.cell_size(), self.project.colors)
        return path
