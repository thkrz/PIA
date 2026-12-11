"""Ground control points, CRS handling and GeoTIFF export.

Pixel coordinates follow GDAL: (col, row) with (0, 0) at the top-left corner
of the top-left pixel, so the centre of pixel [r, c] is (c + 0.5, r + 0.5).
"""

import re
from collections.abc import Sequence
from itertools import product

import numpy as np
import rasterio
from numpy.typing import NDArray
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError
from rasterio.control import GroundControlPoint
from rasterio.enums import Resampling
from rasterio.warp import aligned_target, calculate_default_transform, reproject
from rasterio.windows import Window, transform as window_transform

Gcp = tuple[float, float, float, float]  # col, row, x, y


def parse_coord(s: str) -> float:
    """Parse '51.5', '51 30', '51 30 0', '51°30'0"N', '-51 30' or '51 30 W'."""
    s = s.strip().upper().replace(",", ".")
    if not s:
        raise ValueError("empty coordinate")
    sign = -1.0 if s.startswith("-") or s[-1] in "SW" else 1.0
    parts = [float(p) for p in re.split(r"[\s°'\"′″:NSEW+-]+", s) if p]
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"cannot parse coordinate: {s!r}")
    return sign * sum(p / 60**i for i, p in enumerate(parts))


def gcps(
    xticks: Sequence[tuple[float, float]],
    yticks: Sequence[tuple[float, float]],
    points: Sequence[Gcp],
) -> list[Gcp]:
    """GCPs from graticule ticks (col, x) and (row, y), crossed into a grid, plus single points."""
    grid = [(c, r, x, y) for (c, x), (r, y) in product(xticks, yticks)]
    return grid + [tuple(p) for p in points]


def target_crs(src: CRS, g: Sequence[Gcp]) -> CRS:
    """UTM zone of the GCP centre for geographic sources, else the source CRS."""
    if not src.is_geographic:
        return src
    t = Transformer.from_crs(src, "EPSG:4326", always_xy=True)
    lon, lat = t.transform(np.mean([p[2] for p in g]), np.mean([p[3] for p in g]))
    zone = int((lon + 180) // 6) % 60 + 1
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def parse_crs(s: str) -> CRS:
    try:
        return CRS.from_user_input(s)
    except CRSError:
        raise ValueError(f"unknown CRS '{s}': enter e.g. EPSG:4326") from None


def check(g: Sequence[Gcp], src: CRS) -> None:
    """Raise ValueError if the GCPs cannot georeference an image."""
    if len(g) < 3:
        raise ValueError("not enough GCPs: set at least 2 X ticks and 2 Y ticks, or 3 points")
    a = np.asarray(g, dtype=float)
    for v in (a[:, :2], a[:, 2:]):  # pixel positions, coordinates
        s = np.linalg.svd(v[1:] - v[0], compute_uv=False)
        if s[1] <= 1e-6 * s[0]:
            raise ValueError("GCPs lie on one line: set at least 2 different X ticks and 2 different Y ticks")
    if src.is_geographic and (np.abs(a[:, 2]).max() > 360 or np.abs(a[:, 3]).max() > 90):
        raise ValueError(f"coordinates are not degrees, but {src.name} needs degrees: check CRS and GCPs")


def pixel_size(src: CRS, dst: CRS, g: Sequence[Gcp]) -> float:
    """Size of an image pixel in dst units, from an affine fit of the GCPs."""
    a = np.asarray(g, dtype=float)
    x, y = Transformer.from_crs(src, dst, always_xy=True).transform(a[:, 2], a[:, 3])
    if not np.isfinite([x, y]).all():
        raise ValueError(f"GCPs lie outside the area of {dst.name}: check CRS, target and GCPs")
    A = np.column_stack([a[:, 0], a[:, 1], np.ones(len(a))])
    coef, *_ = np.linalg.lstsq(A, np.column_stack([x, y]), rcond=None)
    return float(np.sqrt(abs(np.linalg.det(coef[:2]))))


def cell_size(pixel: float, dst: CRS) -> float:
    """Output cell size for a pixel size: rounded to 5 (or 1) units for projected CRS."""
    if dst.is_geographic:
        return pixel
    step = 5.0 if pixel >= 5 else 1.0
    return max(step, round(pixel / step) * step)


def export(
    path: str,
    labels: NDArray[np.uint8],
    g: Sequence[Gcp],
    src: CRS,
    dst: CRS,
    cell: float,
    colors: Sequence[Sequence[int]] = (),
) -> None:
    """Warp a label image (0 = nodata) to dst and write it as a GeoTIFF trimmed to its data."""
    gc = [GroundControlPoint(row=r, col=c, x=x, y=y, z=0.0) for c, r, x, y in g]
    h, w = labels.shape
    transform, width, height = calculate_default_transform(src, dst, w, h, gcps=gc, resolution=cell)
    transform, width, height = aligned_target(transform, width, height, cell)
    out = np.zeros((height, width), dtype=np.uint8)
    # max: where several classes fall into one cell, the higher one wins
    reproject(
        labels,
        out,
        gcps=gc,
        src_crs=src,
        src_nodata=0,
        dst_transform=transform,
        dst_crs=dst,
        dst_nodata=0,
        resampling=Resampling.max,
    )
    rows, cols = np.flatnonzero(out.any(axis=1)), np.flatnonzero(out.any(axis=0))
    if len(rows) == 0:
        raise ValueError("warped image is empty")
    win = Window(cols[0], rows[0], cols[-1] - cols[0] + 1, rows[-1] - rows[0] + 1)
    out = out[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    profile = dict(
        driver="GTiff",
        width=out.shape[1],
        height=out.shape[0],
        count=1,
        dtype="uint8",
        crs=dst,
        transform=window_transform(win, transform),
        nodata=0,
        compress="deflate",
    )
    with rasterio.open(path, "w", **profile) as f:
        f.write(out, 1)
        cmap = {0: (255, 255, 255, 0)}
        cmap.update({i + 1: (*map(int, c), 255) for i, c in enumerate(colors)})
        f.write_colormap(1, cmap)
