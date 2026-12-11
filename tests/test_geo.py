import numpy as np
import pytest
import rasterio
from PIL import Image
from pyproj import CRS

from pia import geo, project
from pia.document import Document
from conftest import COLORS


@pytest.mark.parametrize(
    "s, v",
    [
        ("51.5", 51.5),
        ("51 30", 51.5),
        ("51 30 36", 51.51),
        ("51°30'36\"N", 51.51),
        ("51 30 W", -51.5),
        ("-51 30", -51.5),
        ("35,75", 35.75),
        ("532000", 532000.0),
    ],
)
def test_parse_coord(s, v):
    assert geo.parse_coord(s) == pytest.approx(v)


def test_parse_coord_bad():
    with pytest.raises(ValueError):
        geo.parse_coord("")
    with pytest.raises(ValueError):
        geo.parse_coord("1 2 3 4")


def test_gcps_grid():
    g = geo.gcps([(10, 51.0), (90, 52.0)], [(5, 36.0), (95, 35.0)], [(1, 2, 3, 4)])
    assert len(g) == 5
    assert (10, 5, 51.0, 36.0) in g and (90, 95, 52.0, 35.0) in g and g[-1] == (1, 2, 3, 4)


def test_target_crs_utm():
    g = [(0, 0, 51.0, 36.0), (1, 1, 51.5, 35.5)]
    assert geo.target_crs(CRS.from_epsg(4326), g).to_epsg() == 32639
    assert geo.target_crs(CRS.from_epsg(4326), [(0, 0, -70, -33)]).to_epsg() == 32719
    assert geo.target_crs(CRS.from_epsg(32639), g).to_epsg() == 32639


def test_cell_size():
    # 1000 px across 0.1 degree of longitude near 36 N: about 9 m
    g = [(0, 0, 51.0, 36.0), (1000, 0, 51.1, 36.0), (0, 1000, 51.0, 35.9)]
    c = geo.cell_size(CRS.from_epsg(4326), CRS.from_epsg(32639), g)
    assert c == 10.0


def write_map(tmp_path, rgb):
    p = tmp_path / "map.png"
    Image.fromarray(rgb).save(p)
    return p


def test_document_roundtrip_and_export(tmp_path, synthetic):
    rgb, truth = synthetic
    doc = Document(write_map(tmp_path, rgb))
    p = doc.project
    p.colors = COLORS.tolist()
    p.eps = 10.0
    # map frame: columns 0..400 -> 51.0..51.4 E, rows 0..300 -> 36.0..35.7 N
    p.xticks = [[0, 51.0], [400, 51.4]]
    p.yticks = [[0, 36.0], [300, 35.7]]
    assert doc.stale
    doc.classify()
    assert not doc.stale
    path = doc.save()
    assert path.name == "map.png.pia.toml"

    doc2 = Document(tmp_path / "map.png")
    assert doc2.project == p
    assert (Document(path).project == p)
    assert (doc2.result == truth).mean() > 0.99

    tif = doc2.export()
    with rasterio.open(tif) as f:
        assert f.crs.to_epsg() == 32639
        assert f.nodata == 0
        a = f.read(1)
        assert set(np.unique(a)) == {0, 1, 2, 3, 4}
        assert f.colormap(1)[4][:3] == tuple(COLORS[3])
        # pixel centres away from class borders keep their class after warping
        from pyproj import Transformer
        t = Transformer.from_crs(4326, 32639, always_xy=True)
        for row, col in [(150, 100), (150, 180), (100, 250), (200, 280)]:
            x, y = t.transform(51.0 + (col + 0.5) * 0.001, 36.0 - (row + 0.5) * 0.001)
            r, c = f.index(x, y)
            assert a[r, c] == truth[row, col] > 0
        assert f.res[0] == f.res[1] == doc2.cell_size()


def test_project_ignores_unknown_keys(tmp_path):
    f = tmp_path / "x.pia.toml"
    f.write_text('image = "a.png"\neps = 7.5\nmask = "auto"\nmask_add = []\n')
    p = project.load(f)
    assert p.image == "a.png" and p.eps == 7.5


def test_classify_is_explicit(tmp_path, synthetic):
    rgb, truth = synthetic
    doc = Document(write_map(tmp_path, rgb))
    doc.project.colors = COLORS[:2].tolist()
    doc.classify()
    before = doc.labels.copy()
    doc.project.colors.append(COLORS[2].tolist())
    assert doc.stale
    assert (doc.labels == before).all()  # unchanged until classify()
    doc.classify()
    assert doc.labels.max() == 3
