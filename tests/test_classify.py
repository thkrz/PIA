import numpy as np
import pytest
from PIL import Image

from pia import classify, mask
from pia.document import Document
from conftest import COLORS


def test_exact_colors():
    rgb = COLORS[None, :, :].repeat(2, axis=0)
    c = classify.Classifier(rgb)
    c.seeds(COLORS)
    assert (c(1.0) == [1, 2, 3, 4]).all()


def test_threshold():
    rgb = np.array([[[0, 0, 0], [26, 150, 65]]], dtype=np.uint8)
    c = classify.Classifier(rgb)
    c.seeds(COLORS)
    assert c(10.0).tolist() == [[0, 1]]
    assert c(1000.0)[0, 0] > 0
    assert c.nearest(0, 1) == (1, 0.0)


def test_no_seeds():
    c = classify.Classifier(np.zeros((3, 3, 3), dtype=np.uint8))
    assert (c(50.0) == 0).all()


def test_pick_median():
    rgb = np.zeros((5, 5, 3), dtype=np.uint8)
    rgb[...] = (10, 20, 30)
    rgb[2, 2] = (255, 255, 255)  # outlier under the cursor
    assert classify.pick(rgb, 2, 2).tolist() == [10, 20, 30]
    assert classify.pick(rgb, 0, 0).tolist() == [10, 20, 30]


def test_fill_stays_in_mask():
    labels = np.array([[1, 0, 0, 2]], dtype=np.uint8)
    m = np.array([[True, True, False, True]])
    assert classify.fill(labels, m).tolist() == [[1, 1, 0, 2]]
    # labelled pixels outside the mask are not used as sources
    m = np.array([[False, True, True, True]])
    assert classify.fill(labels, m).tolist() == [[0, 2, 2, 2]]


def test_synthetic_map(synthetic):
    rgb, truth = synthetic
    c = classify.Classifier(rgb)
    c.seeds(COLORS)
    labels = c(10.0)
    m = mask.auto(labels, 7)
    inside = truth > 0
    assert (m == inside).mean() > 0.995  # legend dropped, road and label filled in
    result = classify.fill(labels, m)
    assert (result == truth).mean() > 0.99


def test_gap():
    labels = np.ones((60, 60), dtype=np.uint8)
    labels[:, 30:40] = 0  # a 10 px line from edge to edge splits the map
    assert not mask.auto(labels, 3)[30, 35]
    assert mask.auto(labels, 7)[30, 35]
    assert (mask.auto(labels, 0)[0] == [True] * 30 + [False] * 30).all()


def test_auto_eps(synthetic, tmp_path):
    rgb, truth = synthetic
    Image.fromarray(rgb).save(tmp_path / "a.png")
    doc = Document(tmp_path / "a.png")
    doc.project.colors = COLORS.tolist()
    doc.auto_eps()
    inside = truth > 0
    assert (doc.mask == inside).mean() > 0.99
    doc.project.eps += 4
    doc.reset()
    assert doc.mask.mean() > 0.95  # leaked
    doc.project.colors.append([255, 255, 255])  # the paper is a class: no value works
    with pytest.raises(ValueError, match="paper"):
        doc.auto_eps()


def test_residual():
    rgb = np.array([[COLORS[0], COLORS[1], [0, 0, 0]]], dtype=np.uint8)
    c = classify.Classifier(rgb)
    c.seeds(COLORS)
    r = c.residual(np.array([[1, 0, 2]], dtype=np.uint8))
    assert r[0, 0] == 0 and np.isnan(r[0, 1])
    assert r[0, 2] > c.nearest(0, 2)[1]  # distance to the assigned, not the nearest seed
