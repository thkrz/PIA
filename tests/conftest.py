import numpy as np
import pytest

COLORS = np.array([[26, 150, 65], [255, 255, 191], [253, 174, 97], [215, 25, 28]], dtype=np.uint8)


@pytest.fixture
def synthetic():
    """A fake published map: four classes in a disk, a road, a label, and a legend outside.

    Returns (rgb, truth) where truth is the class image (0 outside the map).
    """
    rng = np.random.default_rng(1)
    h, w = 300, 400
    yy, xx = np.mgrid[:h, :w]
    inside = (xx - 180) ** 2 + (yy - 150) ** 2 < 120**2
    truth = np.where(inside, 1 + np.minimum(xx // 70 - 1, 3).clip(0), 0).astype(np.uint8)
    rgb = np.full((h, w, 3), 255, dtype=np.uint8)
    rgb[inside] = COLORS[truth[inside] - 1]
    # compression-like noise
    rgb = np.clip(rgb.astype(int) + rng.normal(0, 2, rgb.shape).round().astype(int), 0, 255).astype(np.uint8)
    rgb[inside & (np.abs(yy - xx + 20) < 2)] = (40, 40, 40)  # road
    rgb[140:150, 150:200] = (0, 0, 0)  # label
    for i, c in enumerate(COLORS):  # legend, outside the map
        rgb[30 + 20 * i : 45 + 20 * i, 340:370] = c
    return rgb, truth
