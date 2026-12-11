"""Alert zones: include/exclude polygons in 0-1 coordinates, tested at a box's bottom centre."""

from __future__ import annotations

import numpy as np

from app.tracking.zones import ZoneFilter

LEFT_HALF = [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]
ROAD = [[0.2, 0.4], [0.4, 0.4], [0.4, 0.6], [0.2, 0.6]]


def test_no_zones_allow_everything():
    assert ZoneFilter([]).allows((0, 0, 10, 10), 100, 200)


def test_include_exclude_and_resolution_free():
    z = ZoneFilter([{"name": "field", "mode": "include", "points": LEFT_HALF},
                    {"name": "road", "mode": "exclude", "points": ROAD}])
    h, w = 512, 640
    assert z.allows((10, 10, 30, 80), h, w)  # feet at (20, 80): in the left half, off the road
    assert not z.allows((400, 10, 420, 80), h, w)  # right half: outside the only include zone
    assert not z.allows((150, 200, 170, 256), h, w)  # feet at (160, 256) = (0.25, 0.5): on the road
    assert z.allows((5, 5, 15, 40), 256, 320)  # the same zones on a smaller frame
    assert not z.allows((300, 5, 315, 40), 256, 320)  # x 307 of 320 is in the right half


def test_bottom_centre_decides_not_the_whole_box():
    z = ZoneFilter([{"name": "fence", "mode": "include", "points": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]}])
    assert z.allows((10, 0, 20, 300), 512, 640)  # head above the line, feet below it
    assert not z.allows((10, 0, 20, 200), 512, 640)


def test_draw_outlines_zones():
    img = np.zeros((100, 100, 3), np.uint8)
    ZoneFilter([{"name": "a", "mode": "exclude", "points": ROAD}]).draw(img)
    assert img[:, :, 2].max() > 0  # red outline drawn
