"""Alert zones: polygons in 0-1 frame coordinates. A track may alert only where its feet are inside an include zone
(when any exists) and inside no exclude zone."""

from __future__ import annotations

import cv2
import numpy as np


class ZoneFilter:
    def __init__(self, zones: list[dict]):
        self.zones = zones
        self._shape: tuple[int, int] | None = None
        self._pixels: list[tuple[str, np.ndarray]] = []

    def _polygons(self, h: int, w: int) -> list[tuple[str, np.ndarray]]:
        if self._shape != (h, w):  # zones are resolution-free; convert once per frame size
            self._shape = (h, w)
            self._pixels = [(z["mode"], np.array(z["points"], np.float32) * np.float32([w, h])) for z in self.zones]
        return self._pixels

    def allows(self, box, h: int, w: int) -> bool:
        """box = (x1, y1, x2, y2) in pixels of an h x w frame; tested at its bottom centre (where a person stands)."""
        if not self.zones:
            return True
        p = ((box[0] + box[2]) / 2, box[3])
        inside = [(mode, cv2.pointPolygonTest(poly, p, False) >= 0) for mode, poly in self._polygons(h, w)]
        if any(mode == "exclude" and hit for mode, hit in inside):
            return False
        includes = [hit for mode, hit in inside if mode == "include"]
        return not includes or any(includes)

    def draw(self, img: np.ndarray) -> None:
        """Outline the zones on a BGR image of any size: include green, exclude red."""
        h, w = img.shape[:2]
        for z in self.zones:
            pts = (np.array(z["points"], np.float32) * np.float32([w, h])).astype(np.int32)
            cv2.polylines(img, [pts], True, (80, 200, 80) if z["mode"] == "include" else (60, 60, 230), 1, cv2.LINE_AA)
