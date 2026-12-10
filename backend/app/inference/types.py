from __future__ import annotations

from typing import NamedTuple


class Detection(NamedTuple):
    """One box in pixel xyxy of the input frame."""

    class_id: int
    score: float
    box: tuple[float, float, float, float]
