"""ByteTrack, exactly as the research ran it (Ultralytics BYTETracker with bytetrack.yaml settings)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from ..config import Settings
from ..inference.types import Detection


class Track(NamedTuple):
    track_id: int
    class_id: int
    score: float
    box: tuple[float, float, float, float]


class Tracker:
    """One tracker per session. Feed every processed frame in order; returns the confirmed tracks of that frame."""

    def __init__(self, track_high_thresh: float = 0.25, track_low_thresh: float = 0.1, new_track_thresh: float = 0.25,
                 track_buffer: int = 30, match_thresh: float = 0.8, fuse_score: bool = True):
        from ultralytics.engine.results import Boxes  # imports torch; kept out of module import time
        from ultralytics.trackers.byte_tracker import BYTETracker

        self._boxes = Boxes
        self._bt = BYTETracker(SimpleNamespace(
            tracker_type="bytetrack", track_high_thresh=track_high_thresh, track_low_thresh=track_low_thresh,
            new_track_thresh=new_track_thresh, track_buffer=track_buffer, match_thresh=match_thresh,
            fuse_score=fuse_score))

    @classmethod
    def from_settings(cls, s: Settings) -> Tracker:
        return cls(s.track_high_thresh, s.track_low_thresh, s.new_track_thresh, s.track_buffer, s.match_thresh,
                   s.fuse_score)

    def update(self, dets: list[Detection], frame_shape: tuple[int, int]) -> list[Track]:
        data = np.array([[*d.box, d.score, d.class_id] for d in dets], np.float32).reshape(-1, 6)
        out = self._bt.update(self._boxes(data, frame_shape))
        return [Track(int(r[4]), int(r[6]), float(r[5]), (float(r[0]), float(r[1]), float(r[2]), float(r[3])))
                for r in out]
