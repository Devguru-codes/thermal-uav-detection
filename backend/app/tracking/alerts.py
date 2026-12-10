"""The N-of-M track-confirmation rule from research/eval/track_alerts.py, one frame at a time."""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

from .tracker import Track


class AlertHit(NamedTuple):
    track: Track
    new: bool  # True on the frame the track is first confirmed (= raise an alert)


class AlertRule:
    """A track of an alert class is confirmed once it scored >= threshold on n of the last m frames.
    Confirmed tracks stay confirmed (and keep being returned) for the session."""

    def __init__(self, n: int, m: int, threshold: float, classes: set[int]):
        self.classes = set(classes)
        self.frame = -1
        self._hits: dict[int, deque[int]] = {}
        self.confirmed: set[int] = set()
        self.reconfigure(n, m, threshold)

    def reconfigure(self, n: int, m: int, threshold: float) -> None:
        if not 1 <= n <= m:
            raise ValueError("need 1 <= n <= m")
        self.n, self.m, self.threshold = n, m, threshold

    def update(self, tracks: list[Track]) -> list[AlertHit]:
        self.frame += 1
        f, out = self.frame, []
        for t in tracks:
            if t.class_id not in self.classes:
                continue
            h = self._hits.setdefault(t.track_id, deque())
            if t.score >= self.threshold:
                h.append(f)
            while h and h[0] <= f - self.m:
                h.popleft()
            new = t.track_id not in self.confirmed and len(h) >= self.n
            if new:
                self.confirmed.add(t.track_id)
            if t.track_id in self.confirmed:
                out.append(AlertHit(t, new))
        if f % 256 == 0:  # forget windows that have emptied (same result as a fresh window): bounded memory
            self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > f - self.m}
        return out
