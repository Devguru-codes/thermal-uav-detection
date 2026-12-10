"""The N-of-M track-confirmation rule from research/eval/track_alerts.py, one frame at a time."""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

from .tracker import Track


class AlertHit(NamedTuple):
    track: Track
    new: bool  # True on the frame the track is first confirmed (= raise an alert)


def near_group(groups: dict, present: set, box, f: int, merge_frames: int, merge_dist: float) -> int | None:
    """Alert group a newly confirmed track continues: one whose tracks are all gone this frame, last seen at most
    merge_frames ago, with its last box centre within merge_dist x that box's larger side (as research)."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    best, best_d = None, None
    for g, (gbox, gf) in groups.items():
        if g in present or f - gf > merge_frames:
            continue
        d = ((cx - (gbox[0] + gbox[2]) / 2) ** 2 + (cy - (gbox[1] + gbox[3]) / 2) ** 2) ** 0.5
        if d <= merge_dist * max(gbox[2] - gbox[0], gbox[3] - gbox[1]) and (best_d is None or d < best_d):
            best, best_d = g, d
    return best


class AlertRule:
    """A track of an alert class is confirmed once it scored >= threshold on n of the last m frames.
    Confirmed tracks stay confirmed (and keep being returned) for the session.

    merge_frames > 0: a track confirmed near where an alerted track was lost (near_group) continues that alert
    (new=False) instead of raising another, so a tracker ID switch does not alert the operator twice."""

    def __init__(self, n: int, m: int, threshold: float, classes: set[int], merge_frames: int = 0,
                 merge_dist: float = 0.0):
        self.classes = set(classes)
        self.frame = -1
        self._hits: dict[int, deque[int]] = {}
        self.confirmed: set[int] = set()
        self.merge_frames, self.merge_dist = merge_frames, merge_dist
        self._group_of: dict[int, int] = {}  # confirmed track -> alert group
        self._groups: dict[int, tuple] = {}  # alert group -> (last box, last frame seen)
        self._next_group = 0
        self.reconfigure(n, m, threshold)

    def reconfigure(self, n: int, m: int, threshold: float) -> None:
        if not 1 <= n <= m:
            raise ValueError("need 1 <= n <= m")
        self.n, self.m, self.threshold = n, m, threshold

    def update(self, tracks: list[Track]) -> list[AlertHit]:
        self.frame += 1
        f, out = self.frame, []
        present = {self._group_of[t.track_id] for t in tracks if t.track_id in self._group_of}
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
                g = near_group(self._groups, present, t.box, f, self.merge_frames, self.merge_dist) \
                    if self.merge_frames else None
                if g is None:
                    g, self._next_group = self._next_group, self._next_group + 1
                else:
                    new = False
                self._group_of[t.track_id] = g
            if t.track_id in self.confirmed:
                self._groups[self._group_of[t.track_id]] = (t.box, f)
                out.append(AlertHit(t, new))
        if f % 256 == 0:  # forget emptied windows and groups past the merge window (same results): bounded memory
            self._hits = {k: v for k, v in self._hits.items() if v and v[-1] > f - self.m}
            self._groups = {g: v for g, v in self._groups.items() if v[1] >= f - self.merge_frames}
        return out
