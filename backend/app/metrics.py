"""In-process counters and latency percentiles over a sliding window (thread-safe)."""

from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np


class Window:
    """The last `size` samples; percentiles in the same unit as the samples."""

    def __init__(self, size: int = 2048):
        self._d: deque[float] = deque(maxlen=size)
        self._lock = threading.Lock()
        self.count = 0

    def add(self, v: float) -> None:
        with self._lock:
            self._d.append(v)
            self.count += 1

    def percentiles(self) -> dict[str, float | None]:
        with self._lock:
            a = np.fromiter(self._d, float) if self._d else None
        if a is None:
            return {"p50": None, "p95": None, "p99": None}
        p = np.percentile(a, [50, 95, 99])
        return {"p50": round(float(p[0]), 2), "p95": round(float(p[1]), 2), "p99": round(float(p[2]), 2)}


class Metrics:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.requests_total = 0
        self.detect = Window()
        self.inference = Window()
        self.frames_processed_total = 0
        self.frames_dropped_total = 0
        self.sse_clients = 0
        self.mjpeg_clients = 0
        self._lock = threading.Lock()

    def count_request(self) -> None:
        self.requests_total += 1  # event-loop thread only

    def add_frames(self, processed: int = 0, dropped: int = 0) -> None:
        with self._lock:
            self.frames_processed_total += processed
            self.frames_dropped_total += dropped

    @property
    def uptime_s(self) -> float:
        return round(time.monotonic() - self.started, 1)
