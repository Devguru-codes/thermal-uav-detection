"""Frame sources: an uploaded video, a file in an allowed folder, an RTSP/HTTP stream or a local camera."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ..errors import ApiError
from ..storage.files import check_pixels


class FrameSource:
    """Wraps cv2.VideoCapture. read() returns (frame, position_s) or None at the end. Not thread-safe:
    one reader thread owns it."""

    def __init__(self, cap: cv2.VideoCapture, live: bool, label: str, target: str | int | None = None,
                 timeout_s: float = 10.0):
        self.cap, self.live, self.label = cap, live, label
        self._target, self._timeout_s = target, timeout_s  # for reopen()
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = float(fps) if fps and 1 <= fps <= 240 else 30.0  # streams often report 0 or junk
        self.size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not live else 0
        self._t0 = time.monotonic()

    def read(self) -> tuple[np.ndarray, float] | None:
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        pos = (time.monotonic() - self._t0) if self.live else self.cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        return frame, pos

    def rewind(self) -> bool:
        return not self.live and self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def reopen(self) -> bool:
        """Connect again to the same stream or camera (after it dropped). False if it is still unreachable."""
        if self._target is None:
            return False
        cap = _open(self._target, self._timeout_s)
        if not cap.isOpened():
            cap.release()
            return False
        self.cap.release()
        self.cap = cap
        return True

    def close(self) -> None:
        self.cap.release()


def _open(target: str | int, timeout_s: float) -> cv2.VideoCapture:
    ms = int(timeout_s * 1000)
    if isinstance(target, int):
        return cv2.VideoCapture(target)
    params = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, ms, cv2.CAP_PROP_READ_TIMEOUT_MSEC, ms]
    return cv2.VideoCapture(target, cv2.CAP_ANY, params)


def open_source(kind: str, target: str | int | Path, timeout_s: float, max_pixels: int) -> FrameSource:
    """Open, check the frame size and that one frame can be read (then rewind files). ApiError 400/413 if not."""
    live = kind in ("stream", "webcam")
    target = target if isinstance(target, int) else str(target)
    cap = _open(target, timeout_s)
    if not cap.isOpened():
        cap.release()
        raise ApiError(400, "bad_source", f"Could not open the {kind} source")
    src = FrameSource(cap, live, kind, target, timeout_s)
    try:
        check_pixels(*src.size, max_pixels, f"The {kind} source's frame")
        if not live:
            first = src.read()
            if first is None or not src.rewind():
                raise ApiError(400, "bad_source", f"Could not read frames from the {kind} source")
    except ApiError:
        src.close()
        raise
    return src


def probe_video(path: Path, max_pixels: int) -> dict:
    """Frames, fps, size and duration of a video file. ApiError 422 if it cannot be decoded, 413 if too big."""
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.isOpened():  # check the header size before decoding a frame
            check_pixels(int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), max_pixels,
                         "The video's frame")
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        if not ok or frame is None:
            raise ApiError(422, "unreadable_media", "The file could not be decoded as a video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        fps = fps if 1 <= fps <= 240 else 30.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        return {"frames": frames, "fps": round(fps, 3), "width": frame.shape[1], "height": frame.shape[0],
                "duration_s": round(frames / fps, 3) if frames else 0.0}
    finally:
        cap.release()
