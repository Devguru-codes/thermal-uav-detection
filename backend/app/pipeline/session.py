"""One running session: reader thread -> bounded frame queue -> inference thread (detect, track, alert rule)
-> async consumer on the event loop (save alerts, then publish frames and events)."""

from __future__ import annotations

import asyncio
import logging
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..config import Settings
from ..geo import at_time, pixel_to_ground
from ..inference.processing import draw, to_bgr8
from ..metrics import Metrics, Window
from ..schemas import SessionCreate
from ..serialize import alert_out, public_source
from ..storage.db import Database, new_id, now_iso
from ..tracking.alerts import AlertHit, AlertRule
from ..tracking.tracker import Track, Tracker
from ..tracking.zones import ZoneFilter
from .broadcast import EventBus, FrameBroadcaster
from .sources import FrameSource

log = logging.getLogger(__name__)
_END = object()


@dataclass
class FrameResult:
    index: int
    pos_s: float
    frame: np.ndarray  # BGR uint8
    tracks: list[Track]
    hits: list[AlertHit]
    read_t: float  # monotonic time the frame was read
    infer_ms: float
    confirmed: frozenset[int] = field(default_factory=frozenset)


class Session:
    def __init__(self, session_id: str, spec: SessionCreate, source: FrameSource, detector, db: Database,
                 settings: Settings, metrics: Metrics, on_end=None, telemetry: list[dict] | None = None):
        self.id, self.spec, self.source, self.detector, self.db = session_id, spec, source, detector, db
        self.settings, self.metrics, self._on_end = settings, metrics, on_end
        self.telemetry = telemetry or []  # flight log samples sorted by video time, for alert positions
        self._telemetry_times = [s["t"] for s in self.telemetry]
        alert = spec.alert or {"n": settings.alert_n, "m": settings.alert_m, "threshold": settings.alert_threshold}
        alert = alert if isinstance(alert, dict) else alert.model_dump()
        names = detector.classes
        self.rule = AlertRule(alert["n"], alert["m"], alert["threshold"],
                              {names.index(c) for c in settings.alert_classes},
                              settings.alert_merge_frames, settings.alert_merge_dist)
        self.conf = spec.conf_threshold or settings.session_conf_threshold
        self.zones = ZoneFilter([z.model_dump() for z in spec.zones])
        self.options = {"realtime": spec.realtime, "loop": spec.loop, "max_fps": spec.max_fps,
                        "polarity": spec.polarity, "zones": self.zones.zones}
        self.tracker = Tracker.from_settings(settings)
        self.status, self.error = "starting", None
        self.created_at, self.started_at, self.ended_at = now_iso(), None, None
        self.frames_read = self.frames_processed = self.alerts_total = self.reconnects = 0
        # one drop counter per thread (reader / event loop): += from two threads can lose counts
        self._dropped_read = self._dropped_display = 0
        self.inference, self.latency = Window(512), Window(512)
        self._fps_t: deque[float] = deque(maxlen=120)
        self._rule_lock = threading.Lock()
        self._stop = threading.Event()
        self._frames: queue.Queue = queue.Queue(settings.frame_queue_size)
        self._results: asyncio.Queue = asyncio.Queue()
        self.broadcaster = FrameBroadcaster(self._encode)
        self.events = EventBus(settings.event_queue_size)
        self._tasks: list[asyncio.Task] = []
        # evidence clips: the last ALERT_CLIP_PRE_S of results, and alerts still collecting their after-frames
        self._recent: deque[FrameResult] = deque(maxlen=max(1, math.ceil(settings.alert_clip_pre_s * source.fps)))
        self._clip_jobs: list[dict] = []
        self._clip_tasks: set[asyncio.Task] = set()
        self.done = asyncio.Event()
        self._drop_oldest = spec.realtime or source.live

    # ---- public ----
    @property
    def frames_dropped(self) -> int:
        return self._dropped_read + self._dropped_display

    @property
    def alert_rule(self) -> dict:
        return {"n": self.rule.n, "m": self.rule.m, "threshold": self.rule.threshold}

    @property
    def active(self) -> bool:
        return self.status in ("starting", "running", "stopping")

    def stats(self) -> dict:
        now = time.monotonic()
        recent = [t for t in self._fps_t if now - t <= 2.0]
        fps = (len(recent) - 1) / (recent[-1] - recent[0]) if len(recent) > 1 and recent[-1] > recent[0] else 0.0
        return {"frames_read": self.frames_read, "frames_processed": self.frames_processed,
                "frames_dropped": self.frames_dropped, "fps": round(fps, 2),
                "inference_ms_p50": self.inference.percentiles()["p50"],
                "latency_ms_p95": self.latency.percentiles()["p95"], "alerts_total": self.alerts_total,
                "viewers": self.broadcaster.viewers + self.events.subscribers, "reconnects": self.reconnects}

    def to_dict(self) -> dict:
        return {"id": self.id, "status": self.status, "source": public_source(self.spec.source.model_dump()),
                "alert": self.alert_rule, "conf_threshold": self.conf, "polarity": self.spec.polarity,
                "zones": self.zones.zones, "created_at": self.created_at,
                "started_at": self.started_at, "ended_at": self.ended_at, "error": self.error, "stats": self.stats()}

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        await self.db.create_session({"id": self.id, "status": "starting",
                                      "source": public_source(self.spec.source.model_dump()),
                                      "alert": self.alert_rule, "conf_threshold": self.conf,
                                      "options": self.options,
                                      "created_at": self.created_at})
        self.started_at = now_iso()
        await self._set_status("running", started_at=self.started_at)
        self._threads = [threading.Thread(target=self._read_loop, args=(loop,), name=f"{self.id}-read", daemon=True),
                         threading.Thread(target=self._infer_loop, args=(loop,), name=f"{self.id}-infer",
                                          daemon=True)]
        for t in self._threads:
            t.start()
        self._tasks = [asyncio.create_task(self._consume(), name=f"{self.id}-consume"),
                       asyncio.create_task(self._stats_loop(), name=f"{self.id}-stats")]

    async def stop(self, wait_s: float = 10.0) -> None:
        if self.active and self.status != "stopping":
            await self._set_status("stopping")
        self._stop.set()
        try:
            await asyncio.wait_for(self.done.wait(), wait_s)
        except TimeoutError:
            log.error("session %s did not stop within %.0fs", self.id, wait_s)

    def reconfigure(self, n: int, m: int, threshold: float) -> None:
        with self._rule_lock:
            self.rule.reconfigure(n, m, threshold)

    def set_zones(self, zones: list[dict]) -> None:
        with self._rule_lock:
            self.zones = ZoneFilter(zones)
            self.options["zones"] = zones

    # ---- threads ----
    def _read_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        spec, src = self.spec, self.source
        invert = spec.polarity == "black_hot"
        try:
            if spec.realtime and not src.live:
                cap_fps = min(src.fps, spec.max_fps or src.fps)
            else:
                cap_fps = spec.max_fps
            interval = 1.0 / cap_fps if cap_fps else 0.0
            next_t, last_kept = time.monotonic(), 0.0
            while not self._stop.is_set():
                item = src.read()
                if item is None:
                    if spec.loop and src.rewind():
                        continue
                    # a camera or stream has no natural end: try to get it back first
                    if src.live and not self._stop.is_set() and self._reconnect(loop):
                        continue
                    if src.live and not self._stop.is_set():  # gave up (a stop request is not a failure)
                        self.error = (f"the stream stopped sending frames and did not come back within "
                                      f"{self.settings.stream_reconnect_s:g} s (STREAM_RECONNECT_S)")
                    break
                frame = item[0]
                if frame.shape[0] * frame.shape[1] > self.settings.max_frame_pixels:  # streams can change size
                    self.error = f"frame {frame.shape[1]}x{frame.shape[0]} is over MAX_FRAME_PIXELS"
                    break
                now = time.monotonic()
                if src.live and interval:  # live: thin to max_fps by skipping
                    if now - last_kept < interval:
                        continue
                    last_kept = now
                elif interval:  # file: pace to real time (or max_fps)
                    next_t += interval
                    if next_t > now:
                        time.sleep(next_t - now)
                    else:
                        next_t = now
                self.frames_read += 1
                read_t = time.monotonic()
                # pre-process here, so it overlaps the inference thread's forward pass on the previous frame
                model_frame = cv2.bitwise_not(frame) if invert else frame  # the operator still sees the camera's view
                self._put((self.frames_read - 1, item[1], frame, read_t, self.detector.prepare(model_frame)))
        except Exception as e:  # noqa: BLE001
            log.exception("reader failed")
            self.error = f"source error: {e}"
        finally:
            self._put(_END, end=True)

    def _reconnect(self, loop: asyncio.AbstractEventLoop) -> bool:
        """A lost stream or camera: retry with backoff (1, 2, 4, then every 5 s) for STREAM_RECONNECT_S."""
        deadline, wait = time.monotonic() + self.settings.stream_reconnect_s, 1.0
        if deadline > time.monotonic():
            loop.call_soon_threadsafe(self.events.publish, "source.reconnecting", {"session_id": self.id})
        while (left := deadline - time.monotonic()) > 0 and not self._stop.wait(min(wait, left)):
            if self.source.reopen():
                self.reconnects += 1
                loop.call_soon_threadsafe(self.events.publish, "source.reconnected",
                                          {"session_id": self.id, "reconnects": self.reconnects})
                return True
            wait = min(wait * 2, 5.0)
        return False

    def _put(self, item, end: bool = False) -> None:
        """Real time / live: a full queue drops its oldest frame (counted). Otherwise block. The end marker always
        waits for room, and only evicts a frame once the session is stopping."""
        while True:
            if self._drop_oldest and not end:
                try:
                    self._frames.put_nowait(item)
                    return
                except queue.Full:
                    self._evict()
                continue
            try:
                self._frames.put(item, timeout=0.2)
                return
            except queue.Full:
                if self._stop.is_set():
                    if not end:
                        return
                    self._evict()

    def _evict(self) -> None:
        try:
            self._frames.get_nowait()
            self._dropped_read += 1
            self.metrics.add_frames(dropped=1)
        except queue.Empty:
            pass

    def _infer_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        try:
            while True:
                item = self._frames.get()
                if item is _END:
                    break
                idx, pos, frame, read_t, prepared = item
                dets, ms = self.detector.infer(prepared, self.conf)
                tracks = self.tracker.update(dets, frame.shape[:2])
                h, w = frame.shape[:2]
                with self._rule_lock:  # only tracks standing inside the zones count toward alerts
                    hits = self.rule.update([t for t in tracks if self.zones.allows(t.box, h, w)])
                    confirmed = frozenset(self.rule.confirmed)
                self.inference.add(ms)
                r = FrameResult(idx, pos, frame, tracks, hits, read_t, ms, confirmed)
                loop.call_soon_threadsafe(self._on_result, r)
        except Exception as e:  # noqa: BLE001
            log.exception("inference failed")
            self.error = f"inference error: {e}"
        finally:
            self._stop.set()
            loop.call_soon_threadsafe(self._results.put_nowait, _END)

    # ---- event loop ----
    def _on_result(self, r: FrameResult) -> None:
        if self._results.qsize() >= self.settings.result_queue_size and not any(h.new for h in r.hits):
            self._dropped_display += 1  # the loop is behind: skip display of this frame, never an alert
            self.metrics.add_frames(dropped=1)
            return
        self._results.put_nowait(r)

    async def _consume(self) -> None:
        try:
            while (r := await self._results.get()) is not _END:
                self.frames_processed += 1
                self.metrics.add_frames(processed=1)
                self._fps_t.append(time.monotonic())
                for h in r.hits:
                    if h.new:
                        await self._raise_alert(r, h)
                if self.settings.alert_clips:
                    self._collect_clip_frames(r)
                self.broadcaster.publish(r)
                self.latency.add((time.monotonic() - r.read_t) * 1000)
        except Exception as e:  # noqa: BLE001
            log.exception("consumer failed")
            self.error = self.error or f"internal error: {e}"
            self._stop.set()
        finally:
            await self._finish()

    async def _raise_alert(self, r: FrameResult, h: AlertHit) -> None:
        aid = new_id("alr")
        snapshot = frame = None
        try:
            snapshot, frame = await asyncio.to_thread(self._save_images, aid, r.frame, h.track.box)
        except Exception:  # noqa: BLE001 - a lost snapshot must not lose the alert
            log.exception("snapshot write failed for %s", aid)
        boxes = {"w": r.frame.shape[1], "h": r.frame.shape[0],  # every track on the frame, for the training export
                 "boxes": [[t.class_id, *(round(v, 1) for v in t.box), t.track_id] for t in r.tracks]}
        row = await self.db.insert_alert({
            "id": aid, "session_id": self.id, "track_id": h.track.track_id,
            "class_name": self.detector.classes[h.track.class_id], "score": round(h.track.score, 4),
            "box": [round(v, 1) for v in h.track.box], "frame_index": r.index, "frame_time_s": round(r.pos_s, 3),
            "created_at": now_iso(), "snapshot": snapshot, "frame": frame, "frame_boxes": boxes if frame else None,
            **self._position(r, h.track.box)})
        self.alerts_total += 1
        self.events.publish("alert.created", alert_out(row, self.settings.api_prefix))
        if self.settings.alert_clips:  # the alert's own frame and the after-frames are added by _collect_clip_frames
            self._clip_jobs.append({"id": aid, "frames": list(self._recent),
                                    "left": math.ceil(self.settings.alert_clip_post_s * self.source.fps) + 1})

    def _collect_clip_frames(self, r: FrameResult) -> None:
        for job in self._clip_jobs:
            job["frames"].append(r)
            job["left"] -= 1
        for job in [j for j in self._clip_jobs if j["left"] <= 0]:
            self._clip_jobs.remove(job)
            self._start_clip(job)
        self._recent.append(r)

    def _start_clip(self, job: dict) -> None:
        task = asyncio.create_task(self._write_clip(job))
        self._clip_tasks.add(task)
        task.add_done_callback(self._clip_tasks.discard)

    async def _write_clip(self, job: dict) -> None:
        try:
            path = await asyncio.to_thread(self._save_clip, job["id"], job["frames"])
            row = await self.db.set_alert_clip(job["id"], path)
            if row and not self.events.closed:
                self.events.publish("alert.clip_ready", alert_out(row, self.settings.api_prefix))
        except Exception:  # noqa: BLE001 - a lost clip must not stop the session
            log.exception("clip for %s failed", job["id"])

    def _save_clip(self, alert_id: str, frames: list[FrameResult]) -> str:
        from PIL import Image

        step = max(1, round(self.source.fps / self.settings.alert_clip_fps))
        params = {"draw": "all", "width": self.settings.alert_clip_width}
        imgs = [Image.fromarray(cv2.cvtColor(self._render(f, params), cv2.COLOR_BGR2RGB)) for f in frames[::step]]
        path = self.settings.snapshot_dir / self.id / f"{alert_id}_clip.webp"
        path.parent.mkdir(parents=True, exist_ok=True)
        imgs[0].save(path, "WEBP", save_all=True, append_images=imgs[1:], loop=0, quality=60,
                     duration=round(1000 * step / self.source.fps))
        return str(path)

    def _position(self, r: FrameResult, box) -> dict:
        """Where the alert's feet are on the ground, from the flight log at this video time (empty without one).
        Without a logged heading only the drone's own position is known ("drone")."""
        s = at_time(self.telemetry, self._telemetry_times, r.pos_s, self.settings.telemetry_max_gap_s)
        if s is None:
            return {}
        pos = None
        if s.get("yaw") is not None:
            h, w = r.frame.shape[:2]
            pitch = s["pitch"] if s.get("pitch") is not None else self.settings.default_gimbal_pitch_deg
            pos = pixel_to_ground((box[0] + box[2]) / 2, box[3], w, h, self.settings.camera_hfov_deg, s["lat"],
                                  s["lon"], s["alt"], s["yaw"], pitch)
        if pos is None:  # no heading, or the box sits at or above the horizon
            return {"lat": s["lat"], "lon": s["lon"], "geo_method": "drone"}
        return {"lat": round(pos[0], 7), "lon": round(pos[1], 7), "geo_method": "projected"}

    def _save_images(self, alert_id: str, frame: np.ndarray, box) -> tuple[str, str | None]:
        """The crop shown to the operator and, with SAVE_ALERT_FRAMES, the full frame for the training export."""
        snapshot = self._save_snapshot(alert_id, frame, box)
        if not self.settings.save_alert_frames:
            return snapshot, None
        path = self.settings.snapshot_dir / self.id / f"{alert_id}_frame.jpg"
        img = to_bgr8(frame)
        if self.spec.polarity == "black_hot":  # export the model's view (white-hot), so retraining stays in its domain
            img = cv2.bitwise_not(img)
        if not cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError(f"could not write {path}")
        return snapshot, str(path)

    def _save_snapshot(self, alert_id: str, frame: np.ndarray, box) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        px, py = (x2 - x1) * self.settings.snapshot_pad, (y2 - y1) * self.settings.snapshot_pad
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        hw, hh = max((x2 - x1) / 2 + px, 32), max((y2 - y1) / 2 + py, 32)
        crop = frame[max(0, int(cy - hh)):min(h, int(cy + hh)), max(0, int(cx - hw)):min(w, int(cx + hw))]
        path = self.settings.snapshot_dir / self.id / f"{alert_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), crop, [cv2.IMWRITE_JPEG_QUALITY, 90]):
            raise OSError(f"could not write {path}")
        return str(path)

    async def _stats_loop(self) -> None:
        while self.active:
            await asyncio.sleep(self.settings.stats_interval_s)
            if self.active:
                self.events.publish("session.stats", {"session_id": self.id, **self.stats()})

    async def _set_status(self, status: str, **extra) -> None:
        self.status = status
        await self.db.update_session(self.id, status=status, error=self.error, **extra)
        self.events.publish("session.status", {"session_id": self.id, "status": status, "error": self.error})

    async def _finish(self) -> None:
        for t in self._threads:
            await asyncio.to_thread(t.join, 5)
        for job in self._clip_jobs:  # the session ended before these alerts had all their after-frames
            self._start_clip(job)
        self._clip_jobs.clear()
        if self._clip_tasks:
            await asyncio.gather(*self._clip_tasks, return_exceptions=True)
        self.source.close()
        self.ended_at = now_iso()
        status = "failed" if self.error else ("stopped" if self.status == "stopping" else "finished")
        await self._set_status(status, ended_at=self.ended_at, stats=self.stats())
        self.events.publish("session.stats", {"session_id": self.id, **self.stats()})
        self.events.close()
        self.broadcaster.close()
        self.done.set()
        for t in self._tasks:
            if t is not asyncio.current_task():
                t.cancel()
        if self._on_end:
            self._on_end(self)
        log.info("session %s %s: %d frames, %d dropped, %d alerts", self.id, status, self.frames_processed,
                 self.frames_dropped, self.alerts_total)

    def _encode(self, r: FrameResult, params: dict) -> bytes:
        img = self._render(r, params)
        return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, params.get("quality", 80)])[1].tobytes()

    def _render(self, r: FrameResult, params: dict) -> np.ndarray:
        """The frame as viewers see it: resized to params["width"], with boxes and zones unless draw is "none"."""
        img = to_bgr8(r.frame)
        mode, width, scale = params.get("draw", "all"), params.get("width"), 1.0
        if width and width != img.shape[1]:  # resize first: drawing and encoding then touch fewer pixels
            scale = width / img.shape[1]
            img = cv2.resize(img, (width, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        elif mode != "none":
            img = img.copy()  # never draw on the frame other viewers and snapshots share
        if mode != "none":
            shown = [t for t in r.tracks if mode == "all" or t.track_id in r.confirmed]
            names = self.detector.classes
            items = [(tuple(v * scale for v in t.box), t.class_id, f"{names[t.class_id]} #{t.track_id} {t.score:.2f}")
                     for t in shown]
            alerting = frozenset(k for k, t in enumerate(shown) if t.track_id in r.confirmed)
            draw(img, items, alerting)
            self.zones.draw(img)
        return img
