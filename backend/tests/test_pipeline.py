"""Backpressure: slow viewers skip frames, a slow model drops (and counts) frames in real time, events stay bounded."""

from __future__ import annotations

import asyncio
import time

from fastapi.testclient import TestClient

from app.main import create_app
from app.pipeline.broadcast import EventBus, FrameBroadcaster

from .conftest import FakeDetector, make_settings
from .test_sessions import make_video, upload, wait_status

P = "/api/v1"


async def test_slow_viewer_skips_frames_and_never_blocks_publisher():
    b = FrameBroadcaster(lambda r, p: str(r).encode())
    got = []

    async def viewer():
        async for jpg in b.frames({}, max_fps=1000):
            got.append(int(jpg))
            await asyncio.sleep(0.05)  # slow client

    task = asyncio.create_task(viewer())
    await asyncio.sleep(0)
    t = time.perf_counter()
    for i in range(1, 101):
        b.publish(i)
        await asyncio.sleep(0.002 if i % 10 == 0 else 0)  # let the viewer run now and then
    publish_s = time.perf_counter() - t
    b.close()
    await asyncio.wait_for(task, 2)
    assert publish_s < 0.5  # 100 publishes were not held up by the 50 ms viewer
    assert got == sorted(got) and len(got) < 30 and got[-1] == 100  # skipped frames, ended on the newest
    assert b.viewers == 0


async def test_viewers_with_same_params_share_one_encode():
    calls = []
    b = FrameBroadcaster(lambda r, p: calls.append(r) or b"x")
    out = []

    async def viewer():
        async for _ in b.frames({"q": 80}, max_fps=1000):
            out.append(1)

    tasks = [asyncio.create_task(viewer()) for _ in range(5)]
    await asyncio.sleep(0)
    b.publish(1)
    await asyncio.sleep(0.05)
    b.close()
    await asyncio.gather(*tasks)
    assert len(out) == 5 and calls == [1]


async def test_event_bus_bounded_and_closes():
    bus = EventBus(queue_size=3)
    q = bus.subscribe()
    for i in range(10):
        bus.publish("e", {"i": i})
    assert q.qsize() == 3
    msgs = [q.get_nowait() for _ in range(3)]
    assert '"i": 9' in msgs[-1]  # the newest survive
    bus.close()
    assert q.get_nowait() is None
    late = bus.subscribe()
    assert late.get_nowait() is None


class SlowDetector(FakeDetector):
    def infer(self, prepared, conf, classes=None):
        time.sleep(0.03)  # ~33 fps model on a 120 fps real-time source
        return super().infer(prepared, conf, classes)


def test_realtime_slow_model_drops_and_counts_frames(tmp_path):
    s = make_settings(tmp_path, frame_queue_size=2)
    with TestClient(create_app(s, detector=SlowDetector())) as c:
        vid = upload(c, make_video(tmp_path / "fast.avi", frames=120, fps=120.0))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": True}).json()["id"]
        st = wait_status(c, sid, {"finished"})["stats"]
        assert st["frames_read"] == 120
        assert st["frames_dropped"] > 30 and st["frames_processed"] + st["frames_dropped"] == 120
        assert c.get(f"{P}/metrics").json()["frames_dropped_total"] == st["frames_dropped"]


def test_offline_mode_processes_every_frame_with_slow_model(tmp_path):
    s = make_settings(tmp_path, frame_queue_size=2)
    with TestClient(create_app(s, detector=SlowDetector())) as c:
        vid = upload(c, make_video(tmp_path / "fast.avi", frames=40, fps=120.0))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": False}).json()["id"]
        st = wait_status(c, sid, {"finished"})["stats"]
        assert (st["frames_processed"], st["frames_dropped"]) == (40, 0)


class BrokenDetector(FakeDetector):
    def infer(self, prepared, conf, classes=None):
        if self.calls >= 5:
            raise RuntimeError("GPU fell off the bus")
        return super().infer(prepared, conf, classes)


def test_inference_error_fails_session_with_reason(tmp_path):
    s = make_settings(tmp_path)
    with TestClient(create_app(s, detector=BrokenDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=30))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": False}).json()["id"]
        st = wait_status(c, sid, {"failed"})
        assert "GPU fell off the bus" in st["error"]
        r = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]}})
        assert r.status_code == 201  # a failed session frees its slot


def test_shutdown_stops_running_sessions(tmp_path):
    s = make_settings(tmp_path)
    app = create_app(s, detector=FakeDetector())
    with TestClient(app) as c:
        vid = upload(c, make_video(tmp_path / "v.avi"))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "loop": True}).json()["id"]
        session = app.state.manager.get(sid)
    assert session.status == "stopped" and session.done.is_set()
    assert not any(t.is_alive() for t in session._threads)
