"""Backpressure: slow viewers skip frames, a slow model drops (and counts) frames in real time, events stay bounded."""

from __future__ import annotations

import asyncio
import io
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


# ---- failure paths and safety copies (each with the case that used to be untested) ----
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from app.pipeline import manager as manager_mod  # noqa: E402
from app.pipeline import session as session_mod  # noqa: E402
from app.pipeline.sources import FrameSource  # noqa: E402


def start(c, vid, **body):
    r = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]}, **body})
    assert r.status_code == 201, r.text
    return r.json()["id"]


def alerts_of(c, sid):
    return c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"]


def live_source(path, target=None):
    """A video file read as if it were a live stream (it 'drops' at its end)."""
    return lambda *a: FrameSource(cv2.VideoCapture(str(path)), True, "stream", target, 1.0)


def test_native_width_stream_never_draws_on_the_shared_frame(tmp_path):
    with TestClient(create_app(make_settings(tmp_path), detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi"))
        sid = start(c, vid, loop=True)
        live = c.app.state.manager.get(sid)
        end = time.time() + 10
        while (live.broadcaster._latest is None or not live.broadcaster._latest.tracks) and time.time() < end:
            time.sleep(0.02)
        r = live.broadcaster._latest
        before = r.frame.copy()
        jpg = live._encode(r, {"draw": "all"})  # no width: the path that must copy before drawing
        assert np.array_equal(r.frame, before)  # snapshots, clips and exports share this frame
        drawn = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        assert drawn.shape == r.frame.shape and np.abs(drawn.astype(int) - before).max() > 100  # boxes are there
        c.post(f"{P}/sessions/{sid}/stop")


def test_live_source_is_thinned_to_max_fps(tmp_path, monkeypatch):
    video = make_video(tmp_path / "cam.avi", frames=120)
    monkeypatch.setattr(manager_mod, "open_source", live_source(video))
    s = make_settings(tmp_path, allowed_source_types=["stream"], stream_reconnect_s=0)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        t = time.time()
        body = {"source": {"type": "stream", "url": "rtsp://cam/x"}, "max_fps": 5}
        sid = c.post(f"{P}/sessions", json=body).json()["id"]
        st = wait_status(c, sid, {"failed", "finished"})
        seconds = time.time() - t
    # 120 frames arrive as fast as the file decodes; at most 5 a second (+1) are kept
    assert 1 <= st["stats"]["frames_read"] <= 5 * seconds + 1 < 120


def test_database_failure_fails_the_session_with_a_reason(tmp_path):
    with TestClient(create_app(make_settings(tmp_path), detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi"))

        async def broken_insert(a):
            raise RuntimeError("disk full")

        c.app.state.db.insert_alert = broken_insert
        st = wait_status(c, start(c, vid, realtime=False), {"failed"})
        assert "disk full" in st["error"]


def test_lost_snapshot_keeps_the_alert(tmp_path, monkeypatch):
    def broken(self, *a):
        raise OSError("read-only disk")

    monkeypatch.setattr(session_mod.Session, "_save_images", broken)
    with TestClient(create_app(make_settings(tmp_path), detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi"))
        sid = start(c, vid, realtime=False)
        assert wait_status(c, sid, {"finished"})["status"] == "finished"
        a = alerts_of(c, sid)[0]
        assert c.get(a["snapshot_url"]).status_code == 404  # no picture, but the alert is there for the operator


def test_failed_clip_does_not_stop_the_session(tmp_path, monkeypatch):
    def broken(self, *a):
        raise OSError("encoder crashed")

    monkeypatch.setattr(session_mod.Session, "_save_clip", broken)
    s = make_settings(tmp_path, alert_clips=True, alert_clip_pre_s=0.2, alert_clip_post_s=0.2)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi"))
        sid = start(c, vid, realtime=False)
        assert wait_status(c, sid, {"finished"})["status"] == "finished"
        assert alerts_of(c, sid)[0]["clip_url"] is None


def test_without_saved_frames_the_export_is_empty(tmp_path):
    with TestClient(create_app(make_settings(tmp_path, save_alert_frames=False), detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi"))
        sid = start(c, vid, realtime=False)
        wait_status(c, sid, {"finished"})
        a = alerts_of(c, sid)[0]
        c.post(f"{P}/alerts/{a['id']}/decision", json={"decision": "confirm"})
        assert not list((s_dir := tmp_path / "snapshots" / sid).glob("*_frame.jpg")) and s_dir.is_dir()
        assert c.get(f"{P}/sessions/{sid}/training-export.zip").headers["x-images"] == "0"


def test_source_read_error_fails_the_session(tmp_path, monkeypatch):
    class Breaks(FrameSource):
        def read(self):
            if self.cap.get(cv2.CAP_PROP_POS_FRAMES) >= 5:
                raise OSError("USB unplugged")
            return super().read()

    video = make_video(tmp_path / "cam.avi")
    monkeypatch.setattr(manager_mod, "open_source", lambda *a: Breaks(cv2.VideoCapture(str(video)), True, "stream"))
    s = make_settings(tmp_path, allowed_source_types=["stream"])
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        sid = c.post(f"{P}/sessions", json={"source": {"type": "stream", "url": "rtsp://cam/x"}}).json()["id"]
        st = wait_status(c, sid, {"failed"})
        assert "source error" in st["error"] and "USB unplugged" in st["error"]


def test_failed_start_closes_the_source_and_frees_the_slot(tmp_path, monkeypatch):
    closed = []
    real_open = manager_mod.open_source

    def spy_open(*a):
        src = real_open(*a)
        real_close = src.close
        src.close = lambda: (closed.append(True), real_close())
        return src

    async def broken_start(self):
        raise RuntimeError("could not start threads")

    monkeypatch.setattr(manager_mod, "open_source", spy_open)
    with TestClient(create_app(make_settings(tmp_path), detector=FakeDetector()), raise_server_exceptions=False) as c:
        vid = upload(c, make_video(tmp_path / "v.avi"))
        monkeypatch.setattr(session_mod.Session, "start", broken_start)
        r = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]}})
        assert r.status_code == 500 and closed == [True]  # the video file handle is released
        assert c.app.state.manager.active_count() == 0 and c.app.state.manager.sessions == {}
        monkeypatch.undo()
        again = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]}})
        assert again.status_code == 201


def test_ended_sessions_kept_in_memory_are_bounded(tmp_path):
    with TestClient(create_app(make_settings(tmp_path), detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=3))
        ids = []
        for _ in range(20):
            ids.append(start(c, vid, realtime=False))
            wait_status(c, ids[-1], {"finished"})
        kept = c.app.state.manager.sessions
        assert len(kept) <= 17 and ids[-1] in kept and ids[0] not in kept
        assert c.get(f"{P}/sessions/{ids[0]}").json()["status"] == "finished"  # still readable from the database


def test_unreachable_stream_gives_up_after_stream_reconnect_s(tmp_path, monkeypatch):
    video = make_video(tmp_path / "cam.avi", frames=10)
    monkeypatch.setattr(manager_mod, "open_source", live_source(video, target=str(tmp_path / "gone.avi")))
    s = make_settings(tmp_path, allowed_source_types=["stream"], stream_reconnect_s=1.5)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        sid = c.post(f"{P}/sessions", json={"source": {"type": "stream", "url": "rtsp://cam/x"}}).json()["id"]
        st = wait_status(c, sid, {"failed"}, timeout=20)
        assert "STREAM_RECONNECT_S" in st["error"] and st["stats"]["reconnects"] == 0


def test_stream_frame_growing_past_the_limit_fails_the_session(tmp_path, monkeypatch):
    video = make_video(tmp_path / "cam.avi", frames=10)  # 640x512, over the 100x100 limit below
    monkeypatch.setattr(manager_mod, "open_source", live_source(video))  # skips the size check at open
    s = make_settings(tmp_path, allowed_source_types=["stream"], max_frame_pixels=100 * 100)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        sid = c.post(f"{P}/sessions", json={"source": {"type": "stream", "url": "rtsp://cam/x"}}).json()["id"]
        st = wait_status(c, sid, {"failed"})
        assert "MAX_FRAME_PIXELS" in st["error"] and st["stats"]["frames_processed"] == 0


def test_clip_of_an_alert_at_the_very_end_is_still_written(tmp_path):
    from PIL import Image

    # 10 s of after-frames can never arrive in a 2 s clip: the clip is written when the session ends
    s = make_settings(tmp_path, alert_clips=True, alert_clip_pre_s=0.2, alert_clip_post_s=10)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=60))
        sid = start(c, vid, realtime=False)
        wait_status(c, sid, {"finished"})
        a = alerts_of(c, sid)[0]
        r = c.get(a["clip_url"])
        assert r.status_code == 200 and Image.open(io.BytesIO(r.content)).n_frames >= 2


def test_failed_training_export_leaves_no_temp_file(tmp_path, monkeypatch):
    from app.api import sessions as sessions_api

    made = []
    real_mkstemp = sessions_api.tempfile.mkstemp

    def spy_mkstemp(**kw):
        fd, path = real_mkstemp(**kw)
        made.append(path)
        return fd, path

    def broken(*a):
        raise RuntimeError("zip writer crashed")

    monkeypatch.setattr(sessions_api.tempfile, "mkstemp", spy_mkstemp)
    monkeypatch.setattr(sessions_api, "write_training_zip", broken)
    with TestClient(create_app(make_settings(tmp_path), detector=FakeDetector()), raise_server_exceptions=False) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=10))
        sid = start(c, vid, realtime=False)
        wait_status(c, sid, {"finished"})
        assert c.get(f"{P}/sessions/{sid}/training-export.zip").status_code == 500
    import os

    assert made and not any(os.path.exists(p) for p in made)
