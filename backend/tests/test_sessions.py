"""Sessions end to end with the fake detector on a synthetic video: alerts, SSE, MJPEG, decisions, storage."""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import time
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

from .conftest import FakeDetector, make_settings

P = "/api/v1"


def make_video(path, frames=60, size=(640, 512), fps=30.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for k in range(frames):
        img = np.full((size[1], size[0], 3), 60, np.uint8)
        cv2.rectangle(img, (50 + k, 60), (62 + k, 90), (220, 220, 220), -1)
        w.write(img)
    w.release()
    return path


def upload(c, path):
    with open(path, "rb") as f:
        r = c.post(f"{P}/videos", files={"file": (path.name, f, "video/x-msvideo")})
    assert r.status_code == 201, r.text
    return r.json()


def wait_status(c, sid, statuses, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        s = c.get(f"{P}/sessions/{sid}").json()
        if s["status"] in statuses:
            return s
        time.sleep(0.05)
    raise AssertionError(f"session stuck in {s['status']}")


def parse_sse(text):
    events = []
    for block in text.split("\n\n"):
        ev = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line and not line.startswith(":"))
        if "event" in ev:
            events.append((ev["event"], json.loads(ev["data"])))
    return events


@pytest.fixture
def setup(tmp_path):
    s = make_settings(tmp_path, stats_interval_s=0.2, max_upload_mb=5)
    det = FakeDetector()
    with TestClient(create_app(s, detector=det)) as c:
        video = upload(c, make_video(tmp_path / "clip.avi"))
        yield c, video, s, tmp_path


def test_upload_and_video_crud(setup):
    c, video, s, tmp = setup
    assert video["frames"] == 60 and video["width"] == 640 and video["fps"] == pytest.approx(30)
    assert c.get(f"{P}/videos").json()["items"][0]["video_id"] == video["video_id"]
    assert c.get(f"{P}/videos/{video['video_id']}").status_code == 200
    r = c.post(f"{P}/videos", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 415
    r = c.post(f"{P}/videos", files={"file": ("x.mp4", b"garbage" * 100, "video/mp4")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unreadable_media"
    assert list((s.upload_dir).glob("*")).__len__() == 1  # the bad upload was removed
    r = c.post(f"{P}/videos", files={"file": ("x.mp4", b"\0" * (6 << 20), "video/mp4")})
    assert r.status_code == 413
    assert c.delete(f"{P}/videos/vid_nope").status_code == 404


def test_session_end_to_end(setup):
    c, video, s, tmp = setup
    r = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]}, "realtime": False})
    assert r.status_code == 201, r.text
    sid = r.json()["id"]
    assert r.json()["alert"] == {"n": 5, "m": 10, "threshold": 0.4} and r.json()["conf_threshold"] == 0.1
    with c.stream("GET", f"{P}/sessions/{sid}/events") as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = parse_sse("".join(resp.iter_text()))
    names = [e for e, _ in events]
    assert names[0] == "session.status" and names[-2:] == ["session.status", "session.stats"]
    assert events[-2][1]["status"] == "finished"
    alerts = [d for e, d in events if e == "alert.created"]
    assert len(alerts) == 1 and alerts[0]["class_name"] == "Person" and alerts[0]["status"] == "pending"

    final = wait_status(c, sid, {"finished"})
    assert final["stats"]["frames_processed"] == 60 and final["stats"]["frames_dropped"] == 0
    assert final["stats"]["alerts_total"] == 1 and final["ended_at"]

    a = alerts[0]
    snap = c.get(a["snapshot_url"])
    assert snap.status_code == 200 and snap.content[:2] == b"\xff\xd8"
    d = c.post(f"{P}/alerts/{a['id']}/decision", json={"decision": "dismiss", "note": "hot rock", "operator": "op1"})
    assert d.status_code == 200 and d.json()["status"] == "dismissed" and d.json()["decision"]["decision_s"] >= 0
    again = c.post(f"{P}/alerts/{a['id']}/decision", json={"decision": "confirm"})
    assert again.status_code == 409 and again.json()["error"]["code"] == "already_decided"
    assert c.post(f"{P}/alerts/{a['id']}/decision", json={"decision": "maybe"}).status_code == 422
    assert c.post(f"{P}/alerts/alr_nope/decision", json={"decision": "confirm"}).status_code == 404

    summ = c.get(f"{P}/sessions/{sid}/summary").json()
    assert (summ["alerts_total"], summ["dismissed"], summ["dismiss_rate"]) == (1, 1, 1.0)
    rows = list(csv.DictReader(io.StringIO(c.get(f"{P}/sessions/{sid}/alerts.csv").text)))
    assert rows[0]["alert_id"] == a["id"] and rows[0]["note"] == "hot rock"
    page = c.get(f"{P}/alerts", params={"session_id": sid, "status": "dismissed"}).json()
    assert [x["id"] for x in page["items"]] == [a["id"]]
    assert c.get(f"{P}/sessions", params={"status": "finished"}).json()["items"][0]["id"] == sid
    assert c.post(f"{P}/sessions/{sid}/stop").json()["status"] == "finished"  # idempotent on an ended session
    assert c.patch(f"{P}/sessions/{sid}/alert-rule", json={"n": 2}).status_code == 409


def test_mjpeg_stream(setup):
    c, video, *_ = setup
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]},
                                        "realtime": True, "max_fps": 30}).json()["id"]
    with c.stream("GET", f"{P}/sessions/{sid}/stream.mjpg", params={"max_fps": 60, "width": 320, "draw": "all"}) as r:
        assert r.headers["content-type"].startswith("multipart/x-mixed-replace")
        body = b"".join(r.iter_bytes())
    parts = [p for p in body.split(b"--frame\r\n") if p]
    assert len(parts) >= 5
    jpg = parts[0].split(b"\r\n\r\n", 1)[1][:-2]
    img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 320
    assert c.get(f"{P}/sessions/{sid}/stream.mjpg").status_code == 409  # ended


def test_session_limit_stop_and_live_rule_change(setup):
    c, video, *_ = setup
    body = {"source": {"type": "video", "video_id": video["video_id"]}, "loop": True}
    sid = c.post(f"{P}/sessions", json=body).json()["id"]
    r = c.post(f"{P}/sessions", json=body)
    assert r.status_code == 409 and r.json()["error"]["code"] == "session_limit"
    r = c.patch(f"{P}/sessions/{sid}/alert-rule", json={"n": 3, "threshold": 0.5})
    assert r.status_code == 200 and r.json()["alert"] == {"n": 3, "m": 10, "threshold": 0.5}
    assert c.patch(f"{P}/sessions/{sid}/alert-rule", json={"n": 20}).status_code == 422
    assert c.delete(f"{P}/videos/{video['video_id']}").status_code == 409  # in use
    stopped = c.post(f"{P}/sessions/{sid}/stop").json()
    assert stopped["status"] in ("stopping", "stopped")
    assert wait_status(c, sid, {"stopped"})["stats"]["frames_processed"] > 0
    assert c.delete(f"{P}/videos/{video['video_id']}").status_code == 204


@pytest.mark.parametrize("body, status, code", [
    ({"source": {"type": "video"}}, 422, "validation_error"),
    ({"source": {"type": "video", "video_id": "vid_nope"}}, 404, "not_found"),
    ({"source": {"type": "file", "path": "../secret.mp4"}}, 400, "path_not_allowed"),
    ({"source": {"type": "file", "path": "C:/Windows/win.ini"}}, 400, "path_not_allowed"),
    ({"source": {"type": "file", "path": "missing.avi"}}, 400, "bad_source"),
    ({"source": {"type": "stream", "url": "rtsp://10.0.0.1/x"}}, 400, "source_type_disabled"),
    ({"source": {"type": "stream", "url": "file:///etc/passwd"}}, 422, "validation_error"),
    ({"source": {"type": "video", "video_id": "v"}, "alert": {"n": 6, "m": 5, "threshold": 0.4}}, 422,
     "validation_error"),
    ({"source": {"type": "video", "video_id": "v"}, "alert": {"n": 5, "m": 400, "threshold": 0.4}}, 422,
     "validation_error"),
    ({"source": {"type": "video", "video_id": "v"}, "extra": 1}, 422, "validation_error"),
])
def test_session_create_errors(setup, body, status, code):
    c, *_ = setup
    r = c.post(f"{P}/sessions", json=body)
    assert r.status_code == status and r.json()["error"]["code"] == code, r.text


def test_file_source_from_allowed_dir(setup):
    c, video, s, tmp = setup
    s.source_allowed_dirs[0].mkdir(parents=True, exist_ok=True)
    make_video(s.source_allowed_dirs[0] / "local.avi", frames=20)
    r = c.post(f"{P}/sessions", json={"source": {"type": "file", "path": "local.avi"}, "realtime": False})
    assert r.status_code == 201
    assert wait_status(c, r.json()["id"], {"finished"})["stats"]["frames_processed"] == 20


def test_restart_keeps_data_and_marks_running_sessions_failed(tmp_path):
    s = make_settings(tmp_path)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "clip.avi"))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": False}).json()["id"]
        wait_status(c, sid, {"finished"})
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        assert c.get(f"{P}/sessions/{sid}").json()["status"] == "finished"
        assert len(c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"]) == 1
        assert c.get(f"{P}/videos/{vid['video_id']}").status_code == 200


def test_paging_cursor(setup):
    c, video, *_ = setup
    for _ in range(3):
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]},
                                            "realtime": False}).json()["id"]
        wait_status(c, sid, {"finished"})
    every = [a["id"] for a in c.get(f"{P}/alerts", params={"limit": 200}).json()["items"]]
    assert len(every) >= 3
    seen, cursor = [], None
    while True:  # pages of 2 walk every alert exactly once, newest first
        page = c.get(f"{P}/alerts", params={"limit": 2, **({"cursor": cursor} if cursor else {})}).json()
        seen += [a["id"] for a in page["items"]]
        if not (cursor := page["next_cursor"]):
            break
    assert seen == every
    assert c.get(f"{P}/alerts", params={"cursor": "%%%"}).status_code == 422


def test_frame_size_limit_for_uploads_and_files(tmp_path):
    s = make_settings(tmp_path, max_frame_pixels=320 * 256)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        with open(make_video(tmp_path / "big.avi", frames=5), "rb") as f:  # 640x512 frames
            r = c.post(f"{P}/videos", files={"file": ("big.avi", f, "video/x-msvideo")})
        assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
        assert not any((tmp_path / "uploads").iterdir())  # the rejected upload is not kept
        s.source_allowed_dirs[0].mkdir(parents=True, exist_ok=True)
        make_video(s.source_allowed_dirs[0] / "big.avi", frames=5)
        r = c.post(f"{P}/sessions", json={"source": {"type": "file", "path": "big.avi"}})
        assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"


def test_lost_stream_fails_the_session_and_hides_its_password(tmp_path, monkeypatch):
    from app.pipeline import manager
    from app.pipeline.sources import FrameSource

    video = make_video(tmp_path / "cam.avi", frames=20)  # stands in for a camera that drops after 20 frames
    monkeypatch.setattr(manager, "open_source", lambda *a: FrameSource(cv2.VideoCapture(str(video)), True, "stream"))
    s = make_settings(tmp_path, allowed_source_types=["stream"], stream_reconnect_s=0)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        r = c.post(f"{P}/sessions", json={"source": {"type": "stream", "url": "rtsp://op:s3cret@cam.local:554/live"}})
        assert r.status_code == 201 and r.json()["source"]["url"] == "rtsp://op:***@cam.local:554/live"
        st = wait_status(c, r.json()["id"], {"failed", "finished"})
        assert st["status"] == "failed" and "stopped sending frames" in st["error"]
        assert "s3cret" not in c.get(f"{P}/sessions").text
    with sqlite3.connect(s.db_path) as db:
        assert "s3cret" not in str(db.execute("SELECT source FROM sessions").fetchall())


def test_delete_ended_session_removes_alerts_and_snapshots(setup):
    c, video, s, _ = setup
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]},
                                        "realtime": False, "loop": True}).json()["id"]
    end = time.time() + 10
    while not c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"] and time.time() < end:
        time.sleep(0.05)
    r = c.delete(f"{P}/sessions/{sid}")
    assert r.status_code == 409 and r.json()["error"]["code"] == "session_running"
    c.post(f"{P}/sessions/{sid}/stop")
    wait_status(c, sid, {"stopped"})
    assert c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"]
    assert (s.snapshot_dir / sid).is_dir()
    assert c.delete(f"{P}/sessions/{sid}").status_code == 204
    assert c.get(f"{P}/sessions/{sid}").status_code == 404
    assert c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"] == []
    assert not (s.snapshot_dir / sid).exists()
    assert c.delete(f"{P}/sessions/{sid}").status_code == 404
    assert c.get(f"{P}/videos/{video['video_id']}").status_code == 200  # the video is kept


def test_decision_reasons_and_training_export(setup):
    c, video, s, tmp = setup
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]},
                                        "realtime": False, "loop": True}).json()["id"]
    end = time.time() + 20  # the fake box jumps back every 100 frames: a second, distinct alert
    while len(c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"]) < 2 and time.time() < end:
        time.sleep(0.05)
    c.post(f"{P}/sessions/{sid}/stop")
    wait_status(c, sid, {"stopped"})
    alerts = c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"]
    assert len(alerts) >= 2, alerts
    yes, no = alerts[0], alerts[1]
    bad = c.post(f"{P}/alerts/{yes['id']}/decision", json={"decision": "confirm", "reason": "animal"})
    assert bad.status_code == 422
    assert c.post(f"{P}/alerts/{yes['id']}/decision", json={"decision": "confirm"}).status_code == 200
    r = c.post(f"{P}/alerts/{no['id']}/decision", json={"decision": "dismiss", "reason": "animal"})
    assert r.status_code == 200 and r.json()["decision"]["reason"] == "animal"
    assert c.get(f"{P}/sessions/{sid}/summary").json()["dismiss_reasons"] == {"animal": 1}
    assert "reason" in c.get(f"{P}/sessions/{sid}/alerts.csv").text.splitlines()[0]

    r = c.get(f"{P}/sessions/{sid}/training-export.zip")
    assert r.status_code == 200 and r.headers["x-images"] == "2"
    z = zipfile.ZipFile(io.BytesIO(r.content))
    assert {"data.yaml", "decisions.csv", "README.txt", f"images/{yes['id']}.jpg", f"images/{no['id']}.jpg"} \
        <= set(z.namelist())
    def lines(a):
        return [list(map(float, ln.split())) for ln in z.read(f"labels/{a['id']}.txt").decode().splitlines()]

    x1, y1, x2, y2 = yes["box"]
    person = [0, (x1 + x2) / 2 / 640, (y1 + y2) / 2 / 512, (x2 - x1) / 640, (y2 - y1) / 512]
    # the confirmed box is kept as a Person label
    assert any(all(abs(a - b) < 1e-4 for a, b in zip(ln, person, strict=True)) for ln in lines(yes))
    assert all(ln[0] != 0 for ln in lines(no))  # the dismissed person box is removed (the fake car stays)
    assert "animal" in z.read("decisions.csv").decode()
    assert c.get(f"{P}/sessions/ses_nope/training-export.zip").status_code == 404


def test_old_database_gets_new_columns(tmp_path):
    db = tmp_path / "old.sqlite3"
    with sqlite3.connect(db) as conn:  # the alerts table as first released, without reason/frame columns
        conn.execute("CREATE TABLE alerts (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, track_id INTEGER NOT NULL, "
                     "class_name TEXT NOT NULL, score REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL, "
                     "x2 REAL NOT NULL, y2 REAL NOT NULL, frame_index INTEGER NOT NULL, frame_time_s REAL NOT NULL, "
                     "created_at TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'pending', decision TEXT, note TEXT, "
                     "operator TEXT, decided_at TEXT, decision_s REAL, snapshot TEXT)")
    with TestClient(create_app(make_settings(tmp_path, db_path=db), detector=FakeDetector())):
        pass
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(alerts)")}
    assert {"reason", "frame", "frame_boxes"} <= cols


def test_lost_stream_reconnects_and_keeps_running(tmp_path, monkeypatch):
    from app.pipeline import manager
    from app.pipeline.sources import FrameSource

    video = make_video(tmp_path / "cam.avi", frames=15)  # "drops" every 15 frames; reopening works each time
    monkeypatch.setattr(manager, "open_source",
                        lambda *a: FrameSource(cv2.VideoCapture(str(video)), True, "stream", str(video), 1.0))
    s = make_settings(tmp_path, allowed_source_types=["stream"], stream_reconnect_s=5)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        sid = c.post(f"{P}/sessions", json={"source": {"type": "stream", "url": "rtsp://cam.local/live"}}).json()["id"]
        end, st = time.time() + 15, c.get(f"{P}/sessions/{sid}").json()

        def back() -> bool:  # reconnected AND reading again (the counter moves just before the next frame)
            return st["stats"]["reconnects"] >= 1 and st["stats"]["frames_read"] > 15

        while not back() and time.time() < end:
            time.sleep(0.1)
            st = c.get(f"{P}/sessions/{sid}").json()
        assert st["status"] == "running" and st["stats"]["reconnects"] >= 1 and st["stats"]["frames_read"] > 15
        c.post(f"{P}/sessions/{sid}/stop")
        assert wait_status(c, sid, {"stopped", "failed"})["status"] == "stopped"


class SeesFrames(FakeDetector):
    """Records the mean brightness of what the model is given."""

    def __init__(self):
        super().__init__()
        self.seen = []

    def prepare(self, frame):
        self.seen.append(float(frame.mean()))
        return frame


def test_black_hot_is_inverted_for_the_model_only(tmp_path):
    s = make_settings(tmp_path)
    det = SeesFrames()
    with TestClient(create_app(s, detector=det)) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=10))  # background grey 60
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": False, "polarity": "black_hot"}).json()["id"]
        st = wait_status(c, sid, {"finished"})
        assert st["polarity"] == "black_hot" and min(det.seen) > 150  # model saw 255 - 60
        frames = list((s.snapshot_dir / sid).glob("*_frame.jpg"))
        assert frames and cv2.imread(str(frames[0])).mean() > 150  # the export frame is the model's (inverted) view
        crops = [p for p in (s.snapshot_dir / sid).glob("*.jpg") if not p.stem.endswith("_frame")]
        assert crops and cv2.imread(str(crops[0])).mean() < 150  # the operator's snapshot keeps the camera's look
        det.seen.clear()
        img = cv2.imencode(".png", np.full((64, 64), 60, np.uint8))[1].tobytes()
        r = c.post(f"{P}/detect", params={"polarity": "black_hot"}, files={"file": ("a.png", img, "image/png")})
        assert r.status_code == 200 and det.seen[0] > 150
        assert c.get(f"{P}/sessions/{sid}").json()["polarity"] == "black_hot"  # from the database once ended


def test_zones_gate_alerts_and_change_live(setup):
    c, video, *_ = setup
    everywhere_but = {"name": "all", "mode": "exclude", "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}
    outside = {"name": "x", "mode": "include", "points": [[0, 0], [2, 0], [1, 1]]}  # x = 2 is off the frame
    bad = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]}, "zones": [outside]})
    assert bad.status_code == 422
    r = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]}, "loop": True,
                                      "realtime": False, "zones": [everywhere_but]})
    assert r.status_code == 201 and r.json()["zones"][0]["mode"] == "exclude"
    sid = r.json()["id"]
    time.sleep(1.5)  # many frames, but the person stands in an exclude zone
    assert c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"] == []
    assert c.put(f"{P}/sessions/{sid}/zones", json={"zones": [{"name": "a", "mode": "include",
                                                               "points": [[0, 0], [1, 0], [1]]}]}).status_code == 422
    r = c.put(f"{P}/sessions/{sid}/zones", json={"zones": []})
    assert r.status_code == 200 and r.json()["zones"] == []
    end = time.time() + 10
    while not c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"] and time.time() < end:
        time.sleep(0.05)
    assert c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"]  # alerts once the zone is gone
    c.post(f"{P}/sessions/{sid}/stop")
    wait_status(c, sid, {"stopped"})
    assert c.put(f"{P}/sessions/{sid}/zones", json={"zones": []}).status_code == 409
    assert c.get(f"{P}/sessions/{sid}").json()["zones"] == []


def test_telemetry_gives_alert_positions(setup):
    import math

    c, video, s, tmp = setup
    vid = video["video_id"]
    log = "time_s,lat,lon,alt_m,yaw_deg,pitch_deg\n" + "".join(f"{t / 10},26.5,80.2,60,0,-90\n" for t in range(30))
    put = lambda name, body: c.put(f"{P}/videos/{vid}/telemetry", files={"file": (name, body, "text/plain")})  # noqa: E731
    assert put("log.txt", log).status_code == 415
    assert put("log.csv", "time_s,lat,lon,alt_m\n").status_code == 422  # no samples
    assert c.put(f"{P}/videos/vid_nope/telemetry", files={"file": ("a.csv", log, "text/csv")}).status_code == 404
    r = put("log.csv", log)
    assert r.status_code == 200 and r.json()["telemetry_samples"] == 30
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid}, "realtime": False}).json()["id"]
    wait_status(c, sid, {"finished"})
    a = c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"][0]
    assert a["position"]["method"] == "projected"
    # nadir, 45 deg HFOV, 60 m up: the box's feet are left of and above the image centre -> west and north
    x1, _, x2, y2 = a["box"]
    f = 320 / math.tan(math.radians(22.5))
    east, north = (x1 + x2) / 2 - 320, 256 - y2
    expect = (26.5 + 60 * north / f / 111320, 80.2 + 60 * east / f / (111320 * math.cos(math.radians(26.5))))
    assert a["position"]["lat"] == pytest.approx(expect[0], abs=1e-6)
    assert a["position"]["lon"] == pytest.approx(expect[1], abs=1e-6)
    assert "geo_method" in c.get(f"{P}/sessions/{sid}/alerts.csv").text.splitlines()[0]

    put("log.csv", log.replace(",0,-90", ",,"))  # no heading logged: only the drone's position is known
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid}, "realtime": False}).json()["id"]
    wait_status(c, sid, {"finished"})
    a = c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"][0]
    assert a["position"] == {"lat": 26.5, "lon": 80.2, "method": "drone"}
    tel = (s.upload_dir).glob("*.telemetry.json")
    assert c.delete(f"{P}/videos/{vid}").status_code == 204 and not list(tel)  # deleted with the video


def test_alert_clips(tmp_path):
    from PIL import Image

    s = make_settings(tmp_path, alert_clips=True, alert_clip_pre_s=0.5, alert_clip_post_s=0.5, alert_clip_fps=10,
                      alert_clip_width=320)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=60))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": False}).json()["id"]
        wait_status(c, sid, {"finished"})
        a = c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"][0]
        assert a["clip_url"].endswith(f"/alerts/{a['id']}/clip.webp")
        r = c.get(a["clip_url"])
        assert r.status_code == 200 and r.headers["content-type"] == "image/webp"
        im = Image.open(io.BytesIO(r.content))
        assert im.n_frames >= 4 and im.size == (320, 256)  # about 1 s at 10 fps, resized to 320 wide


def test_no_clips_by_default(setup):
    c, video, *_ = setup
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": video["video_id"]},
                                        "realtime": False}).json()["id"]
    wait_status(c, sid, {"finished"})
    a = c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"][0]
    assert a["clip_url"] is None and c.get(f"{P}/alerts/{a['id']}/clip.webp").status_code == 404
