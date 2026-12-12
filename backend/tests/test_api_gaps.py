"""API paths the flow tests do not reach: single-alert reads, 404s, bad cursors, not-ready, bad uploads, live
decision events, SSE heartbeats and sessions known only to the database."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import create_app

from .conftest import FakeDetector, make_settings
from .test_sessions import P, make_video, parse_sse, upload, wait_status


def first_alert(c, sid):
    end = time.time() + 15
    while not (items := c.get(f"{P}/alerts", params={"session_id": sid}).json()["items"]) and time.time() < end:
        time.sleep(0.05)
    assert items, "no alert raised"
    return items[0]


@pytest.fixture
def run(tmp_path):
    s = make_settings(tmp_path, sse_heartbeat_s=0.2, stats_interval_s=30)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=60))
        yield c, vid, s


def test_get_one_alert_and_its_snapshot(run):
    c, vid, _ = run
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                        "realtime": False}).json()["id"]
    wait_status(c, sid, {"finished"})
    a = first_alert(c, sid)
    assert c.get(f"{P}/alerts/{a['id']}").json() == a
    assert c.get(f"{P}/alerts/alr_nope").status_code == 404
    assert c.get(f"{P}/alerts/alr_nope/snapshot.jpg").status_code == 404
    snap = c.get(a["snapshot_url"])
    assert snap.status_code == 200 and snap.content[:2] == b"\xff\xd8"


@pytest.mark.parametrize("path", ["/videos", "/sessions", "/alerts"])
def test_bad_cursor_is_a_422(run, path):
    c, *_ = run
    r = c.get(f"{P}{path}", params={"cursor": "not-a-cursor"})
    assert r.status_code == 422 and r.json()["error"]["code"] == "validation_error"


def test_unknown_ids_are_404(run):
    c, *_ = run
    assert c.post(f"{P}/sessions/ses_nope/stop").status_code == 404
    assert c.get(f"{P}/videos/vid_nope").status_code == 404
    assert c.get(f"{P}/sessions/ses_nope/summary").status_code == 404
    assert c.get(f"{P}/sessions/ses_nope/events").status_code == 404


def test_not_ready_before_the_model_loads(tmp_path):
    c = TestClient(create_app(make_settings(tmp_path)))  # no `with`: start-up (model load) never runs
    assert c.get(f"{P}/health").status_code == 200
    for path in ("/ready", "/model"):
        r = c.get(f"{P}{path}")
        assert r.status_code == 503 and r.json()["error"]["code"] == "not_ready"


def test_bad_telemetry_and_truncated_image(run):
    c, vid, _ = run
    r = c.put(f"{P}/videos/{vid['video_id']}/telemetry",
              files={"file": ("log.csv", "time_s,lat,lon,alt_m\n0,north,80,60\n", "text/csv")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unreadable_media"
    png = cv2.imencode(".png", np.full((64, 64), 128, np.uint8))[1].tobytes()
    r = c.post(f"{P}/detect", files={"file": ("a.png", png[:60], "image/png")})  # header fine, pixels cut off
    assert r.status_code == 422 and r.json()["error"]["code"] == "unreadable_media"


def test_dismissing_as_person_is_refused(run):
    c, vid, _ = run
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                        "realtime": False}).json()["id"]
    wait_status(c, sid, {"finished"})
    a = first_alert(c, sid)
    r = c.post(f"{P}/alerts/{a['id']}/decision", json={"decision": "dismiss", "reason": "person"})
    assert r.status_code == 422


def test_decision_on_a_live_session_is_published(run):
    c, vid, _ = run
    sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                        "loop": True}).json()["id"]
    a = first_alert(c, sid)
    q = c.app.state.manager.get(sid).events.subscribe()
    c.post(f"{P}/alerts/{a['id']}/decision", json={"decision": "confirm"})
    msgs = []
    while not q.empty():
        msgs.append(q.get_nowait())
    assert any("event: alert.decided" in m and a["id"] in m for m in msgs)
    c.post(f"{P}/sessions/{sid}/stop")


def test_sse_sends_heartbeats_while_idle(tmp_path):
    # the test client returns a stream only once it ends, so the session is slow (4 fps) but finite (12 frames, 3 s);
    # stats every 30 s, so between frames only heartbeats (every 0.2 s) can arrive
    s = make_settings(tmp_path, sse_heartbeat_s=0.2, stats_interval_s=30)
    with TestClient(create_app(s, detector=FakeDetector(score=0.1))) as c:  # low score: no alerts either
        vid = upload(c, make_video(tmp_path / "v.avi", frames=12))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "max_fps": 4}).json()["id"]
        with c.stream("GET", f"{P}/sessions/{sid}/events") as r:
            text = "".join(r.iter_text())
    assert text.count(": ping") >= 5
    assert parse_sse(text)[-2][1]["status"] == "finished"  # and the stream still ends normally


def test_events_of_a_session_known_only_to_the_database(tmp_path):
    s = make_settings(tmp_path)
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        vid = upload(c, make_video(tmp_path / "v.avi", frames=10))
        sid = c.post(f"{P}/sessions", json={"source": {"type": "video", "video_id": vid["video_id"]},
                                            "realtime": False}).json()["id"]
        wait_status(c, sid, {"finished"})
    # a restart: the session is no longer in memory, only in the database
    with TestClient(create_app(s, detector=FakeDetector())) as c, c.stream("GET", f"{P}/sessions/{sid}/events") as r:
        events = parse_sse("".join(r.iter_text()))
    assert events == [("session.status", {"session_id": sid, "status": "finished", "error": None})]


def test_webcam_that_does_not_exist(tmp_path):
    s = make_settings(tmp_path, allowed_source_types=["webcam"])
    with TestClient(create_app(s, detector=FakeDetector())) as c:
        r = c.post(f"{P}/sessions", json={"source": {"type": "webcam", "index": 57}})
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad_source"
