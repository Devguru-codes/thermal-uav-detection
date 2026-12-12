"""Telemetry parsing and pixel -> ground geometry."""

from __future__ import annotations

import pytest

from app.geo import M_PER_DEG_LAT, at_time, parse_csv, parse_srt, pixel_to_ground

LAT, LON = 26.0, 80.0
W, H = 640, 512


def offset_m(pos):
    """(north, east) metres from (LAT, LON)."""
    import math

    return (pos[0] - LAT) * M_PER_DEG_LAT, (pos[1] - LON) * M_PER_DEG_LAT * math.cos(math.radians(LAT))


def test_nadir_geometry():
    g = lambda px, py, yaw=0.0: offset_m(pixel_to_ground(px, py, W, H, 90.0, LAT, LON, 100.0, yaw, -90.0))  # noqa: E731
    assert g(W / 2, H / 2) == pytest.approx((0, 0), abs=1e-6)  # straight below the drone
    assert g(W, H / 2) == pytest.approx((0, 100), abs=1e-6)  # right edge, 90 deg HFOV, 100 m up: 100 m east
    assert g(W / 2, H / 2 - W / 2) == pytest.approx((100, 0), abs=1e-6)  # top of the image is the heading
    assert g(W, H / 2, yaw=90.0) == pytest.approx((-100, 0), abs=1e-6)  # facing east, right is south


def test_oblique_and_horizon():
    n, e = offset_m(pixel_to_ground(W / 2, H / 2, W, H, 45.0, LAT, LON, 100.0, 0.0, -45.0))
    assert (n, e) == pytest.approx((100, 0), abs=1e-6)  # 45 deg down from 100 m: 100 m ahead
    assert pixel_to_ground(W / 2, 0, W, H, 45.0, LAT, LON, 100.0, 0.0, 0.0) is None  # level camera, upper half: sky


SRT = """1
00:00:00,000 --> 00:00:00,033
<font size="28">FrameCnt: 1, DiffTime: 33ms
2026-12-01 21:04:05.123
[iso: 100] [latitude: 26.512345] [longitude: 80.234567] [rel_alt: 60.500 abs_alt: 180.2] [gb_yaw: 45.2 gb_pitch: -90.0 gb_roll: 0.0] </font>

2
00:00:01,000 --> 00:00:01,033
<font size="28">FrameCnt: 31
[latitude: 26.512400] [longitude: 80.234600] [rel_alt: 61.000 abs_alt: 180.7] </font>

3
00:00:02,000 --> 00:00:02,033
GPS(80.2347,26.5125,62.0) BAROMETER:62.0
"""


def test_parse_srt_new_and_old_formats():
    s = parse_srt(SRT)
    assert [x["t"] for x in s] == [0.0, 1.0, 2.0]
    assert s[0] == {"t": 0.0, "lat": 26.512345, "lon": 80.234567, "alt": 60.5, "yaw": 45.2, "pitch": -90.0}
    assert s[1]["yaw"] is None and s[1]["alt"] == 61.0  # no gimbal fields logged
    assert (s[2]["lat"], s[2]["lon"], s[2]["alt"]) == (26.5125, 80.2347, 62.0)  # older GPS(lon, lat, alt)
    times = [x["t"] for x in s]
    assert at_time(s, times, 0.6, 2)["t"] == 1.0 and at_time(s, times, 3.5, 2)["t"] == 2.0
    assert at_time(s, times, 25.0, 2) is None  # the log stopped at 2 s: no stale position for a later alert
    assert at_time([], [], 1.0, 2) is None
    assert parse_srt("header text\n\nno timestamp here\n\n" + SRT) == s  # blocks without a time are skipped


def test_parse_csv():
    s = parse_csv("time_s,lat,lon,alt_m,yaw_deg,pitch_deg\n0,26.5,80.2,60,10,-80\n0.5,26.6,80.3,61,,\n")
    assert s[0]["yaw"] == 10.0 and s[1]["yaw"] is None and s[1]["alt"] == 61.0
    with pytest.raises(ValueError, match="alt_m"):
        parse_csv("time_s,lat,lon\n0,1,2\n")
