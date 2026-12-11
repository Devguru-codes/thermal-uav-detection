"""Drone telemetry (DJI .SRT subtitles or a simple CSV) and pixel -> ground position, flat-earth pinhole model.

shortcut: flat ground at the drone's take-off height and a pinhole camera with no lens distortion; error grows with
oblique views, hills and distance. Upgrade with a terrain model and camera calibration if positions must be exact.
"""

from __future__ import annotations

import bisect
import csv
import io
import math
import re

M_PER_DEG_LAT = 111_320.0
_NUM = r"(-?\d+(?:\.\d+)?)"
_SRT_FIELDS = {"lat": rf"latitude\s*:\s*{_NUM}", "lon": rf"longitude\s*:\s*{_NUM}", "alt": rf"rel_alt\s*:\s*{_NUM}",
               "yaw": rf"gb_yaw\s*:\s*{_NUM}", "pitch": rf"gb_pitch\s*:\s*{_NUM}"}
_SRT_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
_SRT_OLD_GPS = re.compile(rf"GPS\s*\(\s*{_NUM}\s*,\s*{_NUM}\s*,\s*{_NUM}\s*\)")  # older DJI: GPS(lon, lat, alt)
CSV_COLUMNS = ("time_s", "lat", "lon", "alt_m", "yaw_deg", "pitch_deg")  # yaw and pitch may be empty


def parse_srt(text: str) -> list[dict]:
    """DJI subtitle telemetry -> [{t, lat, lon, alt, yaw, pitch}] (yaw/pitch None when the drone does not log them)."""
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r", "")):
        m = _SRT_TIME.search(block)
        if not m:
            continue
        h, mi, s, ms = m.groups()
        t = int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 10 ** len(ms)
        v = {k: (float(x.group(1)) if (x := re.search(p, block, re.I)) else None) for k, p in _SRT_FIELDS.items()}
        if v["lat"] is None and (g := _SRT_OLD_GPS.search(block)):
            v["lon"], v["lat"], v["alt"] = map(float, g.groups())
        if v["lat"] is not None and v["lon"] is not None and v["alt"] is not None:
            out.append({"t": t, **v})
    return out


def parse_csv(text: str) -> list[dict]:
    """CSV with a header naming CSV_COLUMNS (yaw_deg, pitch_deg optional) -> the same records as parse_srt."""
    rows = csv.DictReader(io.StringIO(text))
    missing = {"time_s", "lat", "lon", "alt_m"} - set(rows.fieldnames or [])
    if missing:
        raise ValueError(f"CSV telemetry needs columns {sorted(missing)}")
    num = lambda r, k: float(r[k]) if r.get(k) not in (None, "") else None  # noqa: E731
    return [{"t": float(r["time_s"]), "lat": float(r["lat"]), "lon": float(r["lon"]), "alt": float(r["alt_m"]),
             "yaw": num(r, "yaw_deg"), "pitch": num(r, "pitch_deg")} for r in rows]


def at_time(samples: list[dict], times: list[float], t: float, max_gap_s: float) -> dict | None:
    """The sample nearest to video time t, or None if none is within max_gap_s (the log may stop before the video).
    samples are sorted by time and times = [s["t"] for s in samples], built once by the caller."""
    i = bisect.bisect_left(times, t)
    near = min(samples[max(0, i - 1):i + 1], key=lambda s: abs(s["t"] - t), default=None)
    return near if near is not None and abs(near["t"] - t) <= max_gap_s else None


def pixel_to_ground(px: float, py: float, w: int, h: int, hfov_deg: float, lat: float, lon: float, alt: float,
                    yaw_deg: float, pitch_deg: float) -> tuple[float, float] | None:
    """Where the ray through pixel (px, py) meets flat ground `alt` metres below the camera. yaw: clockwise from
    north; pitch: 0 = level, -90 = straight down. None if the pixel looks at or above the horizon."""
    f = (w / 2) / math.tan(math.radians(hfov_deg) / 2)
    x, y = (px - w / 2) / f, (py - h / 2) / f  # right, down, in focal lengths
    p, q = math.radians(pitch_deg), math.radians(yaw_deg)
    north, east = (math.cos(q), math.sin(q)), (math.cos(q + math.pi / 2), math.sin(q + math.pi / 2))
    fwd = (math.cos(p) * north[0], math.cos(p) * north[1], math.sin(p))  # (north, east, up)
    up = (-math.sin(p) * north[0], -math.sin(p) * north[1], math.cos(p))
    right = (east[0], east[1], 0.0)
    d = [fwd[i] + x * right[i] - y * up[i] for i in range(3)]
    if d[2] >= -1e-9:
        return None
    t = alt / -d[2]
    dn, de = t * d[0], t * d[1]
    return lat + dn / M_PER_DEG_LAT, lon + de / (M_PER_DEG_LAT * math.cos(math.radians(lat)))
