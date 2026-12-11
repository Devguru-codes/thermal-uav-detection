"""Database rows -> API shapes (shared by the routers and the session's events)."""

from __future__ import annotations

from urllib.parse import urlsplit, urlunsplit


def public_source(source: dict) -> dict:
    """The source spec with any password in a stream URL replaced by *** (rtsp://user:***@camera/...)."""
    url = source.get("url")
    if not url:
        return source
    u = urlsplit(url)
    if u.password is None:
        return source
    host = u.netloc.rsplit("@", 1)[1]
    return {**source, "url": urlunsplit(u._replace(netloc=f"{u.username}:***@{host}"))}


def alert_out(row: dict, api_prefix: str) -> dict:
    decision = None
    if row.get("decision"):
        decision = {"decision": row["decision"], "reason": row["reason"], "note": row["note"],
                    "operator": row["operator"], "decided_at": row["decided_at"], "decision_s": row["decision_s"]}
    return {"id": row["id"], "session_id": row["session_id"], "track_id": row["track_id"],
            "class_name": row["class_name"], "score": row["score"],
            "box": (row["x1"], row["y1"], row["x2"], row["y2"]), "frame_index": row["frame_index"],
            "frame_time_s": row["frame_time_s"], "created_at": row["created_at"], "status": row["status"],
            "decision": decision, "snapshot_url": f"{api_prefix}/alerts/{row['id']}/snapshot.jpg",
            "position": {"lat": row["lat"], "lon": row["lon"], "method": row["geo_method"]}
            if row.get("lat") is not None else None,
            "clip_url": f"{api_prefix}/alerts/{row['id']}/clip.webp" if row.get("clip") else None}


def session_out(row: dict) -> dict:
    """A finished session from the database (running ones come from Session.to_dict())."""
    stats = {"frames_read": 0, "frames_processed": 0, "frames_dropped": 0, "fps": 0.0, "inference_ms_p50": None,
             "latency_ms_p95": None, "alerts_total": 0, "viewers": 0} | (row.get("stats") or {})
    return {"id": row["id"], "status": row["status"], "source": public_source(row["source"]), "alert": row["alert"],
            "conf_threshold": row["conf_threshold"], "polarity": row["options"].get("polarity", "white_hot"),
            "zones": row["options"].get("zones", []),
            "created_at": row["created_at"],
            "started_at": row["started_at"], "ended_at": row["ended_at"], "error": row["error"], "stats": stats}
