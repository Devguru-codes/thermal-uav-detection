"""SQLite (WAL) through aiosqlite: videos, sessions, alerts and operator decisions."""

from __future__ import annotations

import base64
import json
import secrets
import statistics
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiosqlite

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
    id TEXT PRIMARY KEY, filename TEXT NOT NULL, path TEXT NOT NULL, size_bytes INTEGER NOT NULL,
    frames INTEGER NOT NULL, fps REAL NOT NULL, width INTEGER NOT NULL, height INTEGER NOT NULL,
    duration_s REAL NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, status TEXT NOT NULL, source TEXT NOT NULL, alert TEXT NOT NULL,
    conf_threshold REAL NOT NULL, options TEXT NOT NULL, created_at TEXT NOT NULL, started_at TEXT,
    ended_at TEXT, error TEXT, stats TEXT NOT NULL DEFAULT '{}');
CREATE INDEX IF NOT EXISTS sessions_created ON sessions (created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id), track_id INTEGER NOT NULL,
    class_name TEXT NOT NULL, score REAL NOT NULL, x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL,
    y2 REAL NOT NULL, frame_index INTEGER NOT NULL, frame_time_s REAL NOT NULL, created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending', decision TEXT, note TEXT, operator TEXT, decided_at TEXT,
    decision_s REAL, snapshot TEXT);
CREATE INDEX IF NOT EXISTS alerts_session ON alerts (session_id, created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS alerts_created ON alerts (created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS alerts_status ON alerts (status);
"""
# columns added after the first release: (table, column, type); applied at start-up if missing
MIGRATIONS = [("alerts", "reason", "TEXT"), ("alerts", "frame", "TEXT"), ("alerts", "frame_boxes", "TEXT"),
              ("alerts", "lat", "REAL"), ("alerts", "lon", "REAL"), ("alerts", "geo_method", "TEXT"),
              ("videos", "telemetry", "TEXT"), ("videos", "telemetry_samples", "INTEGER NOT NULL DEFAULT 0"),
              ("alerts", "clip", "TEXT")]


class AlreadyDecided(Exception):
    pass


def now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def parse_iso(s: str) -> datetime:
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def _cursor(created_at: str, id_: str) -> str:
    return base64.urlsafe_b64encode(f"{created_at}|{id_}".encode()).decode()


def _uncursor(c: str) -> tuple[str, str]:
    try:
        a, b = base64.urlsafe_b64decode(c.encode()).decode().split("|", 1)
        return a, b
    except Exception as e:
        raise ValueError("invalid cursor") from e


class Database:
    def __init__(self, path: Path):
        self.path = path
        self.conn: aiosqlite.Connection | None = None

    async def connect(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = await aiosqlite.connect(self.path)
        self.conn.row_factory = aiosqlite.Row
        for pragma in ("journal_mode=WAL", "synchronous=NORMAL", "foreign_keys=ON", "busy_timeout=5000"):
            await self.conn.execute(f"PRAGMA {pragma}")
        await self.conn.executescript(SCHEMA)
        for table, col, kind in MIGRATIONS:
            cols = {r[1] for r in await (await self.conn.execute(f"PRAGMA table_info({table})")).fetchall()}
            if col not in cols:
                await self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
        # sessions left running by a crash or kill cannot resume
        await self.conn.execute("UPDATE sessions SET status='failed', error='server restarted', ended_at=? "
                                "WHERE status IN ('starting','running','stopping')", (now_iso(),))
        await self.conn.commit()

    async def close(self) -> None:
        if self.conn:
            await self.conn.close()
            self.conn = None

    async def _page(self, table: str, where: list[str], args: list, limit: int, cursor: str | None):
        if cursor:
            ca, ci = _uncursor(cursor)
            where.append("(created_at < ? OR (created_at = ? AND id < ?))")
            args += [ca, ca, ci]
        sql = f"SELECT * FROM {table}" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY created_at DESC, id DESC LIMIT ?"
        rows = await (await self.conn.execute(sql, [*args, limit + 1])).fetchall()
        nxt = _cursor(rows[limit - 1]["created_at"], rows[limit - 1]["id"]) if len(rows) > limit else None
        return rows[:limit], nxt

    # ---- videos ----
    async def add_video(self, v: dict) -> None:
        await self.conn.execute(
            "INSERT INTO videos (id,filename,path,size_bytes,frames,fps,width,height,duration_s,created_at) VALUES "
            "(:video_id,:filename,:path,:size_bytes,:frames,:fps,:width,:height,:duration_s,:created_at)", v)
        await self.conn.commit()

    async def get_video(self, video_id: str) -> dict | None:
        row = await (await self.conn.execute("SELECT * FROM videos WHERE id=?", (video_id,))).fetchone()
        return self._video(row) if row else None

    async def list_videos(self, limit: int, cursor: str | None) -> tuple[list[dict], str | None]:
        rows, nxt = await self._page("videos", [], [], limit, cursor)
        return [self._video(r) for r in rows], nxt

    async def set_telemetry(self, video_id: str, path: str, samples: int) -> None:
        await self.conn.execute("UPDATE videos SET telemetry=?, telemetry_samples=? WHERE id=?",
                                (path, samples, video_id))
        await self.conn.commit()

    async def delete_video(self, video_id: str) -> None:
        await self.conn.execute("DELETE FROM videos WHERE id=?", (video_id,))
        await self.conn.commit()

    @staticmethod
    def _video(r) -> dict:
        d = dict(r)
        d["video_id"] = d.pop("id")
        return d

    # ---- sessions ----
    async def create_session(self, s: dict) -> None:
        await self.conn.execute(
            "INSERT INTO sessions (id,status,source,alert,conf_threshold,options,created_at) VALUES (?,?,?,?,?,?,?)",
            (s["id"], s["status"], json.dumps(s["source"]), json.dumps(s["alert"]), s["conf_threshold"],
             json.dumps(s["options"]), s["created_at"]))
        await self.conn.commit()

    async def update_session(self, session_id: str, **fields: Any) -> None:
        cols = {k: (json.dumps(v) if k in ("alert", "stats", "options") else v) for k, v in fields.items()}
        await self.conn.execute(f"UPDATE sessions SET {', '.join(f'{k}=?' for k in cols)} WHERE id=?",
                                [*cols.values(), session_id])
        await self.conn.commit()

    async def get_session(self, session_id: str) -> dict | None:
        row = await (await self.conn.execute("SELECT * FROM sessions WHERE id=?", (session_id,))).fetchone()
        return self._session(row) if row else None

    async def list_sessions(self, status: str | None, limit: int, cursor: str | None):
        where, args = (["status=?"], [status]) if status else ([], [])
        rows, nxt = await self._page("sessions", where, args, limit, cursor)
        return [self._session(r) for r in rows], nxt

    async def delete_session(self, session_id: str) -> None:
        """The session and its alerts, in one transaction."""
        await self.conn.execute("DELETE FROM alerts WHERE session_id=?", (session_id,))
        await self.conn.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        await self.conn.commit()

    @staticmethod
    def _session(r) -> dict:
        d = dict(r)
        for k in ("source", "alert", "options", "stats"):
            d[k] = json.loads(d[k])
        return d

    # ---- alerts ----
    async def insert_alert(self, a: dict) -> dict:
        await self.conn.execute(
            "INSERT INTO alerts (id,session_id,track_id,class_name,score,x1,y1,x2,y2,frame_index,frame_time_s,"
            "created_at,snapshot,frame,frame_boxes,lat,lon,geo_method) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (a["id"], a["session_id"], a["track_id"], a["class_name"], a["score"], *a["box"], a["frame_index"],
             a["frame_time_s"], a["created_at"], a.get("snapshot"), a.get("frame"),
             json.dumps(a["frame_boxes"]) if a.get("frame_boxes") else None, a.get("lat"), a.get("lon"),
             a.get("geo_method")))
        await self.conn.commit()
        return await self.get_alert(a["id"])

    async def set_alert_clip(self, alert_id: str, path: str) -> dict | None:
        await self.conn.execute("UPDATE alerts SET clip=? WHERE id=?", (path, alert_id))
        await self.conn.commit()
        return await self.get_alert(alert_id)

    async def get_alert(self, alert_id: str) -> dict | None:
        row = await (await self.conn.execute("SELECT * FROM alerts WHERE id=?", (alert_id,))).fetchone()
        return dict(row) if row else None

    async def list_alerts(self, session_id: str | None, status: str | None, limit: int, cursor: str | None):
        where, args = [], []
        if session_id:
            where.append("session_id=?")
            args.append(session_id)
        if status:
            where.append("status=?")
            args.append(status)
        rows, nxt = await self._page("alerts", where, args, limit, cursor)
        return [dict(r) for r in rows], nxt

    async def all_alerts(self, session_id: str) -> list[dict]:
        rows = await (await self.conn.execute(
            "SELECT * FROM alerts WHERE session_id=? ORDER BY created_at, id", (session_id,))).fetchall()
        return [dict(r) for r in rows]

    async def decide(self, alert_id: str, decision: str, note: str | None, operator: str | None,
                     reason: str | None = None) -> dict:
        row = await self.get_alert(alert_id)
        if row is None:
            raise KeyError(alert_id)
        decided_at = now_iso()
        decision_s = round((parse_iso(decided_at) - parse_iso(row["created_at"])).total_seconds(), 3)
        status = "confirmed" if decision == "confirm" else "dismissed"
        cur = await self.conn.execute(  # the status guard makes a concurrent second decision lose
            "UPDATE alerts SET status=?, decision=?, reason=?, note=?, operator=?, decided_at=?, decision_s=? "
            "WHERE id=? AND status='pending'",
            (status, decision, reason, note, operator, decided_at, decision_s, alert_id))
        await self.conn.commit()
        if cur.rowcount == 0:
            raise AlreadyDecided(alert_id)
        return await self.get_alert(alert_id)

    async def alert_counts(self, session_id: str) -> dict:
        rows = await (await self.conn.execute(
            "SELECT status, decision_s, reason FROM alerts WHERE session_id=?", (session_id,))).fetchall()
        c = {"pending": 0, "confirmed": 0, "dismissed": 0}
        times, reasons = [], Counter()
        for r in rows:
            c[r["status"]] += 1
            if r["status"] == "dismissed":
                reasons[r["reason"] or "unspecified"] += 1
            if r["decision_s"] is not None:
                times.append(r["decision_s"])
        decided = c["confirmed"] + c["dismissed"]
        return {**c, "alerts_total": len(rows), "dismiss_rate": round(c["dismissed"] / decided, 3) if decided else None,
                "median_decision_s": round(statistics.median(times), 3) if times else None,
                "dismiss_reasons": dict(reasons)}
