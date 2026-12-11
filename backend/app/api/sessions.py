"""Sessions: start, list, stop, change the alert rule, live video (MJPEG), events (SSE), summary, CSV."""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from starlette.background import BackgroundTask

from ..errors import ApiError, not_found
from ..schemas import (
    AlertRulePatch,
    ErrorOut,
    Session,
    SessionCreate,
    SessionPage,
    SessionStatus,
    SessionSummary,
    ZonesIn,
)
from ..security import require_api_key, require_api_key_or_query
from ..serialize import session_out
from ..storage.db import now_iso, parse_iso
from ..storage.export import write_training_zip

router = APIRouter(tags=["sessions"])
auth = [Depends(require_api_key)]
NO_CACHE = {"Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no"}


async def _session_dict(request: Request, session_id: str) -> dict:
    live = request.app.state.manager.get(session_id)
    if live:
        return live.to_dict()
    row = await request.app.state.db.get_session(session_id)
    if row is None:
        raise not_found("session", session_id)
    return session_out(row)


@router.post("/sessions", response_model=Session, status_code=201, dependencies=auth,
             responses={400: {"model": ErrorOut}, 404: {"model": ErrorOut}, 409: {"model": ErrorOut},
                        422: {"model": ErrorOut}})
async def create_session(request: Request, body: SessionCreate):
    s = request.app.state.settings
    if body.alert and body.alert.m > s.alert_m_max:
        raise ApiError(422, "validation_error", f"alert.m must be <= {s.alert_m_max}")
    session = await request.app.state.manager.create(body)
    return session.to_dict()


@router.get("/sessions", response_model=SessionPage, dependencies=auth)
async def list_sessions(request: Request, status: SessionStatus | None = None,
                        limit: int = Query(50, ge=1, le=200), cursor: str | None = None):
    manager = request.app.state.manager
    try:
        rows, nxt = await request.app.state.db.list_sessions(status, limit, cursor)
    except ValueError as e:
        raise ApiError(422, "validation_error", str(e)) from e
    items = [manager.get(r["id"]).to_dict() if manager.get(r["id"]) else session_out(r) for r in rows]
    return {"items": items, "next_cursor": nxt}


@router.get("/sessions/{session_id}", response_model=Session, dependencies=auth, responses={404: {"model": ErrorOut}})
async def get_session(request: Request, session_id: str):
    return await _session_dict(request, session_id)


@router.delete("/sessions/{session_id}", status_code=204, dependencies=auth,
               responses={404: {"model": ErrorOut}, 409: {"model": ErrorOut}})
async def delete_session(request: Request, session_id: str):
    """An ended session, its alerts and their snapshots. Alert data otherwise grows for as long as the server runs."""
    state = request.app.state
    live = state.manager.get(session_id)
    if live is not None and live.active:
        raise ApiError(409, "session_running", "Stop the session before deleting it")
    if live is None and await state.db.get_session(session_id) is None:
        raise not_found("session", session_id)
    await state.db.delete_session(session_id)  # rows first: a failed file delete leaves files, never dangling rows
    state.manager.sessions.pop(session_id, None)
    await asyncio.to_thread(shutil.rmtree, state.settings.snapshot_dir / session_id, ignore_errors=True)
    return Response(status_code=204)


@router.post("/sessions/{session_id}/stop", response_model=Session, dependencies=auth,
             responses={404: {"model": ErrorOut}})
async def stop_session(request: Request, session_id: str):
    if await request.app.state.manager.stop(session_id) is None:
        await _session_dict(request, session_id)  # 404 if unknown; already-ended sessions are returned as they are
    return await _session_dict(request, session_id)


@router.patch("/sessions/{session_id}/alert-rule", response_model=Session, dependencies=auth,
              responses={404: {"model": ErrorOut}, 409: {"model": ErrorOut}, 422: {"model": ErrorOut}})
async def patch_alert_rule(request: Request, session_id: str, body: AlertRulePatch):
    live = request.app.state.manager.get(session_id)
    if live is None or not live.active:
        await _session_dict(request, session_id)
        raise ApiError(409, "session_not_running", "The session has ended")
    cur = live.alert_rule
    n, m, t = body.n or cur["n"], body.m or cur["m"], body.threshold or cur["threshold"]
    if not 1 <= n <= m or m > request.app.state.settings.alert_m_max:
        raise ApiError(422, "validation_error", f"need 1 <= n <= m <= {request.app.state.settings.alert_m_max}")
    live.reconfigure(n, m, t)
    await request.app.state.db.update_session(session_id, alert=live.alert_rule)
    return live.to_dict()


@router.put("/sessions/{session_id}/zones", response_model=Session, dependencies=auth,
            responses={404: {"model": ErrorOut}, 409: {"model": ErrorOut}, 422: {"model": ErrorOut}})
async def put_zones(request: Request, session_id: str, body: ZonesIn):
    """Replace the session's alert zones; applies from the next frame. An empty list = alerts everywhere."""
    live = request.app.state.manager.get(session_id)
    if live is None or not live.active:
        await _session_dict(request, session_id)
        raise ApiError(409, "session_not_running", "The session has ended")
    live.set_zones([z.model_dump() for z in body.zones])
    await request.app.state.db.update_session(session_id, options=live.options)
    return live.to_dict()


@router.get("/sessions/{session_id}/stream.mjpg", dependencies=[Depends(require_api_key_or_query)],
            response_class=StreamingResponse,
            responses={200: {"content": {"multipart/x-mixed-replace": {}}}, 404: {"model": ErrorOut},
                       409: {"model": ErrorOut}})
async def stream_mjpeg(request: Request, session_id: str,
                       quality: int | None = Query(None, ge=10, le=95),
                       max_fps: float | None = Query(None, ge=1, le=60),
                       width: int | None = Query(None, ge=160, le=1920),
                       draw: Literal["all", "alerts", "none"] = "all"):
    s, metrics = request.app.state.settings, request.app.state.metrics
    live = request.app.state.manager.get(session_id)
    if live is None or not live.active:
        await _session_dict(request, session_id)
        raise ApiError(409, "session_not_running", "The session has ended")
    params = {"quality": quality or s.stream_jpeg_quality, "width": width, "draw": draw}

    async def body():
        metrics.mjpeg_clients += 1
        try:
            async for jpg in live.broadcaster.frames(params, max_fps or s.stream_max_fps):
                yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n%s\r\n" % (len(jpg), jpg)
        finally:
            metrics.mjpeg_clients -= 1

    return StreamingResponse(body(), media_type="multipart/x-mixed-replace; boundary=frame", headers=NO_CACHE)


@router.get("/sessions/{session_id}/events", dependencies=[Depends(require_api_key_or_query)],
            response_class=StreamingResponse,
            responses={200: {"content": {"text/event-stream": {}}}, 404: {"model": ErrorOut}})
async def events(request: Request, session_id: str):
    s, metrics = request.app.state.settings, request.app.state.metrics
    live = request.app.state.manager.get(session_id)
    current = await _session_dict(request, session_id)

    async def body():
        metrics.sse_clients += 1
        q = live.events.subscribe() if live else None
        try:
            yield "retry: 3000\n\n"
            first = {"session_id": session_id, "status": current["status"], "error": current["error"]}
            yield f"event: session.status\ndata: {json.dumps(first)}\n\n"
            if q is None:
                return
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), s.sse_heartbeat_s)
                except TimeoutError:
                    yield ": ping\n\n"
                    continue
                if msg is None:
                    return
                yield msg
        finally:
            metrics.sse_clients -= 1
            if q is not None:
                live.events.unsubscribe(q)

    return StreamingResponse(body(), media_type="text/event-stream", headers=NO_CACHE)


@router.get("/sessions/{session_id}/summary", response_model=SessionSummary, dependencies=auth,
            responses={404: {"model": ErrorOut}})
async def summary(request: Request, session_id: str):
    d = await _session_dict(request, session_id)
    counts = await request.app.state.db.alert_counts(session_id)
    duration = None
    if d["started_at"]:
        end = d["ended_at"]
        duration = round((parse_iso(end or now_iso()) - parse_iso(d["started_at"])).total_seconds(), 3)
    frames = d["stats"]["frames_processed"]
    return {"session_id": session_id, "status": d["status"], "duration_s": duration, "frames_processed": frames,
            "fps_mean": round(frames / duration, 2) if duration else None, **counts}


@router.get("/sessions/{session_id}/alerts.csv", dependencies=auth, response_class=Response,
            responses={200: {"content": {"text/csv": {}}}, 404: {"model": ErrorOut}})
async def alerts_csv(request: Request, session_id: str):
    await _session_dict(request, session_id)
    rows = await request.app.state.db.all_alerts(session_id)
    cols = ["alert_id", "session_id", "track_id", "class_name", "score", "x1", "y1", "x2", "y2", "frame_index",
            "frame_time_s", "created_at", "status", "decision", "reason", "note", "operator", "decided_at",
            "decision_s", "lat", "lon", "geo_method"]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(cols)
    for r in rows:
        w.writerow([r["id"], *(r[c] for c in cols[1:])])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{session_id}_alerts.csv"'})


@router.get("/sessions/{session_id}/training-export.zip", dependencies=auth, response_class=FileResponse,
            responses={200: {"content": {"application/zip": {}}}, 404: {"model": ErrorOut}})
async def training_export(request: Request, session_id: str):
    """Decided alerts as a YOLO dataset (frames, labels, decisions.csv) to review and retrain on."""
    await _session_dict(request, session_id)
    rows = await request.app.state.db.all_alerts(session_id)
    fd, tmp = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    try:
        n = await asyncio.to_thread(write_training_zip, rows, request.app.state.detector.classes, Path(tmp))
    except BaseException:
        os.unlink(tmp)
        raise
    return FileResponse(tmp, media_type="application/zip", filename=f"{session_id}_training.zip",
                        headers={"X-Images": str(n)}, background=BackgroundTask(os.unlink, tmp))
