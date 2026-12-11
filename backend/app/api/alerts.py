"""Alerts: list, get, snapshot, operator decision."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse

from ..errors import ApiError, not_found
from ..schemas import Alert, AlertPage, DecisionIn, ErrorOut
from ..security import require_api_key, require_api_key_or_query
from ..serialize import alert_out
from ..storage.db import AlreadyDecided

router = APIRouter(tags=["alerts"])
auth = [Depends(require_api_key)]


@router.get("/alerts", response_model=AlertPage, dependencies=auth)
async def list_alerts(request: Request, session_id: str | None = None,
                      status: Literal["pending", "confirmed", "dismissed"] | None = None,
                      limit: int = Query(50, ge=1, le=200), cursor: str | None = None):
    try:
        rows, nxt = await request.app.state.db.list_alerts(session_id, status, limit, cursor)
    except ValueError as e:
        raise ApiError(422, "validation_error", str(e)) from e
    prefix = request.app.state.settings.api_prefix
    return {"items": [alert_out(r, prefix) for r in rows], "next_cursor": nxt}


@router.get("/alerts/{alert_id}", response_model=Alert, dependencies=auth, responses={404: {"model": ErrorOut}})
async def get_alert(request: Request, alert_id: str):
    row = await request.app.state.db.get_alert(alert_id)
    if row is None:
        raise not_found("alert", alert_id)
    return alert_out(row, request.app.state.settings.api_prefix)


@router.get("/alerts/{alert_id}/snapshot.jpg", dependencies=[Depends(require_api_key_or_query)],
            response_class=FileResponse, responses={200: {"content": {"image/jpeg": {}}}, 404: {"model": ErrorOut}})
async def snapshot(request: Request, alert_id: str):
    row = await request.app.state.db.get_alert(alert_id)
    if row is None or not row["snapshot"] or not Path(row["snapshot"]).is_file():
        raise not_found("snapshot of alert", alert_id)
    return FileResponse(row["snapshot"], media_type="image/jpeg", headers={"Cache-Control": "private, max-age=86400"})


@router.get("/alerts/{alert_id}/clip.webp", dependencies=[Depends(require_api_key_or_query)],
            response_class=FileResponse, responses={200: {"content": {"image/webp": {}}}, 404: {"model": ErrorOut}})
async def clip(request: Request, alert_id: str):
    """Animated WebP of the seconds around the alert (ALERT_CLIPS); plays in an <img>."""
    row = await request.app.state.db.get_alert(alert_id)
    if row is None or not row.get("clip") or not Path(row["clip"]).is_file():
        raise not_found("clip of alert", alert_id)
    return FileResponse(row["clip"], media_type="image/webp", headers={"Cache-Control": "private, max-age=86400"})


@router.post("/alerts/{alert_id}/decision", response_model=Alert, dependencies=auth,
             responses={404: {"model": ErrorOut}, 409: {"model": ErrorOut}, 422: {"model": ErrorOut}})
async def decide(request: Request, alert_id: str, body: DecisionIn):
    state = request.app.state
    try:
        row = await state.db.decide(alert_id, body.decision, body.note, body.operator, body.reason)
    except KeyError:
        raise not_found("alert", alert_id) from None
    except AlreadyDecided:
        raise ApiError(409, "already_decided", "This alert already has a decision") from None
    out = alert_out(row, state.settings.api_prefix)
    live = state.manager.get(row["session_id"])
    if live is not None and not live.events.closed:
        live.events.publish("alert.decided", out)
    return out
