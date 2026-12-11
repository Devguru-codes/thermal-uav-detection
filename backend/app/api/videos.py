"""Video uploads: POST/GET/DELETE /videos."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, Query, Request, Response, UploadFile

from ..errors import ApiError, not_found
from ..geo import parse_csv, parse_srt
from ..pipeline.sources import probe_video
from ..schemas import ErrorOut, Video, VideoPage
from ..security import require_api_key
from ..storage.db import new_id, now_iso
from ..storage.files import extension, read_limited, save_limited

router = APIRouter(tags=["videos"], dependencies=[Depends(require_api_key)])


def _public(v: dict) -> dict:
    return {k: v[k] for k in Video.model_fields if k in v}


@router.post("/videos", response_model=Video, status_code=201,
             responses={413: {"model": ErrorOut}, 415: {"model": ErrorOut}, 422: {"model": ErrorOut}})
async def upload_video(request: Request, file: UploadFile = File(..., description="mp4, avi, mkv or mov")):
    s, db = request.app.state.settings, request.app.state.db
    ext = extension(file.filename)
    if ext not in s.allowed_video_ext:
        raise ApiError(415, "unsupported_media_type", f"Allowed video types: {', '.join(s.allowed_video_ext)}")
    path, size = await save_limited(file, s.upload_dir, ext, s.max_upload_mb << 20)
    try:
        info = await asyncio.to_thread(probe_video, path, s.max_frame_pixels)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    v = {"video_id": new_id("vid"), "filename": Path(file.filename or f"upload.{ext}").name[:255], "path": str(path),
         "size_bytes": size, **info, "created_at": now_iso()}
    await db.add_video(v)
    return _public(v)


@router.get("/videos", response_model=VideoPage)
async def list_videos(request: Request, limit: int = Query(50, ge=1, le=200), cursor: str | None = None):
    try:
        items, nxt = await request.app.state.db.list_videos(limit, cursor)
    except ValueError as e:
        raise ApiError(422, "validation_error", str(e)) from e
    return {"items": [_public(v) for v in items], "next_cursor": nxt}


@router.get("/videos/{video_id}", response_model=Video, responses={404: {"model": ErrorOut}})
async def get_video(request: Request, video_id: str):
    v = await request.app.state.db.get_video(video_id)
    if v is None:
        raise not_found("video", video_id)
    return _public(v)


@router.delete("/videos/{video_id}", status_code=204, responses={404: {"model": ErrorOut}, 409: {"model": ErrorOut}})
async def delete_video(request: Request, video_id: str):
    state = request.app.state
    v = await state.db.get_video(video_id)
    if v is None:
        raise not_found("video", video_id)
    if state.manager.video_in_use(video_id):
        raise ApiError(409, "video_in_use", "A running session is reading this video")
    await state.db.delete_video(video_id)
    Path(v["path"]).unlink(missing_ok=True)
    if v.get("telemetry"):
        Path(v["telemetry"]).unlink(missing_ok=True)
    return Response(status_code=204)


@router.put("/videos/{video_id}/telemetry", response_model=Video,
            responses={404: {"model": ErrorOut}, 413: {"model": ErrorOut}, 415: {"model": ErrorOut},
                       422: {"model": ErrorOut}})
async def put_telemetry(request: Request, video_id: str,
                        file: UploadFile = File(..., description="DJI .srt subtitle file or a .csv flight log")):
    """Attach the drone's flight log so this video's alerts get map positions. Replaces any earlier one."""
    s, db = request.app.state.settings, request.app.state.db
    v = await db.get_video(video_id)
    if v is None:
        raise not_found("video", video_id)
    ext = extension(file.filename)
    if ext not in ("srt", "csv"):
        raise ApiError(415, "unsupported_media_type", "Send a DJI .srt file or a .csv flight log")
    text = (await read_limited(file, s.max_image_mb << 20)).decode("utf-8", errors="replace")
    try:
        samples = sorted(parse_srt(text) if ext == "srt" else parse_csv(text), key=lambda x: x["t"])
    except ValueError as e:
        raise ApiError(422, "unreadable_media", str(e)) from e
    if not samples:
        raise ApiError(422, "unreadable_media", "No position samples found (need latitude, longitude, altitude)")
    path = Path(v["path"]).with_suffix(".telemetry.json")
    await asyncio.to_thread(path.write_text, json.dumps(samples), "utf-8")
    await db.set_telemetry(video_id, str(path), len(samples))
    return _public(await db.get_video(video_id))
