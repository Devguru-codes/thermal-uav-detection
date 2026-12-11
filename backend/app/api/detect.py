"""POST /detect: detections on one image."""

from __future__ import annotations

import asyncio
import time
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.responses import Response

from ..errors import ApiError
from ..inference.processing import draw, to_bgr8
from ..schemas import DetectOut, ErrorOut, Polarity
from ..security import require_api_key
from ..storage.files import check_pixels, extension, image_size, read_limited

router = APIRouter(tags=["detect"], dependencies=[Depends(require_api_key)])

IMAGE_TYPES = {"image/jpeg", "image/png", "image/bmp", "image/x-ms-bmp", "image/tiff"}
IMAGE_EXT = {"jpg", "jpeg", "png", "bmp", "tif", "tiff"}


def parse_classes(classes: str | None, names: list[str]) -> set[int] | None:
    if not classes:
        return None
    wanted = [c.strip() for c in classes.split(",") if c.strip()]
    unknown = [c for c in wanted if c not in names]
    if unknown:
        raise ApiError(422, "validation_error", f"Unknown classes {unknown}; known: {names}")
    return {names.index(c) for c in wanted}


def _decode(data: bytes, max_pixels: int) -> np.ndarray:
    check_pixels(*image_size(data), max_pixels, "Image")  # header only: a small file can hold a huge image
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)  # keeps 16-bit and grey
    if img is None:
        raise ApiError(422, "unreadable_media", "The file could not be decoded as an image")
    return img


def _annotate(img: np.ndarray, dets, names: list[str]) -> bytes:
    out = draw(to_bgr8(img).copy(), [(d.box, d.class_id, f"{names[d.class_id]} {d.score:.2f}") for d in dets])
    return cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()


@router.post("/detect", response_model=DetectOut,
             responses={200: {"content": {"image/jpeg": {}}}, 413: {"model": ErrorOut}, 415: {"model": ErrorOut},
                        422: {"model": ErrorOut}, 503: {"model": ErrorOut}})
async def detect(
    request: Request,
    file: UploadFile = File(..., description="JPEG, PNG, BMP or TIFF; 8- or 16-bit, grey or colour"),
    conf: float | None = Query(None, gt=0, le=1, description="Score threshold (default CONF_THRESHOLD)"),
    classes: str | None = Query(None, description="Comma list of class names to keep"),
    format: Literal["json", "jpeg"] = Query("json", description="json, or the image with boxes drawn"),
    polarity: Polarity = Query("white_hot", description="black_hot images are inverted for the model only"),
):
    t0 = time.perf_counter()
    state = request.app.state
    s, det = state.settings, state.detector
    if (file.content_type or "").lower() not in IMAGE_TYPES and extension(file.filename) not in IMAGE_EXT:
        raise ApiError(415, "unsupported_media_type", "Send a JPEG, PNG, BMP or TIFF image")
    keep = parse_classes(classes, det.classes)
    data = await read_limited(file, s.max_image_mb << 20)
    img = await asyncio.to_thread(_decode, data, s.max_frame_pixels)
    model_img = cv2.bitwise_not(to_bgr8(img)) if polarity == "black_hot" else img
    dets, infer_ms = await asyncio.to_thread(det.detect, model_img, conf or s.conf_threshold, keep)
    if format == "jpeg":
        body = await asyncio.to_thread(_annotate, img, dets, det.classes)
        state.metrics.detect.add((time.perf_counter() - t0) * 1000)
        return Response(body, media_type="image/jpeg")
    total = (time.perf_counter() - t0) * 1000
    state.metrics.detect.add(total)
    return DetectOut(
        width=img.shape[1], height=img.shape[0], inference_ms=round(infer_ms, 2), total_ms=round(total, 2),
        detections=[{"class_id": d.class_id, "class_name": det.classes[d.class_id], "score": round(d.score, 4),
                     "box": tuple(round(v, 1) for v in d.box)} for d in dets],
    )
