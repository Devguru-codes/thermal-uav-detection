"""Size-limited uploads, the request-body limit, image size checks and safe paths."""

from __future__ import annotations

import io
import json
import os
import uuid
from pathlib import Path, PurePosixPath, PureWindowsPath

from fastapi import HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from starlette.types import ASGIApp, Receive, Scope, Send

from ..errors import ApiError

CHUNK = 1 << 20


async def read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    """Read an upload into memory, refusing more than max_bytes (413)."""
    buf, size = bytearray(), 0
    while chunk := await upload.read(CHUNK):
        size += len(chunk)
        if size > max_bytes:
            raise ApiError(413, "too_large", f"File is larger than {max_bytes // (1 << 20)} MB")
        buf += chunk
    if not size:
        raise ApiError(422, "unreadable_media", "File is empty")
    return bytes(buf)


async def save_limited(upload: UploadFile, dest_dir: Path, ext: str, max_bytes: int) -> tuple[Path, int]:
    """Stream an upload to dest_dir/<random>.<ext>; removes the partial file on any failure."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    path, size = dest_dir / f"{uuid.uuid4().hex}.{ext}", 0
    try:
        with path.open("wb") as f:
            while chunk := await upload.read(CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise ApiError(413, "too_large", f"File is larger than {max_bytes // (1 << 20)} MB")
                f.write(chunk)
        if not size:
            raise ApiError(422, "unreadable_media", "File is empty")
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return path, size


class BodyLimit:
    """Pure ASGI: refuses a POST body over its route's limit while it arrives. Starlette would otherwise write the
    whole multipart upload to a temporary file before the endpoint could check its size."""

    def __init__(self, app: ASGIApp, limits: dict[str, int]):
        self.app, self.limits = app, limits  # request path suffix -> max body bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        limit = next((n for suffix, n in self.limits.items() if scope["path"].endswith(suffix)), None) \
            if scope["type"] == "http" and scope["method"] in ("POST", "PUT") else None
        if limit is None:
            return await self.app(scope, receive, send)
        message = f"Request body is larger than {limit >> 20} MB"
        declared = dict(scope["headers"]).get(b"content-length")
        if declared and declared.isdigit() and int(declared) > limit:
            body = json.dumps({"error": {"code": "too_large", "message": message, "details": None,
                                         "request_id": scope.get("state", {}).get("request_id")}}).encode()
            await send({"type": "http.response.start", "status": 413,
                        "headers": [(b"content-type", b"application/json"), (b"connection", b"close")]})
            await send({"type": "http.response.body", "body": body})
            return
        seen = 0

        async def limited() -> dict:  # chunked uploads have no Content-Length: count as they stream in
            nonlocal seen
            msg = await receive()
            seen += len(msg.get("body", b""))
            if seen > limit:
                raise HTTPException(413, message)  # FastAPI passes HTTPException through body parsing unchanged
            return msg

        await self.app(scope, limited, send)


def image_size(data: bytes) -> tuple[int, int]:
    """(width, height) from the image header, without decoding the pixels. 422 if it is not an image."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Image.DecompressionBombError as e:  # Pillow's own guard, far above MAX_FRAME_PIXELS
        raise ApiError(413, "too_large", "The image has too many pixels (MAX_FRAME_PIXELS)") from e
    except (UnidentifiedImageError, OSError) as e:
        raise ApiError(422, "unreadable_media", "The file could not be read as an image") from e


def check_pixels(width: int, height: int, max_pixels: int, what: str) -> None:
    if width * height > max_pixels:
        raise ApiError(413, "too_large", f"{what} is {width}x{height}; the limit is {max_pixels:,} pixels "
                                         "(MAX_FRAME_PIXELS)")


def safe_join(roots: list[Path], rel: str) -> Path:
    """Resolve `rel` inside one of `roots`; rejects absolute paths, `..` and symlink escapes (400)."""
    win, posix = PureWindowsPath(rel), PurePosixPath(rel)  # judge both styles, whatever OS the server runs on
    if win.drive or win.is_absolute() or posix.is_absolute() or ".." in win.parts or ".." in posix.parts:
        raise ApiError(400, "path_not_allowed", "Path must be relative to an allowed folder, without '..'")
    p = Path(rel)
    for root in roots:
        cand = (root / p).resolve()
        if cand.is_relative_to(root.resolve()) and cand.is_file():
            return cand
    raise ApiError(400, "bad_source", f"File {rel!r} not found in the allowed folders")


def extension(filename: str | None) -> str:
    return os.path.splitext(filename or "")[1].lower().lstrip(".")
