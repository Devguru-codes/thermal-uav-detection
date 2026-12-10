"""Size-limited uploads and safe paths."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from fastapi import UploadFile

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


def safe_join(roots: list[Path], rel: str) -> Path:
    """Resolve `rel` inside one of `roots`; rejects absolute paths, `..` and symlink escapes (400)."""
    p = Path(rel)
    if p.is_absolute() or p.drive or ".." in p.parts:
        raise ApiError(400, "path_not_allowed", "Path must be relative to an allowed folder, without '..'")
    for root in roots:
        cand = (root / p).resolve()
        if cand.is_relative_to(root.resolve()) and cand.is_file():
            return cand
    raise ApiError(400, "bad_source", f"File {rel!r} not found in the allowed folders")


def extension(filename: str | None) -> str:
    return os.path.splitext(filename or "")[1].lower().lstrip(".")
