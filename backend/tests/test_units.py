"""Small units whose failure paths the end-to-end tests do not reach: upload limits and clean-up, image guards,
frame formats, model-output checks, JSON logs, the event bus, the training export and models/download.py."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import logging
import struct
import zipfile
import zlib

import numpy as np
import pytest

from app.config import BACKEND_DIR
from app.errors import ApiError
from app.inference.processing import LetterboxMeta, postprocess, to_bgr8
from app.logs import _JsonFormatter, _RequestIdFilter, request_id_var
from app.pipeline.broadcast import EventBus
from app.storage.export import write_training_zip
from app.storage.files import image_size, save_limited


class FakeUpload:
    """Just enough of UploadFile: async read(n) over bytes."""

    def __init__(self, data: bytes):
        self._b = io.BytesIO(data)

    async def read(self, n: int = -1) -> bytes:
        return self._b.read(n)


# ---- uploads ----
def test_save_limited_writes_exactly_up_to_the_limit(tmp_path):
    path, size = asyncio.run(save_limited(FakeUpload(b"x" * 100), tmp_path, "mp4", 100))
    assert size == 100 and path.read_bytes() == b"x" * 100 and path.suffix == ".mp4"


@pytest.mark.parametrize("data, status", [(b"x" * 101, 413), (b"", 422)])
def test_save_limited_removes_the_partial_file(tmp_path, data, status):
    with pytest.raises(ApiError) as e:
        asyncio.run(save_limited(FakeUpload(data), tmp_path, "mp4", 100))
    assert e.value.status == status
    assert list(tmp_path.iterdir()) == []  # nothing half-written is left on disk


def png_header_only(width: int, height: int) -> bytes:
    """A PNG that declares width x height but carries no pixels: the decompression-bomb case."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")


def test_image_size_reads_the_header_and_refuses_bombs():
    assert image_size(png_header_only(640, 512)) == (640, 512)
    with pytest.raises(ApiError) as e:  # 400 MP: Pillow's own bomb guard, before any pixel is decoded
        image_size(png_header_only(20000, 20000))
    assert e.value.status == 413
    with pytest.raises(ApiError) as e:
        image_size(b"definitely not an image")
    assert e.value.status == 422


# ---- frames and model output ----
@pytest.mark.parametrize("frame", [np.zeros((4, 5, 4), np.uint8), np.zeros((4, 5, 1), np.uint8),
                                   np.zeros((4, 5), np.uint8), np.zeros((4, 5), np.uint16)])
def test_to_bgr8_gives_three_channel_uint8(frame):
    out = to_bgr8(frame)
    assert out.shape == (4, 5, 3) and out.dtype == np.uint8


def test_postprocess_rejects_unknown_layouts_and_handles_empty():
    meta = LetterboxMeta(1.0, 0, 0, 640, 640)
    with pytest.raises(ValueError, match="unexpected model output"):
        postprocess(np.zeros((1, 2, 3, 4), np.float32), meta, 0.25)
    e2e = np.zeros((1, 300, 6), np.float32)  # end-to-end head, every score 0
    assert postprocess(e2e, meta, 0.25) == []


def test_unknown_provider_is_refused(tmp_path):
    from app.inference.engine import Detector

    model = tmp_path / "m.onnx"
    model.write_bytes(b"not loaded: the provider check comes first")
    with pytest.raises(ValueError, match="unknown provider"):
        Detector(model, ["Person"], 640, provider="tpu")


# ---- logs and events ----
def test_json_logs_carry_the_request_id_and_exceptions():
    record = logging.makeLogRecord({"name": "t", "levelname": "ERROR", "msg": "boom %s", "args": (1,)})
    token = request_id_var.set("req-123")
    try:
        _RequestIdFilter().filter(record)
    finally:
        request_id_var.reset(token)
    try:
        raise RuntimeError("why")
    except RuntimeError:
        import sys

        record.exc_info = sys.exc_info()
    out = json.loads(_JsonFormatter().format(record))
    assert out["message"] == "boom 1" and out["request_id"] == "req-123" and "RuntimeError: why" in out["exc"]


def test_event_bus_close_reaches_a_full_queue():
    bus = EventBus(queue_size=2)
    q = bus.subscribe()
    for i in range(2):
        bus.publish("e", {"i": i})
    bus.close()  # the queue was full: the oldest event makes room for the end marker
    assert [q.get_nowait() for _ in range(2)][-1] is None


# ---- training export ----
def test_training_export_skips_pending_unknown_class_and_missing_frames(tmp_path):
    frame = tmp_path / "f.jpg"
    frame.write_bytes(b"jpeg")
    base = {"session_id": "s", "track_id": 1, "score": 0.9, "x1": 10, "y1": 10, "x2": 20, "y2": 30,
            "frame_time_s": 1.0, "operator": None, "note": None, "reason": None, "frame": str(frame),
            "frame_boxes": json.dumps({"w": 100, "h": 100, "boxes": [[1, 50, 50, 60, 60, 2], [0, 10, 10, 20, 30, 1]]})}
    rows = [{**base, "id": "a1", "status": "confirmed", "decision": "confirm", "class_name": "Person"},
            {**base, "id": "a2", "status": "pending", "decision": None, "class_name": "Person"},
            {**base, "id": "a3", "status": "dismissed", "decision": "dismiss", "class_name": "Tank"},
            {**base, "id": "a4", "status": "confirmed", "decision": "confirm", "class_name": "Person",
             "frame": str(tmp_path / "gone.jpg")}]
    out = tmp_path / "x.zip"
    assert write_training_zip(rows, ["Person", "Car"], out) == 1
    z = zipfile.ZipFile(out)
    assert sorted(n for n in z.namelist() if n.startswith("images/")) == ["images/a1.jpg"]
    lines = z.read("labels/a1.txt").decode().splitlines()
    assert lines[0].startswith("1 ") and lines[1] == "0 0.150000 0.200000 0.100000 0.200000"  # car kept, person added


# ---- models/download.py ----
def load_download(tmp_path, monkeypatch, payload: bytes):
    spec = importlib.util.spec_from_file_location("download", BACKEND_DIR.parent / "models" / "download.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path)
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(mod.urllib.request, "urlopen", urlopen)
    return mod, calls


def test_download_checks_the_checksum(tmp_path, monkeypatch):
    good = b"weights"
    entry = {"file": "m.onnx", "url": "https://example.invalid/m.onnx", "sha256": hashlib.sha256(good).hexdigest()}
    mod, calls = load_download(tmp_path, monkeypatch, good)
    assert mod.fetch(entry).read_bytes() == good and len(calls) == 1
    mod.fetch(entry)
    assert len(calls) == 1  # already there with the right checksum: not downloaded again

    (tmp_path / "m.onnx").unlink()
    mod, calls = load_download(tmp_path, monkeypatch, b"tampered")
    with pytest.raises(SystemExit, match="checksum mismatch"):
        mod.fetch(entry)
    assert list(tmp_path.iterdir()) == []  # neither the bad file nor its .part is kept
