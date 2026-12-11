from __future__ import annotations

import cv2
import numpy as np

P = "/api/v1"


def png(a: np.ndarray) -> bytes:
    return cv2.imencode(".png", a)[1].tobytes()


def test_detect_json(client):
    r = client.post(f"{P}/detect", files={"file": ("f.png", png(np.zeros((512, 640), np.uint8)), "image/png")})
    assert r.status_code == 200, r.text
    j = r.json()
    assert (j["width"], j["height"]) == (640, 512) and j["inference_ms"] == 1.0
    assert [d["class_name"] for d in j["detections"]] == ["Person", "Car"]
    assert client.get(f"{P}/metrics").json()["detect"]["count"] == 1


def test_detect_16bit_grey_and_filters(client):
    a = (np.arange(512 * 640, dtype=np.uint16).reshape(512, 640))
    r = client.post(f"{P}/detect", params={"classes": "Car", "conf": 0.5},
                    files={"file": ("f.tiff", cv2.imencode(".tiff", a)[1].tobytes(), "image/tiff")})
    assert r.status_code == 200 and [d["class_name"] for d in r.json()["detections"]] == ["Car"]
    r = client.post(f"{P}/detect", params={"conf": 0.95}, files={"file": ("f.png", png(a), "image/png")})
    assert r.json()["detections"] == []


def test_detect_jpeg_output(client):
    r = client.post(f"{P}/detect", params={"format": "jpeg"},
                    files={"file": ("f.png", png(np.zeros((64, 64, 3), np.uint8)), "image/png")})
    assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.content[:2] == b"\xff\xd8"


def test_detect_errors(client, settings):
    ok = png(np.zeros((8, 8), np.uint8))
    r = client.post(f"{P}/detect", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415 and r.json()["error"]["code"] == "unsupported_media_type"
    r = client.post(f"{P}/detect", files={"file": ("a.png", b"not an image", "image/png")})
    assert r.status_code == 422 and r.json()["error"]["code"] == "unreadable_media"
    r = client.post(f"{P}/detect", files={"file": ("a.png", b"", "image/png")})
    assert r.status_code == 422
    big = b"\x00" * ((settings.max_image_mb << 20) + 1)
    assert client.post(f"{P}/detect", files={"file": ("a.png", big, "image/png")}).status_code == 413
    assert client.post(f"{P}/detect", params={"conf": 0}, files={"file": ("a.png", ok, "image/png")}).status_code == 422
    r = client.post(f"{P}/detect", params={"classes": "Tank"}, files={"file": ("a.png", ok, "image/png")})
    assert r.status_code == 422 and "Tank" in r.json()["error"]["message"]
    assert client.post(f"{P}/detect").status_code == 422  # no file


def test_detect_refuses_huge_images_before_decoding(client, settings):
    small_file = png(np.zeros((5000, 5000), np.uint8))  # a few KB that would decode to 25 MP
    assert len(small_file) < 1 << 20 and settings.max_frame_pixels < 5000 * 5000
    r = client.post(f"{P}/detect", files={"file": ("a.png", small_file, "image/png")})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
    assert "MAX_FRAME_PIXELS" in r.json()["error"]["message"]


def test_oversized_body_is_refused_before_it_is_stored(client, settings):
    limit = (settings.max_image_mb << 20) + (1 << 20)
    r = client.post(f"{P}/detect", files={"file": ("a.png", b"\0" * (limit + 1), "image/png")})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large" and r.json()["error"]["request_id"]
    chunks = (b"\0" * (1 << 20) for _ in range((limit >> 20) + 2))  # no Content-Length: counted as it streams
    r = client.post(f"{P}/detect", content=chunks, headers={"content-type": "multipart/form-data; boundary=b"})
    assert "content-length" not in r.request.headers
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"


def test_oversized_telemetry_is_refused_before_it_is_stored(client, settings):
    limit = (settings.max_image_mb << 20) + (1 << 20)
    url = f"{P}/videos/vid_any/telemetry"  # refused before routing, so the video need not exist
    r = client.put(url, files={"file": ("log.srt", b"\0" * (limit + 1), "text/plain")})
    assert r.status_code == 413 and r.json()["error"]["code"] == "too_large"
    chunks = (b"\0" * (1 << 20) for _ in range((limit >> 20) + 2))
    r = client.put(url, content=chunks, headers={"content-type": "multipart/form-data; boundary=b"})
    assert r.status_code == 413
