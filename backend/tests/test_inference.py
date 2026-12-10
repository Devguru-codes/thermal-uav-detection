"""Pre/post-processing units, and the real model against Ultralytics' own ONNX predict (marked `model`)."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import BACKEND_DIR, Settings
from app.inference.processing import letterbox, postprocess, preprocess, to_bgr8

MODEL = Settings(_env_file=None).model_path  # the serving model (python models/download.py)
CLASSES = ["Person", "Car", "Bicycle", "OtherVehicle"]


def thermal_frame(seed=0, h=512, w=640):
    """Dark noisy background with warm person-sized and car-sized blobs, like a white-hot thermal frame."""
    rng = np.random.default_rng(seed)
    a = rng.normal(70, 8, (h, w)).clip(0, 255)
    for _ in range(12):
        x, y = rng.integers(20, w - 40), rng.integers(20, h - 40)
        bw, bh = (rng.integers(5, 9), rng.integers(10, 22)) if rng.random() < 0.6 else (rng.integers(20, 40),) * 2
        a[y:y + bh, x:x + bw] = rng.normal(210, 10, (bh, bw))
    return a.astype(np.uint8)


def test_letterbox_geometry():
    img, m = letterbox(np.zeros((512, 640, 3), np.uint8), 640)
    assert img.shape == (640, 640, 3) and m.ratio == 1.0 and (m.pad_x, m.pad_y) == (0, 64)
    assert img[0, 0, 0] == 114 and img[64, 0, 0] == 0
    img, m = letterbox(np.zeros((100, 300, 3), np.uint8), 640)
    assert img.shape == (640, 640, 3) and m.ratio == pytest.approx(640 / 300)


def test_to_bgr8_and_preprocess():
    g16 = (np.arange(512 * 640, dtype=np.uint16).reshape(512, 640) * 7)
    b = to_bgr8(g16)
    assert b.dtype == np.uint8 and b.shape == (512, 640, 3) and b.min() == 0 and b.max() == 255
    x, m = preprocess(np.full((512, 640), 255, np.uint8), 640)
    assert x.shape == (1, 3, 640, 640) and x.dtype == np.float32 and x.max() == 1.0
    assert x[0, 0, 0, 0] == pytest.approx(114 / 255)


def _raw_output(boxes):
    """[1, 4 + 4, A] standard-head output from (cx, cy, w, h, class, score) tuples."""
    out = np.zeros((1, 8, len(boxes)), np.float32)
    for i, (cx, cy, w, h, c, s) in enumerate(boxes):
        out[0, :4, i] = (cx, cy, w, h)
        out[0, 4 + c, i] = s
    return out


def test_postprocess_nms_and_mapping():
    _, meta = letterbox(np.zeros((512, 640, 3), np.uint8), 640)  # pad_y = 64
    out = _raw_output([(100, 164, 10, 20, 0, 0.9),   # kept
                       (101, 165, 10, 20, 0, 0.8),   # suppressed by the first (same class, IoU high)
                       (101, 165, 10, 20, 1, 0.7),   # same place, other class: kept
                       (300, 300, 10, 10, 0, 0.05)])  # under conf
    d = postprocess(out, meta, conf=0.1)
    assert [(x.class_id, round(x.score, 2)) for x in d] == [(0, 0.9), (1, 0.7)]
    assert d[0].box == pytest.approx((95, 90, 105, 110))  # pad removed
    assert postprocess(out, meta, conf=0.1, classes={1})[0].class_id == 1
    assert postprocess(_raw_output([]), meta, conf=0.1) == []


def test_postprocess_end_to_end_layout():
    _, meta = letterbox(np.zeros((640, 640, 3), np.uint8), 640)
    out = np.array([[[10, 10, 20, 30, 0.9, 0], [0, 0, 5, 5, 0.01, 1]]], np.float32)
    d = postprocess(out, meta, conf=0.25)
    assert len(d) == 1 and d[0].box == (10, 10, 20, 30)


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_file(), reason="model file not downloaded")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_ultralytics_predict(seed):
    from ultralytics import YOLO

    from app.inference.engine import Detector

    frame = thermal_frame(seed)
    det = Detector(MODEL, CLASSES, 640, "cpu")
    ours, ms = det.detect(frame, conf=0.01)
    r = YOLO(str(MODEL), task="detect").predict(np.repeat(frame[..., None], 3, 2), imgsz=640, conf=0.01,
                                                iou=0.7, device="cpu", verbose=False)[0]
    ref = sorted(zip(r.boxes.conf.tolist(), r.boxes.cls.tolist(), r.boxes.xyxy.tolist(), strict=True), reverse=True)
    ours = sorted(((d.score, d.class_id, d.box) for d in ours), reverse=True)
    assert ms > 0 and len(ref) > 0
    assert abs(len(ours) - len(ref)) <= max(2, len(ref) // 50)  # boundary ties at conf/IoU may differ
    for (s1, c1, b1), (s2, c2, b2) in zip(ours[:20], ref[:20], strict=False):
        assert c1 == c2 and s1 == pytest.approx(s2, abs=2e-3) and np.allclose(b1, b2, atol=1.0)


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_file(), reason="model file not downloaded")
def test_detector_rejects_wrong_classes_and_missing_file(tmp_path):
    from app.inference.engine import Detector

    with pytest.raises(ValueError, match="do not match"):
        Detector(MODEL, ["Person", "Car"], 640, "cpu")
    with pytest.raises(ValueError, match="MODEL_INPUT_SIZE"):
        Detector(MODEL, CLASSES, 960, "cpu")
    with pytest.raises(FileNotFoundError):
        Detector(tmp_path / "none.onnx", CLASSES, 640, "cpu")


@pytest.mark.model
@pytest.mark.gpu
@pytest.mark.skipif(not MODEL.is_file(), reason="model file not downloaded")
@pytest.mark.parametrize("provider, precision", [("cuda", "fp32"), ("tensorrt", "fp16"), ("tensorrt", "fp32")])
def test_gpu_providers_agree_with_cpu(provider, precision):
    from app.inference.engine import Detector

    try:
        gpu = Detector(MODEL, CLASSES, 640, provider, precision, BACKEND_DIR / "../models/trt_cache")
    except RuntimeError as e:
        pytest.skip(f"{provider} unavailable: {e}")
    assert gpu.provider_in_use == provider and gpu.precision == (precision if provider == "tensorrt" else "fp32")
    cpu = Detector(MODEL, CLASSES, 640, "cpu")
    frame = thermal_frame(3)
    a = sorted(((d.score, d.class_id) for d in cpu.detect(frame, 0.25)[0]), reverse=True)
    b = sorted(((d.score, d.class_id) for d in gpu.detect(frame, 0.25)[0]), reverse=True)
    tol = 0.02 if precision == "fp16" else 2e-3
    assert abs(len(a) - len(b)) <= 1
    for (s1, c1), (s2, c2) in zip(a, b, strict=False):
        assert c1 == c2 and s1 == pytest.approx(s2, abs=tol)


@pytest.mark.model
@pytest.mark.skipif(not MODEL.is_file(), reason="model file not downloaded")
def test_unavailable_provider_fails_clearly_or_falls_back(monkeypatch):
    import onnxruntime as ort

    from app.inference.engine import Detector

    real = ort.InferenceSession

    def no_gpu(path, sess_options=None, providers=None):  # as on a machine without CUDA/TensorRT
        first = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
        if first != "CPUExecutionProvider":
            raise RuntimeError(f"{first} not available")
        return real(path, sess_options=sess_options, providers=providers)

    monkeypatch.setattr(ort, "InferenceSession", no_gpu)
    with pytest.raises(RuntimeError, match="PROVIDER_FALLBACK"):
        Detector(MODEL, CLASSES, 640, "tensorrt", "fp16")
    det = Detector(MODEL, CLASSES, 640, "tensorrt", "fp16", fallback=True)
    assert det.provider_in_use == "cpu" and det.precision == "fp32"
