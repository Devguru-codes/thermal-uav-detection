from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.inference.types import Detection
from app.main import create_app


class FakeDetector:
    """Stands in for the ONNX detector: one Person box that drifts right each call, plus a Car."""

    provider_in_use, precision, warmup_ms, sha256, input_size = "cpu", "fp32", 1.0, "0" * 64, 640
    classes = ["Person", "Car", "Bicycle", "OtherVehicle"]
    model_path = Path("fake.onnx")
    metrics = None

    def __init__(self, score: float = 0.9):
        self.calls, self.score = 0, score

    def detect(self, frame: np.ndarray, conf: float, classes: set[int] | None = None) -> tuple[list[Detection], float]:
        return self.infer(self.prepare(frame), conf, classes)

    def prepare(self, frame: np.ndarray) -> np.ndarray:
        return frame

    def infer(self, prepared, conf: float, classes: set[int] | None = None) -> tuple[list[Detection], float]:
        self.calls += 1
        x = 50 + (self.calls % 100)
        dets = [Detection(0, self.score, (x, 60.0, x + 12.0, 90.0)), Detection(1, 0.8, (200.0, 200.0, 260.0, 230.0))]
        return [d for d in dets if d.score >= conf and (classes is None or d.class_id in classes)], 1.0

    def gpu_memory_mb(self) -> float | None:
        return None


def make_settings(tmp_path: Path, **kw) -> Settings:
    base = dict(
        _env_file=None, upload_dir=tmp_path / "uploads", db_path=tmp_path / "db.sqlite3",
        snapshot_dir=tmp_path / "snapshots", source_allowed_dirs=[str(tmp_path / "videos")],
        frontend_enabled=False, warmup_runs=0,
    )
    base.update(kw)
    return Settings(**base)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, detector=FakeDetector())) as c:
        yield c
