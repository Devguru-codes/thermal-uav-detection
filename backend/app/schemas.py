"""Request and response models: the API contract in docs/backend.md."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Box = tuple[float, float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- system ----
class Health(_Model):
    status: Literal["ok"] = "ok"
    version: str
    uptime_s: float


class Ready(_Model):
    ready: bool
    provider: str | None = None
    precision: str | None = None
    warmup_ms: float | None = None


class Percentiles(_Model):
    p50: float | None
    p95: float | None
    p99: float | None


class DetectMetrics(_Model):
    count: int
    latency_ms: Percentiles


class MetricsOut(_Model):
    uptime_s: float
    requests_total: int
    detect: DetectMetrics
    inference_ms: Percentiles
    sessions_active: int
    frames_processed_total: int
    frames_dropped_total: int
    sse_clients: int
    mjpeg_clients: int
    gpu_memory_mb: float | None


class AlertRuleIn(_Model):
    n: int = Field(ge=1)
    m: int = Field(ge=1)
    threshold: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _n_le_m(self) -> AlertRuleIn:
        if self.n > self.m:
            raise ValueError("n must be <= m")
        return self


class ModelDefaults(_Model):
    conf_threshold: float
    alert: AlertRuleIn


class ModelInfo(_Model):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    name: str
    file: str
    sha256: str
    runtime: str
    provider: str
    precision: str
    input_size: int
    classes: list[str]
    alert_classes: list[str]
    defaults: ModelDefaults
    licence: str
    tested_limits: str


# ---- detect ----
class DetectionOut(_Model):
    class_id: int
    class_name: str
    score: float
    box: Box


class DetectOut(_Model):
    width: int
    height: int
    inference_ms: float
    total_ms: float
    detections: list[DetectionOut]


# ---- videos ----
class Video(_Model):
    video_id: str
    filename: str
    size_bytes: int
    frames: int
    fps: float
    width: int
    height: int
    duration_s: float
    created_at: str
    telemetry_samples: int = 0


class VideoPage(_Model):
    items: list[Video]
    next_cursor: str | None


# ---- sessions ----
class SourceSpec(_Model):
    type: Literal["video", "file", "stream", "webcam"]
    video_id: str | None = None
    path: str | None = Field(None, max_length=1024)
    url: str | None = Field(None, max_length=2048)
    index: int | None = Field(None, ge=0)

    @model_validator(mode="after")
    def _fields(self) -> SourceSpec:
        need = {"video": "video_id", "file": "path", "stream": "url"}.get(self.type)
        if need and not getattr(self, need):
            raise ValueError(f"source.{need} is required for type '{self.type}'")
        if self.type == "stream" and not self.url.lower().startswith(("rtsp://", "rtsps://", "http://", "https://")):
            raise ValueError("source.url must start with rtsp://, rtsps://, http:// or https://")
        if self.type == "webcam" and self.index is None:
            self.index = 0
        return self


class AlertRulePatch(_Model):
    n: int | None = Field(None, ge=1)
    m: int | None = Field(None, ge=1)
    threshold: float | None = Field(None, gt=0, le=1)


Polarity = Literal["white_hot", "black_hot"]
Point = tuple[float, float]


class Zone(_Model):
    name: str = Field(min_length=1, max_length=64)
    mode: Literal["include", "exclude"]
    points: list[Point] = Field(min_length=3, max_length=64, description="Polygon corners, 0-1 of frame width/height")

    @model_validator(mode="after")
    def _in_frame(self) -> Zone:
        if not all(0 <= x <= 1 and 0 <= y <= 1 for x, y in self.points):
            raise ValueError("zone points are fractions of the frame: 0 <= x, y <= 1")
        return self


class ZonesIn(_Model):
    zones: list[Zone] = Field(max_length=20)


class SessionCreate(_Model):
    source: SourceSpec
    polarity: Polarity = Field("white_hot", description="black_hot frames are inverted for the model only")
    zones: list[Zone] = Field([], max_length=20, description="Where people may alert; empty = everywhere")
    alert: AlertRuleIn | None = None
    conf_threshold: float | None = Field(None, gt=0, le=1)
    realtime: bool = True
    loop: bool = False
    max_fps: float | None = Field(None, gt=0, le=240)


class SessionStats(_Model):
    frames_read: int = 0
    frames_processed: int = 0
    frames_dropped: int = 0
    fps: float = 0.0
    inference_ms_p50: float | None = None
    latency_ms_p95: float | None = None
    alerts_total: int = 0
    viewers: int = 0
    reconnects: int = 0


SessionStatus = Literal["starting", "running", "stopping", "stopped", "finished", "failed"]


class Session(_Model):
    id: str
    status: SessionStatus
    source: SourceSpec
    alert: AlertRuleIn
    conf_threshold: float
    polarity: Polarity = "white_hot"
    zones: list[Zone] = []
    created_at: str
    started_at: str | None = None
    ended_at: str | None = None
    error: str | None = None
    stats: SessionStats


class SessionPage(_Model):
    items: list[Session]
    next_cursor: str | None


class SessionSummary(_Model):
    session_id: str
    status: SessionStatus
    duration_s: float | None
    frames_processed: int
    fps_mean: float | None
    alerts_total: int
    confirmed: int
    dismissed: int
    pending: int
    dismiss_rate: float | None
    median_decision_s: float | None
    dismiss_reasons: dict[str, int]


# ---- alerts ----
AlertStatus = Literal["pending", "confirmed", "dismissed"]


Reason = Literal["person", "animal", "vehicle", "background", "other"]


class DecisionIn(_Model):
    decision: Literal["confirm", "dismiss"]
    reason: Reason | None = Field(None, description="What the alert really shows; most useful on a dismiss")
    note: str | None = Field(None, max_length=500)
    operator: str | None = Field(None, max_length=64)

    @model_validator(mode="after")
    def _reason_fits(self) -> DecisionIn:
        if self.decision == "confirm" and self.reason not in (None, "person"):
            raise ValueError("a confirmed alert is a person; use dismiss for other reasons")
        if self.decision == "dismiss" and self.reason == "person":
            raise ValueError("a dismissed alert cannot be a person; confirm it instead")
        return self


class DecisionOut(_Model):
    decision: Literal["confirm", "dismiss"]
    reason: Reason | None
    note: str | None
    operator: str | None
    decided_at: str
    decision_s: float


class Alert(_Model):
    id: str
    session_id: str
    track_id: int
    class_name: str
    score: float
    box: Box
    frame_index: int
    frame_time_s: float
    created_at: str
    status: AlertStatus
    decision: DecisionOut | None
    snapshot_url: str
    position: Position | None = None
    clip_url: str | None = None


class Position(_Model):
    lat: float
    lon: float
    method: Literal["projected", "drone"]


class AlertPage(_Model):
    items: list[Alert]
    next_cursor: str | None


class ErrorDetail(_Model):
    code: str
    message: str
    details: object | None = None
    request_id: str | None = None


class ErrorOut(_Model):
    error: ErrorDetail
