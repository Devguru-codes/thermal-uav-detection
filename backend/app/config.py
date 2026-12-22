"""All runtime settings, read from the environment or backend/.env and validated at start-up.

Every key is documented in docs/backend.md and listed in backend/.env.example.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent  # relative paths in .env resolve from here

CommaList = Annotated[list[str], NoDecode]
SourceType = Literal["video", "file", "stream", "webcam"]
Provider = Literal["cpu", "cuda", "tensorrt"]


def _split(v: object) -> object:
    if isinstance(v, str):
        return [s.strip() for s in v.split(",") if s.strip()]
    return v


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=BACKEND_DIR / ".env", env_file_encoding="utf-8", extra="ignore")

    # app
    app_env: Literal["development", "production"] = "development"
    host: str = "127.0.0.1"
    port: int = Field(8000, ge=1, le=65535)
    api_prefix: str = "/api/v1"
    api_key: SecretStr = SecretStr("")
    cors_origins: CommaList = []
    docs_enabled: bool | None = None  # unset: on in development, off in production
    frontend_enabled: bool = True
    frontend_dir: Path = Path("../frontend")
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = False

    # model and runtime
    model_name: str = "yolo26s-p2-hitmonet20"
    model_path: Path = Path("../models/weights/yolo26s-p2-hitmonet20-s0.onnx")
    model_classes: CommaList = ["Person", "Car", "Bicycle", "OtherVehicle"]
    model_input_size: int = Field(640, ge=32, le=4096)
    model_licence: str = "AGPL-3.0"
    model_tested_limits: str = (
        "Held-out HIT-UAV dates mAP50 0.51; MONET 0.77; BIRDSAI TestReal Person AP50 0.002 (does not work there)"
    )
    provider: Provider = "cpu"
    precision: Literal["fp32", "fp16"] = "fp32"
    provider_fallback: bool = False
    trt_cache_dir: Path = Path("../models/trt_cache")
    trt_workspace_mb: int = Field(1024, ge=64)
    trt_lib_dir: Path | None = None  # TensorRT DLL/so folder; unset = found from the tensorrt pip package
    cpu_threads: int = Field(0, ge=0)
    warmup_runs: int = Field(10, ge=0)

    # detection, alerts, tracking
    conf_threshold: float = Field(0.25, gt=0, le=1)  # /detect default
    session_conf_threshold: float = Field(0.1, gt=0, le=1)  # detections fed to the tracker (research value)
    nms_iou: float = Field(0.7, gt=0, le=1)
    max_det: int = Field(300, ge=1)
    alert_n: int = Field(5, ge=1)
    alert_m: int = Field(10, ge=1)
    alert_threshold: float = Field(0.40, gt=0, le=1)
    alert_m_max: int = Field(300, ge=1)
    alert_classes: CommaList = ["Person"]
    # one alert per person across tracker ID switches (research/reports/alert_merge_2026-12-11.md); 0 = off
    alert_merge_frames: int = Field(60, ge=0)
    alert_merge_dist: float = Field(1.0, ge=0)
    track_high_thresh: float = Field(0.25, ge=0, le=1)  # ByteTrack defaults, as Ultralytics bytetrack.yaml (research)
    track_low_thresh: float = Field(0.1, ge=0, le=1)
    new_track_thresh: float = Field(0.25, ge=0, le=1)
    track_buffer: int = Field(30, ge=1)
    match_thresh: float = Field(0.8, ge=0, le=1)
    fuse_score: bool = True

    # sessions and sources
    max_sessions: int = Field(1, ge=1)
    frame_queue_size: int = Field(2, ge=1)
    result_queue_size: int = Field(64, ge=1)  # processed frames waiting for the event loop; display-only frames drop
    event_queue_size: int = Field(256, ge=1)  # per SSE client
    source_timeout_s: float = Field(10, gt=0)  # open/read timeout for streams
    stream_reconnect_s: float = Field(30, ge=0)  # keep retrying a lost stream/camera this long; 0 = fail at once
    allowed_source_types: Annotated[list[SourceType], NoDecode] = ["video", "file"]
    source_allowed_dirs: Annotated[list[Path], NoDecode] = [Path("../data/videos")]
    upload_dir: Path = Path("../data/uploads")
    max_upload_mb: int = Field(500, ge=1)
    max_image_mb: int = Field(20, ge=1)
    max_frame_pixels: int = Field(16_777_216, ge=1)  # width x height of any image, video or stream frame (4096x4096)
    allowed_video_ext: CommaList = ["mp4", "avi", "mkv", "mov"]

    # storage
    db_path: Path = Path("../data/backend.sqlite3")
    snapshot_dir: Path = Path("../data/snapshots")
    snapshot_pad: float = Field(0.5, ge=0, le=5)
    save_alert_frames: bool = True  # full frame + its boxes per alert, for the training export
    alert_clips: bool = False  # animated WebP of the seconds around each alert (CPU and disk cost)
    alert_clip_pre_s: float = Field(2.0, ge=0, le=10)
    alert_clip_post_s: float = Field(2.0, ge=0, le=10)
    alert_clip_fps: float = Field(8.0, gt=0, le=30)
    alert_clip_width: int = Field(480, ge=160, le=1920)
    camera_hfov_deg: float = Field(45.0, gt=0, lt=180)  # thermal camera's horizontal field of view, for geolocation
    telemetry_max_gap_s: float = Field(2.0, gt=0)  # no position if the flight log has no sample this close in time
    default_gimbal_pitch_deg: float = Field(-90.0, ge=-90, le=0)  # when telemetry has no pitch: -90 = straight down

    # streaming
    stream_jpeg_quality: int = Field(80, ge=10, le=95)
    stream_max_fps: float = Field(15, ge=1, le=60)
    stream_client_queue: int = Field(2, ge=1)
    sse_heartbeat_s: float = Field(15, gt=0)
    stats_interval_s: float = Field(1, gt=0)

    _split_lists = field_validator(
        "cors_origins", "model_classes", "alert_classes", "allowed_source_types", "source_allowed_dirs",
        "allowed_video_ext", mode="before",
    )(_split)

    @field_validator(
        "model_path", "trt_cache_dir", "trt_lib_dir", "upload_dir", "db_path", "snapshot_dir", "frontend_dir",
        mode="after",
    )
    @classmethod
    def _resolve(cls, p: Path | None) -> Path | None:
        return p if p is None or p.is_absolute() else (BACKEND_DIR / p).resolve()

    @field_validator("source_allowed_dirs", mode="after")
    @classmethod
    def _resolve_all(cls, ps: list[Path]) -> list[Path]:
        return [p if p.is_absolute() else (BACKEND_DIR / p).resolve() for p in ps]

    @field_validator("allowed_video_ext", mode="after")
    @classmethod
    def _ext(cls, v: list[str]) -> list[str]:
        return [e.lower().lstrip(".") for e in v]

    @field_validator("api_prefix")
    @classmethod
    def _prefix(cls, v: str) -> str:
        v = "/" + v.strip("/")
        return "" if v == "/" else v

    @model_validator(mode="after")
    def _check(self) -> Settings:
        if self.alert_n > self.alert_m:
            raise ValueError("ALERT_N must be <= ALERT_M")
        if self.alert_m > self.alert_m_max:
            raise ValueError("ALERT_M must be <= ALERT_M_MAX")
        if self.track_low_thresh > self.track_high_thresh:
            raise ValueError("TRACK_LOW_THRESH must be <= TRACK_HIGH_THRESH")
        if not self.model_classes:
            raise ValueError("MODEL_CLASSES must name at least one class")
        unknown = set(self.alert_classes) - set(self.model_classes)
        if unknown:
            raise ValueError(f"ALERT_CLASSES not in MODEL_CLASSES: {sorted(unknown)}")
        if self.app_env == "production" and not self.api_key.get_secret_value():
            raise ValueError("API_KEY is required when APP_ENV=production")
        return self

    @property
    def auth_enabled(self) -> bool:
        return bool(self.api_key.get_secret_value())

    @property
    def show_docs(self) -> bool:
        return self.docs_enabled if self.docs_enabled is not None else self.app_env == "development"


@lru_cache
def get_settings() -> Settings:
    return Settings()
