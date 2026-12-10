"""/health, /ready, /metrics, /model."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from .. import __version__
from ..errors import ApiError
from ..schemas import Health, MetricsOut, ModelInfo, Ready
from ..security import require_api_key

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health)
async def health(request: Request) -> Health:
    return Health(version=__version__, uptime_s=request.app.state.metrics.uptime_s)


@router.get("/ready", response_model=Ready, dependencies=[Depends(require_api_key)],
            responses={503: {"description": "Model not loaded"}})
async def ready(request: Request) -> Ready:
    det = request.app.state.detector
    if det is None:
        raise ApiError(503, "not_ready", "Model is not loaded yet")
    return Ready(ready=True, provider=det.provider_in_use, precision=det.precision, warmup_ms=det.warmup_ms)


@router.get("/metrics", response_model=MetricsOut, dependencies=[Depends(require_api_key)])
async def metrics(request: Request) -> MetricsOut:
    m, state = request.app.state.metrics, request.app.state
    manager = getattr(state, "manager", None)
    det = state.detector
    return MetricsOut(
        uptime_s=m.uptime_s, requests_total=m.requests_total,
        detect={"count": m.detect.count, "latency_ms": m.detect.percentiles()},
        inference_ms=m.inference.percentiles(),
        sessions_active=manager.active_count() if manager else 0,
        frames_processed_total=m.frames_processed_total, frames_dropped_total=m.frames_dropped_total,
        sse_clients=m.sse_clients, mjpeg_clients=m.mjpeg_clients,
        gpu_memory_mb=det.gpu_memory_mb() if det is not None else None,
    )


@router.get("/model", response_model=ModelInfo, dependencies=[Depends(require_api_key)])
async def model(request: Request) -> ModelInfo:
    det, s = request.app.state.detector, request.app.state.settings
    if det is None:
        raise ApiError(503, "not_ready", "Model is not loaded yet")
    return ModelInfo(
        name=s.model_name, file=det.model_path.name, sha256=det.sha256, runtime="onnxruntime",
        provider=det.provider_in_use, precision=det.precision, input_size=det.input_size, classes=det.classes,
        alert_classes=s.alert_classes,
        defaults={"conf_threshold": s.conf_threshold,
                  "alert": {"n": s.alert_n, "m": s.alert_m, "threshold": s.alert_threshold}},
        licence=s.model_licence, tested_limits=s.model_tested_limits,
    )
