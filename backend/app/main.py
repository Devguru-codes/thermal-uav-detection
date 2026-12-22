"""App factory and lifespan. Run: uvicorn app.main:app (from backend/), or python -m app."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__, errors
from .api import alerts, detect, sessions, system, videos
from .config import Settings, get_settings
from .logs import RequestContextMiddleware, setup_logging
from .metrics import Metrics
from .pipeline.manager import SessionManager
from .storage.db import Database
from .storage.files import BodyLimit

log = logging.getLogger(__name__)


def _load_detector(settings: Settings):
    from .inference.engine import Detector  # imported here so tests with a fake detector skip ONNX Runtime

    det = Detector.from_settings(settings)
    det.warmup(settings.warmup_runs)
    return det


def create_app(settings: Settings | None = None, detector=None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_json)
    metrics = Metrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.detector is None:
            app.state.detector = await asyncio.to_thread(_load_detector, settings)
        if hasattr(app.state.detector, "metrics"):
            app.state.detector.metrics = metrics
        app.state.db = Database(settings.db_path)
        await app.state.db.connect()
        app.state.manager = SessionManager(settings, app.state.detector, app.state.db, metrics)
        log.info("ready: model=%s provider=%s precision=%s", settings.model_name,
                 app.state.detector.provider_in_use, app.state.detector.precision)
        try:
            yield
        finally:
            log.info("shutting down: stopping %d session(s)", app.state.manager.active_count())
            await app.state.manager.shutdown()
            await app.state.db.close()

    app = FastAPI(
        title="Thermal UAV detection backend", version=__version__, lifespan=lifespan,
        docs_url="/docs" if settings.show_docs else None, redoc_url=None,
        openapi_url="/openapi.json" if settings.show_docs else None,
        description="Detects, tracks and alerts on people in thermal drone video. Reference: docs/backend.md.",
    )
    app.state.settings, app.state.metrics, app.state.detector = settings, metrics, detector

    errors.install(app)
    for r in (system.router, detect.router, videos.router, sessions.router, alerts.router):
        app.include_router(r, prefix=settings.api_prefix)

    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                           allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
                           allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
                           expose_headers=["X-Request-ID"])
    slack = 1 << 20  # multipart headers and boundaries around the file
    small = (settings.max_image_mb << 20) + slack
    app.add_middleware(BodyLimit, limits={settings.api_prefix + "/videos": (settings.max_upload_mb << 20) + slack,
                                          settings.api_prefix + "/detect": small, "/telemetry": small})
    app.add_middleware(RequestContextMiddleware, on_request=metrics.count_request)

    @app.api_route(settings.api_prefix + "/{path:path}", methods=["GET", "POST", "PATCH", "PUT", "DELETE"],
                   include_in_schema=False)
    async def _api_not_found(path: str):  # unknown API paths get the JSON error, not the frontend's 404
        raise errors.ApiError(404, "not_found", f"No endpoint {settings.api_prefix}/{path}")

    if settings.frontend_enabled and settings.frontend_dir.is_dir():
        app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
    return app


def __getattr__(name: str):  # `uvicorn app.main:app` builds the app on first access, not at import
    if name == "app":
        return create_app()
    raise AttributeError(name)
