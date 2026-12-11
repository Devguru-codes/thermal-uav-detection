"""Creates sessions (resolving and opening their source), enforces MAX_SESSIONS, stops all on shutdown."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

from ..config import Settings
from ..errors import ApiError
from ..metrics import Metrics
from ..schemas import SessionCreate
from ..storage.db import Database, new_id
from ..storage.files import safe_join
from .session import Session
from .sources import open_source

log = logging.getLogger(__name__)


class SessionManager:
    def __init__(self, settings: Settings, detector, db: Database, metrics: Metrics):
        self.settings, self.detector, self.db, self.metrics = settings, detector, db, metrics
        self.sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    def active_count(self) -> int:
        return sum(s.active for s in self.sessions.values())

    def get(self, session_id: str) -> Session | None:
        return self.sessions.get(session_id)

    def video_in_use(self, video_id: str) -> bool:
        return any(s.active and s.spec.source.video_id == video_id for s in self.sessions.values())

    async def _target(self, spec: SessionCreate) -> str | int | Path:
        src, s = spec.source, self.settings
        if src.type not in s.allowed_source_types:
            raise ApiError(400, "source_type_disabled", f"Source type '{src.type}' is disabled (ALLOWED_SOURCE_TYPES)")
        if src.type == "video":
            video = await self.db.get_video(src.video_id)
            if video is None:
                raise ApiError(404, "not_found", f"video {src.video_id} not found")
            return Path(video["path"])
        if src.type == "file":
            return safe_join(s.source_allowed_dirs, src.path)
        if src.type == "stream":
            return src.url
        return src.index

    async def create(self, spec: SessionCreate) -> Session:
        async with self._lock:  # count check and start are one step
            if self.active_count() >= self.settings.max_sessions:
                raise ApiError(409, "session_limit", f"Only {self.settings.max_sessions} session(s) may run at a time")
            target = await self._target(spec)
            source = await asyncio.to_thread(open_source, spec.source.type, target, self.settings.source_timeout_s,
                                             self.settings.max_frame_pixels)
            telemetry = await self._telemetry(spec)
            session = Session(new_id("ses"), spec, source, self.detector, self.db, self.settings, self.metrics,
                              on_end=self._ended, telemetry=telemetry)
            try:
                await session.start()
            except BaseException:
                source.close()
                raise
            self.sessions[session.id] = session
            log.info("session %s started on %s (%sx%s @ %.1f fps)", session.id, spec.source.type, *source.size,
                     source.fps)
            return session

    async def _telemetry(self, spec: SessionCreate) -> list[dict]:
        """The flight log attached to an uploaded video (PUT /videos/{id}/telemetry), else none."""
        if spec.source.type != "video":
            return []
        v = await self.db.get_video(spec.source.video_id)
        if not v or not v.get("telemetry") or not Path(v["telemetry"]).is_file():
            return []
        return json.loads(await asyncio.to_thread(Path(v["telemetry"]).read_text, "utf-8"))

    def _ended(self, session: Session) -> None:
        # keep ended sessions briefly so late viewers get the final state, but bound memory
        ended = [k for k, v in self.sessions.items() if not v.active]
        for k in ended[:-16]:
            self.sessions.pop(k, None)

    async def stop(self, session_id: str) -> Session | None:
        s = self.sessions.get(session_id)
        if s:
            await s.stop()
        return s

    async def shutdown(self) -> None:
        await asyncio.gather(*(s.stop() for s in self.sessions.values() if s.active), return_exceptions=True)
