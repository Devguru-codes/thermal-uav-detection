"""Fan-out to viewers. Video: latest frame wins, so a slow viewer skips frames and never slows the pipeline.
Events: one bounded queue per subscriber."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from typing import Any

log = logging.getLogger(__name__)


class FrameBroadcaster:
    def __init__(self, encode: Callable[[Any, dict], bytes], cache_size: int = 8):
        self._encode = encode  # (result, params) -> JPEG bytes; runs in a worker thread
        self._latest: Any = None
        self.version = 0
        self._new = asyncio.Event()
        self.closed = False
        self._cache: OrderedDict[tuple, asyncio.Future] = OrderedDict()
        self._cache_size = cache_size
        self.viewers = 0

    def publish(self, result: Any) -> None:
        self._latest, self.version = result, self.version + 1
        old, self._new = self._new, asyncio.Event()
        old.set()

    def close(self) -> None:
        self.closed = True
        self._new.set()

    async def _jpeg(self, version: int, result: Any, params: dict) -> bytes:
        key = (version, *sorted(params.items()))
        fut = self._cache.get(key)
        if fut is None:  # viewers with the same settings share one encode per frame, even while it runs
            fut = self._cache[key] = asyncio.ensure_future(asyncio.to_thread(self._encode, result, params))
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return await asyncio.shield(fut)

    async def frames(self, params: dict, max_fps: float) -> AsyncIterator[bytes]:
        """JPEG frames as they arrive, at most max_fps; ends when the session ends."""
        seen, interval, next_t = 0, 1.0 / max_fps, 0.0
        self.viewers += 1
        try:
            while True:
                if self.version == seen and not self.closed:
                    await self._new.wait()
                if self.version == seen:  # closed and nothing new
                    return
                wait = next_t - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                seen, result = self.version, self._latest  # the newest frame after the wait
                next_t = time.monotonic() + interval
                yield await self._jpeg(seen, result, params)
        finally:
            self.viewers -= 1


class EventBus:
    def __init__(self, queue_size: int):
        self._subs: set[asyncio.Queue] = set()
        self._size = queue_size
        self._next_id = 0
        self.closed = False

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(self._size)
        if self.closed:
            q.put_nowait(None)
        self._subs.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        self._subs.discard(q)

    @property
    def subscribers(self) -> int:
        return len(self._subs)

    def publish(self, event: str, data: Any) -> None:
        self._next_id += 1
        msg = f"id: {self._next_id}\nevent: {event}\ndata: {json.dumps(data, default=str)}\n\n"
        for q in self._subs:
            if q.full():  # a stalled client loses its oldest event, not the pipeline's time
                q.get_nowait()
                log.warning("event queue full for one subscriber; dropped its oldest event")
            q.put_nowait(msg)

    def close(self) -> None:
        self.closed = True
        for q in self._subs:
            if q.full():
                q.get_nowait()
            q.put_nowait(None)
