"""Optional API key. Empty API_KEY = auth off."""

from __future__ import annotations

import hmac

from fastapi import Request

from .errors import ApiError


def _check(request: Request, allow_query: bool) -> None:
    settings = request.app.state.settings
    if not settings.auth_enabled:
        return
    given = request.headers.get("x-api-key") or (request.query_params.get("api_key") if allow_query else None)
    if not given or not hmac.compare_digest(given.encode(), settings.api_key.get_secret_value().encode()):
        raise ApiError(401, "unauthorized", "Missing or invalid API key")


async def require_api_key(request: Request) -> None:
    _check(request, allow_query=False)


async def require_api_key_or_query(request: Request) -> None:
    """For <img>/EventSource endpoints, which cannot send headers from a browser."""
    _check(request, allow_query=True)
