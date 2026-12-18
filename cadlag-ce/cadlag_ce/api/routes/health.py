# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Health check route for Cadlag CE API."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from fastapi import APIRouter, Request, Response

from cadlag_ce import __version__

router = APIRouter()

log = structlog.get_logger("api")

POSTGRES_PROBE_TIMEOUT_SECONDS = 2.0

_HEALTHY = "healthy"
_UNHEALTHY = "unhealthy"


def _postgres_pool(state: Any) -> Any:
    pool = getattr(state, "postgres_pool", None)
    if pool is None:
        pool = getattr(getattr(state, "registry", None), "pool", None)
    return pool


async def _probe_postgresql(pool: Any) -> str:
    if pool is None:
        return _UNHEALTHY
    try:
        async with asyncio.timeout(POSTGRES_PROBE_TIMEOUT_SECONDS):
            async with pool.acquire() as connection:
                await connection.fetchval("SELECT 1")
    except Exception as exc:
        log.warning("api.health.postgresql_unhealthy", error=str(exc) or type(exc).__name__)
        return _UNHEALTHY
    return _HEALTHY


async def _probe_questdb(data_service: Any) -> str:
    writer = getattr(data_service, "questdb", None)
    if writer is None:
        return _UNHEALTHY
    try:
        result = await writer.health_check()
    except Exception as exc:
        log.warning("api.health.questdb_unhealthy", error=str(exc) or type(exc).__name__)
        return _UNHEALTHY
    if not isinstance(result, dict) or result.get("status") != _HEALTHY:
        log.warning("api.health.questdb_unhealthy", result=result)
        return _UNHEALTHY
    return _HEALTHY


@router.get("/health", tags=["health"])
async def health_check(request: Request, response: Response) -> dict[str, Any]:
    """Return platform health, the installed version, and dependency status.

    ``status`` is ``"healthy"`` when every dependency is healthy and
    ``"degraded"`` otherwise. The response is HTTP 200 unless PostgreSQL is
    unreachable, in which case it is HTTP 503.
    """
    state = request.app.state
    postgresql, questdb = await asyncio.gather(
        _probe_postgresql(_postgres_pool(state)),
        _probe_questdb(getattr(state, "data_service", None)),
    )
    if postgresql != _HEALTHY:
        response.status_code = 503
    return {
        "status": _HEALTHY if postgresql == questdb == _HEALTHY else "degraded",
        "version": __version__,
        "dependencies": {"postgresql": postgresql, "questdb": questdb},
    }
