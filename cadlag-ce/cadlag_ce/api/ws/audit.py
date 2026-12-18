# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Audit event WebSocket channel."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.routes import ensure_module
from cadlag_ce.api.ws import as_async_iterable, maybe_await, send_json
from cadlag_ce.core.capabilities import require_ws_capability

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/audit")
async def ws_audit_events(websocket: WebSocket) -> None:
    if not await require_ws_capability(websocket, "audit_streaming"):
        return
    await websocket.accept()
    audit = ensure_module(websocket.app.state.registry.audit, "Audit log")
    try:
        stream = await _audit_stream(audit)
        if stream is not None:
            async for event in stream:
                await send_json(websocket, event)
            return
        for event in await _audit_snapshot(audit):
            await send_json(websocket, event)
    except WebSocketDisconnect:
        return


async def _audit_stream(audit: Any) -> Any | None:
    for name in ("stream_events", "stream", "tail"):
        method = getattr(audit, name, None)
        if method is None:
            continue
        stream = as_async_iterable(await maybe_await(method()))
        if stream is not None:
            return stream
    return None


async def _audit_snapshot(audit: Any) -> list[Any]:
    query = getattr(audit, "query", None)
    if query is None:
        return []
    events = await maybe_await(query(limit=100, offset=0))
    return list(events or [])


__all__ = ["router", "ws_audit_events"]
