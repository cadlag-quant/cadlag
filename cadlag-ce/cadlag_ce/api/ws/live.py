# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Live metrics WebSocket channel."""

from __future__ import annotations

from typing import Any
from uuid import UUID  # noqa: TC003

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import as_async_iterable, maybe_await, read_field, send_json, sleep_for_poll, utc_now_payload
from cadlag_ce.core.capabilities import require_ws_capability

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/live/{session_id}")
async def ws_live_metrics(websocket: WebSocket, session_id: UUID) -> None:
    if not await require_ws_capability(websocket, "live_real_time_metrics"):
        return
    await websocket.accept()
    manager = websocket.app.state.live_runtime_manager
    try:
        async for update in _live_updates(manager, session_id):
            await send_json(websocket, await _live_payload(manager, session_id, update))
    except WebSocketDisconnect:
        return


async def _live_updates(manager: Any, session_id: UUID) -> Any:
    stream_method = getattr(manager, "stream_live_metrics", None)
    if stream_method is not None:
        stream = as_async_iterable(await maybe_await(stream_method(session_id)))
        if stream is not None:
            async for update in stream:
                yield update
            return
    runtime = await _session_runtime(manager, session_id)
    if runtime is not None:
        stream = as_async_iterable(await maybe_await(runtime.stream_chain_metrics(session_id)))
        if stream is not None:
            async for update in stream:
                yield update
            return
    while True:
        yield await maybe_await(manager.get_session_metrics(session_id))
        await sleep_for_poll()


async def _session_runtime(manager: Any, session_id: UUID) -> Any | None:
    for name in ("get_session_runtime", "get_deployment_for_session"):
        method = getattr(manager, name, None)
        if method is not None:
            runtime = await maybe_await(method(session_id))
            if hasattr(runtime, "stream_chain_metrics"):
                return runtime
    private_lookup = getattr(manager, "_pro_deployment_for_session", None)
    if private_lookup is not None:
        runtime = private_lookup(session_id)
        if runtime is not None:
            return runtime
    return None


async def _live_payload(manager: Any, session_id: UUID, update: Any) -> dict[str, Any]:
    payload = update if isinstance(update, dict) else dict(vars(update))
    positions = read_field(payload, "positions", None)
    if positions is None:
        get_positions = getattr(manager, "get_session_positions", None)
        positions = await maybe_await(get_positions(session_id)) if get_positions is not None else []
    pnl = read_field(payload, "pnl", read_field(payload, "unrealized_pnl", 0.0))
    return {
        **payload,
        "pnl": pnl,
        "positions": positions,
        "timestamp": read_field(payload, "timestamp", utc_now_payload()),
    }


__all__ = ["router", "ws_live_metrics"]
