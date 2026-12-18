# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Deployment metrics WebSocket channel."""

from __future__ import annotations

from typing import Any
from uuid import UUID  # noqa: TC003

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import as_async_iterable, maybe_await, read_field, send_json, sleep_for_poll, utc_now_payload
from cadlag_ce.core.capabilities import require_ws_capability

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/deployment/{deployment_id}")
async def ws_deployment_metrics(websocket: WebSocket, deployment_id: UUID) -> None:
    if not await require_ws_capability(websocket, "live_multi_chain"):
        return
    await websocket.accept()
    manager = websocket.app.state.live_runtime_manager
    try:
        async for update in _deployment_updates(manager, deployment_id):
            await send_json(websocket, _deployment_payload(update))
    except WebSocketDisconnect:
        return


async def _deployment_updates(manager: Any, deployment_id: UUID) -> Any:
    stream_method = getattr(manager, "stream_deployment_metrics", None)
    if stream_method is not None:
        stream = as_async_iterable(await maybe_await(stream_method(deployment_id)))
        if stream is not None:
            async for update in stream:
                yield update
            return
    runtime = await _deployment_runtime(manager, deployment_id)
    stream = as_async_iterable(await maybe_await(runtime.stream_aggregate_metrics()))
    if stream is not None:
        async for update in stream:
            yield update
        return
    while True:
        metrics = getattr(runtime, "aggregate_metrics", None)
        if metrics is None:
            raise KeyError(f"deployment metrics stream not found: {deployment_id}")
        yield await maybe_await(metrics())
        await sleep_for_poll()


async def _deployment_runtime(manager: Any, deployment_id: UUID) -> Any:
    for name in ("get_deployment_runtime", "get_live_deployment"):
        method = getattr(manager, name, None)
        if method is not None:
            runtime = await maybe_await(method(deployment_id))
            if hasattr(runtime, "stream_aggregate_metrics"):
                return runtime
    runtimes = getattr(manager, "_pro_deployments", None)
    if isinstance(runtimes, dict):
        runtime = runtimes.get(deployment_id) or runtimes.get(str(deployment_id))
        if runtime is not None:
            return runtime
    deployment = await maybe_await(manager.get_deployment(deployment_id))
    if hasattr(deployment, "stream_aggregate_metrics"):
        return deployment
    raise KeyError(f"deployment metrics stream not found: {deployment_id}")


def _deployment_payload(update: Any) -> dict[str, Any]:
    payload = update if isinstance(update, dict) else dict(vars(update))
    equity = read_field(payload, "equity", read_field(payload, "total_equity", 0.0))
    pnl = read_field(payload, "pnl", read_field(payload, "total_pnl", read_field(payload, "realized_pnl", 0.0)))
    return {
        **payload,
        "equity": equity,
        "pnl": pnl,
        "chains": read_field(payload, "chains", read_field(payload, "chain_metrics", [])) or [],
        "timestamp": read_field(payload, "timestamp", utc_now_payload()),
    }


__all__ = ["router", "ws_deployment_metrics"]
