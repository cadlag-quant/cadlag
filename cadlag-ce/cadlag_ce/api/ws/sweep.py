# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Parameter sweep progress WebSocket channel."""

from __future__ import annotations

from typing import Any
from uuid import UUID  # noqa: TC003

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import as_async_iterable, maybe_await, read_field, send_json, sleep_for_poll
from cadlag_ce.core.capabilities import require_ws_capability

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/sweep/{run_id}")
async def ws_sweep_progress(websocket: WebSocket, run_id: UUID) -> None:
    if not await require_ws_capability(websocket, "parameter_sweep"):
        return
    await websocket.accept()
    repository = websocket.app.state.backtest_result_repository
    try:
        stream = await _sweep_stream(repository, run_id)
        if stream is not None:
            async for update in stream:
                payload = _sweep_payload(update)
                await send_json(websocket, payload)
                if _sweep_complete(payload):
                    break
            return
        while True:
            payload = _sweep_payload(await _sweep_snapshot(repository, run_id))
            await send_json(websocket, payload)
            if _sweep_complete(payload):
                break
            await sleep_for_poll()
    except WebSocketDisconnect:
        return


async def _sweep_stream(repository: Any, run_id: UUID) -> Any | None:
    for name in ("stream_sweep_progress", "sweep_progress_updates"):
        method = getattr(repository, name, None)
        if method is None:
            continue
        stream = as_async_iterable(await maybe_await(method(run_id)))
        if stream is not None:
            return stream
    return None


async def _sweep_snapshot(repository: Any, run_id: UUID) -> dict[str, Any]:
    summary = await maybe_await(repository.sweep_summary(run_id))
    if summary is None:
        raise KeyError(f"sweep run not found: {run_id}")
    total = int(read_field(summary, "total_combinations", 0) or 0)
    best_metrics: Any = read_field(summary, "best_metrics", {}) or {}
    return {
        "completed": total,
        "total": total,
        "best_params": read_field(summary, "best_params", {}),
        "best_sharpe": read_field(best_metrics, "sharpe_ratio", None),
    }


def _sweep_payload(update: Any) -> dict[str, Any]:
    completed = int(read_field(update, "completed", 0) or 0)
    total = int(read_field(update, "total", read_field(update, "total_combinations", completed)) or completed)
    best_metrics: Any = read_field(update, "best_metrics", {}) or {}
    return {
        "completed": completed,
        "total": total,
        "best_params": read_field(update, "best_params", {}),
        "best_sharpe": read_field(update, "best_sharpe", read_field(best_metrics, "sharpe_ratio", None)),
    }


def _sweep_complete(payload: dict[str, Any]) -> bool:
    total = int(payload.get("total") or 0)
    return total > 0 and int(payload.get("completed") or 0) >= total


__all__ = ["router", "ws_sweep_progress"]
