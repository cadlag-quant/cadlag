# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Backtest progress WebSocket channel."""

from __future__ import annotations

from typing import Any
from uuid import UUID  # noqa: TC003

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import as_async_iterable, is_terminal_status, maybe_await, read_field, send_json, sleep_for_poll

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/backtest/{run_id}")
async def ws_backtest_progress(websocket: WebSocket, run_id: UUID) -> None:
    await websocket.accept()
    repository = websocket.app.state.backtest_result_repository
    try:
        stream = await _progress_stream(repository, run_id)
        if stream is not None:
            async for update in stream:
                payload = _progress_payload(update)
                await send_json(websocket, payload)
                if _progress_is_terminal(payload):
                    break
            return
        while True:
            payload = _progress_payload(await _progress_snapshot(repository, run_id))
            await send_json(websocket, payload)
            if _progress_is_terminal(payload):
                break
            await sleep_for_poll()
    except WebSocketDisconnect:
        return


async def _progress_stream(repository: Any, run_id: UUID) -> Any | None:
    for name in ("progress_updates", "stream_progress", "stream_backtest_progress"):
        method = getattr(repository, name, None)
        if method is None:
            continue
        result = await maybe_await(method(run_id))
        stream = as_async_iterable(result)
        if stream is not None:
            return stream
    return None


async def _progress_snapshot(repository: Any, run_id: UUID) -> dict[str, Any]:
    for name in ("get_progress", "progress", "get_backtest_progress"):
        method = getattr(repository, name, None)
        if method is not None:
            return _progress_payload(await maybe_await(method(run_id)))
    get_by_run_id = getattr(repository, "get_by_run_id", None)
    if get_by_run_id is None:
        return {"progress_pct": 0.0, "current_bar": None, "metrics_snapshot": {}, "status": "UNKNOWN"}
    result = await maybe_await(get_by_run_id(run_id))
    if result is None:
        raise KeyError(f"backtest run not found: {run_id}")
    return {
        "progress_pct": 100.0,
        "current_bar": None,
        "metrics_snapshot": {
            "total_pnl": read_field(result, "total_pnl"),
            "sharpe_ratio": read_field(result, "sharpe_ratio"),
            "max_drawdown": read_field(result, "max_drawdown"),
        },
        "status": "COMPLETED",
    }


def _progress_payload(update: Any) -> dict[str, Any]:
    progress = read_field(update, "progress_pct", read_field(update, "progress", 0.0))
    if progress is not None and 0.0 <= float(progress) <= 1.0:
        progress = float(progress) * 100.0
    return {
        "progress_pct": float(progress or 0.0),
        "current_bar": read_field(update, "current_bar", None),
        "metrics_snapshot": read_field(update, "metrics_snapshot", read_field(update, "metrics", {})) or {},
        "status": read_field(update, "status", "RUNNING"),
    }


def _progress_is_terminal(payload: dict[str, Any]) -> bool:
    return is_terminal_status(payload.get("status")) or float(payload.get("progress_pct") or 0.0) >= 100.0


__all__ = ["router", "ws_backtest_progress"]
