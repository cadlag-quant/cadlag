# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Pipeline progress WebSocket channel."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID  # noqa: TC003

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import is_terminal_status, maybe_await, read_field, send_json, sleep_for_poll

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/pipeline/{run_id}")
async def ws_pipeline_progress(websocket: WebSocket, run_id: UUID) -> None:
    await websocket.accept()
    orchestrator = websocket.app.state.pipeline_orchestrator
    try:
        while True:
            status = await maybe_await(orchestrator.get_status(str(run_id)))
            payload = _pipeline_payload(status)
            await send_json(websocket, payload)
            if is_terminal_status(payload["status"]):
                break
            await sleep_for_poll()
    except WebSocketDisconnect:
        return


def _pipeline_payload(status: Any) -> dict[str, Any]:
    run: Any = read_field(status, "run", {}) or {}
    status_value = read_field(status, "status", read_field(run, "status", "UNKNOWN"))
    current_stage = read_field(status, "current_stage", read_field(status, "stage"))
    stages: Any = read_field(status, "stages", []) or []
    started_at = read_field(run, "started_at")
    elapsed_ms = None
    if started_at is not None:
        end = read_field(run, "completed_at") or datetime.now(UTC)
        elapsed_ms = max(0, (end - started_at) // timedelta(milliseconds=1))
    return {
        "stage": current_stage,
        "current_stage": current_stage,
        "status": status_value,
        "progress": read_field(status, "progress", 0.0),
        "stages": stages,
        "elapsed_ms": elapsed_ms,
    }


__all__ = ["router", "ws_pipeline_progress"]
