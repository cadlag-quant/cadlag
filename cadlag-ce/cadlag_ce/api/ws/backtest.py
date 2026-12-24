# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Final metrics for a stored backtest result."""

from __future__ import annotations

from uuid import UUID  # noqa: TC003

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import send_json

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/backtest/{run_id}")
async def ws_backtest_progress(websocket: WebSocket, run_id: UUID) -> None:
    try:
        await websocket.accept()
        repository = websocket.app.state.backtest_result_repository
        result = await repository.get_by_run_id(run_id)
        if result is None:
            await websocket.close(code=4040)
            return

        await send_json(
            websocket,
            {
                "progress_pct": 100.0,
                "current_bar": None,
                "metrics_snapshot": {
                    "total_pnl": result.total_pnl,
                    "sharpe_ratio": result.sharpe_ratio,
                    "max_drawdown": result.max_drawdown,
                },
                "status": "COMPLETED",
            },
        )
        await websocket.close(code=1000)
    except WebSocketDisconnect:
        return


__all__ = ["router", "ws_backtest_progress"]
