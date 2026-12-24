# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""One snapshot of the lakehouse catalog per connection."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import send_json, utc_now_payload

if TYPE_CHECKING:
    from cadlag_ce.data.lakehouse_catalog import LakehouseCatalog

router = APIRouter(tags=["WebSockets"])


def _catalog_counts(catalog: LakehouseCatalog) -> list[tuple[str, int]]:
    return [
        (symbol, sum(catalog.get_row_count(symbol, interval) for interval in catalog.list_intervals(symbol)))
        for symbol in catalog.list_symbols()
    ]


@router.websocket("/ws/data")
async def ws_data_status(websocket: WebSocket) -> None:
    try:
        await websocket.accept()
        catalog = websocket.app.state.data_service.catalog
        counts = await asyncio.to_thread(_catalog_counts, catalog)
        for symbol, rows in counts or [("", 0)]:
            await send_json(
                websocket,
                {
                    "source": "catalog",
                    "symbol": symbol,
                    "rows_ingested": rows,
                    "timestamp": utc_now_payload(),
                },
            )
        await websocket.close(code=1000)
    except WebSocketDisconnect:
        return


__all__ = ["router", "ws_data_status"]
