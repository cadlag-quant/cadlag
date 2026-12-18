# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Data status WebSocket channel."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, WebSocket
from starlette.websockets import WebSocketDisconnect

from cadlag_ce.api.ws import as_async_iterable, is_terminal_status, maybe_await, read_field, send_json, utc_now_payload

router = APIRouter(tags=["WebSockets"])


@router.websocket("/ws/data")
async def ws_data_status(websocket: WebSocket) -> None:
    await websocket.accept()
    service = getattr(websocket.app.state, "market_data_service", None) or getattr(
        websocket.app.state, "data_service", None
    )
    try:
        stream = await _status_stream(service)
        if stream is not None:
            async for update in stream:
                payload = _status_payload(update)
                await send_json(websocket, payload)
                if is_terminal_status(read_field(update, "status")):
                    break
            return
        for payload in await _status_snapshots(service):
            await send_json(websocket, payload)
    except WebSocketDisconnect:
        return


async def _status_stream(service: Any) -> Any | None:
    if service is None:
        return None
    for name in ("status_updates", "stream_status", "stream_data_status"):
        method = getattr(service, name, None)
        if method is None:
            continue
        result = await maybe_await(method())
        stream = as_async_iterable(result)
        if stream is not None:
            return stream
    return None


async def _status_snapshots(service: Any) -> list[dict[str, Any]]:
    if service is None:
        return [_empty_status(source="unavailable")]
    status = getattr(service, "status", None)
    if status is not None:
        return [_status_payload(await maybe_await(status()))]
    catalog = getattr(service, "catalog", None)
    if catalog is None:
        return [_empty_status(source="data_service")]
    return await _catalog_status_snapshots(catalog)


async def _catalog_status_snapshots(catalog: Any) -> list[dict[str, Any]]:
    list_symbols = getattr(catalog, "list_symbols", None)
    if list_symbols is None:
        return [_empty_status(source="catalog")]
    symbols = await maybe_await(list_symbols())
    symbol_names = [str(symbol) for symbol in symbols or []]
    if not symbol_names:
        return [_empty_status(source="catalog")]

    payloads: list[dict[str, Any]] = []
    for symbol in symbol_names:
        payloads.append(await _catalog_symbol_status(catalog, symbol))
    return payloads


async def _catalog_symbol_status(catalog: Any, symbol: str) -> dict[str, Any]:
    rows_ingested = 0
    list_intervals = getattr(catalog, "list_intervals", None)
    get_row_count = getattr(catalog, "get_row_count", None)
    if list_intervals is not None and get_row_count is not None:
        intervals = await maybe_await(list_intervals(symbol))
        for interval in intervals or []:
            rows_ingested += _int_field(await maybe_await(get_row_count(symbol, interval)))
    return {
        "source": "catalog",
        "symbol": symbol,
        "rows_ingested": rows_ingested,
        "timestamp": utc_now_payload(),
    }


def _status_payload(update: Any) -> dict[str, Any]:
    return {
        "source": _text_field(
            read_field(update, "source", read_field(update, "source_id", read_field(update, "provider", "unknown"))),
            default="unknown",
        ),
        "symbol": _text_field(read_field(update, "symbol", ""), default=""),
        "rows_ingested": _int_field(read_field(update, "rows_ingested", read_field(update, "row_count", 0))),
        "timestamp": read_field(update, "timestamp", None) or utc_now_payload(),
    }


def _empty_status(*, source: str) -> dict[str, Any]:
    return {
        "source": source,
        "symbol": "",
        "rows_ingested": 0,
        "timestamp": utc_now_payload(),
    }


def _text_field(value: Any, *, default: str) -> str:
    if value is None or value == "":
        return default
    return str(value)


def _int_field(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


__all__ = ["router", "ws_data_status"]
