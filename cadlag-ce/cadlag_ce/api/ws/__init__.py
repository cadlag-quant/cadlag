# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""WebSocket route helpers for Cadlag CE."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, is_dataclass
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING, Any, Final, TypeVar, cast
from uuid import UUID

if TYPE_CHECKING:
    from collections.abc import AsyncIterable

    from fastapi import WebSocket

POLL_INTERVAL_SECONDS: Final[float] = 0.05
TERMINAL_STATUSES: Final[frozenset[str]] = frozenset(
    {"COMPLETED", "FAILED", "CANCELLED", "CANCELED", "STOPPED", "ERROR", "SUCCEEDED"}
)

_T = TypeVar("_T")


async def maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


async def sleep_for_poll() -> None:
    await asyncio.sleep(POLL_INTERVAL_SECONDS)


def is_terminal_status(status: Any) -> bool:
    return str(status).upper() in TERMINAL_STATUSES


def read_field(source: Any, name: str, default: _T | None = None) -> Any | _T | None:
    if isinstance(source, dict):
        return source.get(name, default)
    try:
        return source[name]
    except (KeyError, IndexError, TypeError):
        pass
    return getattr(source, name, default)


def json_ready(value: Any) -> Any:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [json_ready(item) for item in value]
    if hasattr(value, "model_dump"):
        return json_ready(value.model_dump(mode="python"))
    if is_dataclass(value) and not isinstance(value, type):
        return json_ready(asdict(value))
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return json_ready(vars(value))
    return value


async def send_json(websocket: WebSocket, payload: Any) -> None:
    await websocket.send_json(json_ready(payload))


def utc_now_payload() -> str:
    return datetime.now(UTC).isoformat()


def as_async_iterable(value: Any) -> AsyncIterable[Any] | None:
    if hasattr(value, "__aiter__"):
        return cast("AsyncIterable[Any]", value)
    return None


__all__ = [
    "POLL_INTERVAL_SECONDS",
    "TERMINAL_STATUSES",
    "as_async_iterable",
    "is_terminal_status",
    "json_ready",
    "maybe_await",
    "read_field",
    "send_json",
    "sleep_for_poll",
    "utc_now_payload",
]
