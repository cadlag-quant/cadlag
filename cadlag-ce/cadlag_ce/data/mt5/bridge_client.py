# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.



"""Async HTTP client for the MT5 bridge running on the Windows host.

Wraps the bridge REST API, returning plain dicts for all responses.
Used by :class:`~cadlag_ce.data.mt5.connection.MT5BrokerConnection` to execute
all MT5 calls through a priority queue with circuit-breaker protection.

Usage::

    from cadlag_ce.data.mt5.bridge_client import MT5BridgeClient

    client = MT5BridgeClient(
        base_url="http://host.docker.internal:18812",
        api_key="your-key",
    )
    health = await client.health()
    tick = await client.symbol_info_tick("EURUSD")
    await client.close()
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, cast

import httpx

if TYPE_CHECKING:
    from datetime import datetime


class MT5BridgeError(Exception):
    """Raised when the MT5 bridge returns an error response."""

    def __init__(self, message: str, status_code: int = 0, detail: dict[str, Any] | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail or {}


class MT5BridgeConnectionError(MT5BridgeError):
    """Raised when the bridge is unreachable."""


class MT5BridgeTimeoutError(MT5BridgeError):
    """Raised when a bridge request times out."""


class MT5BridgeClient:
    """Async HTTP client for the MT5 bridge running on the Windows host.

    All methods return plain dicts to avoid coupling to mt5_types.py
    dataclasses that are not yet implemented.
    """

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self._base_url = base_url or os.environ.get("MT5_BRIDGE_URL", "http://host.docker.internal:18812")
        self._api_key = api_key or os.environ.get("MT5_BRIDGE_API_KEY", "")
        headers: dict[str, str] = {}
        if self._api_key:
            headers["X-API-Key"] = self._api_key
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout,
        )

    # ── Health / Account / Terminal ──

    async def health(self) -> dict[str, Any]:
        """Check bridge and MT5 connection status (no auth required)."""
        return cast("dict[str, Any]", await self._get("/health"))

    async def account_info(self) -> dict[str, Any]:
        """Current account information."""
        return cast("dict[str, Any]", await self._get("/account"))

    async def terminal_info(self) -> dict[str, Any]:
        """MT5 terminal state."""
        return cast("dict[str, Any]", await self._get("/terminal"))

    # ── Symbol / Tick ──

    async def symbol_info(self, symbol: str) -> dict[str, Any]:
        """Symbol metadata."""
        return cast("dict[str, Any]", await self._get(f"/symbol/{symbol}"))

    async def symbol_info_tick(self, symbol: str) -> dict[str, Any]:
        """Latest tick data (bid, ask, last, volume)."""
        return cast("dict[str, Any]", await self._get(f"/tick/{symbol}"))

    async def symbols_get(self, group: str = "") -> list[dict[str, Any]]:
        """List available symbols."""
        return cast("list[dict[str, Any]]", await self._get("/symbols", params={"group": group}))

    # ── Rates ──

    async def copy_rates_from_pos(
        self, symbol: str, timeframe: int, start_pos: int, count: int
    ) -> list[dict[str, Any]]:
        """OHLCV bars by position and count."""
        resp = cast(
            "dict[str, Any]",
            await self._get(
                f"/rates/{symbol}",
                params={
                    "timeframe": timeframe,
                    "start_pos": start_pos,
                    "count": count,
                },
            ),
        )
        return cast("list[dict[str, Any]]", resp.get("bars", []))

    async def copy_rates_range(
        self, symbol: str, timeframe: int, start: datetime, end: datetime
    ) -> list[dict[str, Any]]:
        """OHLCV bars by datetime range."""
        resp = cast(
            "dict[str, Any]",
            await self._get(
                f"/rates-range/{symbol}",
                params={
                    "timeframe": timeframe,
                    "start": start.isoformat(),
                    "end": end.isoformat(),
                },
            ),
        )
        return cast("list[dict[str, Any]]", resp.get("bars", []))

    # ── Order Execution ──

    async def order_check(self, request: dict[str, Any]) -> dict[str, Any]:
        """Pre-flight order margin check."""
        return cast("dict[str, Any]", await self._post("/order/check", json=request))

    async def order_send(self, request: dict[str, Any]) -> dict[str, Any]:
        """Submit a trade order."""
        return cast("dict[str, Any]", await self._post("/order/send", json=request))

    # ── Positions / Orders / History ──

    async def positions_get(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Open positions."""
        params = {"symbol": symbol} if symbol else {}
        return cast("list[dict[str, Any]]", await self._get("/positions", params=params))

    async def orders_get(self, symbol: str | None = None) -> list[dict[str, Any]]:
        """Pending orders."""
        params = {"symbol": symbol} if symbol else {}
        return cast("list[dict[str, Any]]", await self._get("/orders", params=params))

    async def history_orders_get(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        """Historical orders within a date range."""
        return cast(
            "list[dict[str, Any]]",
            await self._get(
                "/history/orders",
                params={"start": start.isoformat(), "end": end.isoformat()},
            ),
        )

    async def history_deals_get(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        """Historical deals within a date range."""
        return cast(
            "list[dict[str, Any]]",
            await self._get(
                "/history/deals",
                params={"start": start.isoformat(), "end": end.isoformat()},
            ),
        )

    # ── Lifecycle ──

    async def close(self) -> None:
        """Close the underlying HTTP client."""
        await self._client.aclose()

    # ── Internal ──

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        try:
            resp = await self._client.get(path, params=params)
        except httpx.ConnectError as e:
            raise MT5BridgeConnectionError(f"Cannot connect to MT5 bridge at {self._base_url}: {e}") from e
        except httpx.TimeoutException as e:
            raise MT5BridgeTimeoutError(f"MT5 bridge request timed out: {e}") from e
        except httpx.RequestError as e:
            raise MT5BridgeConnectionError(f"MT5 bridge exchange failed: {e!r}") from e
        return self._handle_response(resp)

    async def _post(self, path: str, json: dict[str, Any]) -> Any:
        try:
            resp = await self._client.post(path, json=json)
        except httpx.ConnectError as e:
            raise MT5BridgeConnectionError(f"Cannot connect to MT5 bridge at {self._base_url}: {e}") from e
        except httpx.TimeoutException as e:
            raise MT5BridgeTimeoutError(f"MT5 bridge request timed out: {e}") from e
        except httpx.RequestError as e:
            raise MT5BridgeConnectionError(f"MT5 bridge exchange failed: {e!r}") from e
        return self._handle_response(resp)

    @staticmethod
    def _handle_response(resp: httpx.Response) -> Any:
        if resp.status_code == 401:
            raise MT5BridgeError("Invalid or missing API key", status_code=401)
        failed = resp.status_code >= 400
        has_json = not failed or resp.headers.get("content-type", "").startswith("application/json")
        try:
            body = resp.json() if has_json else {}
        except ValueError as e:
            raise MT5BridgeError(
                f"MT5 bridge reply is not JSON (HTTP {resp.status_code})", status_code=resp.status_code
            ) from e
        if failed:
            raise MT5BridgeError(
                f"MT5 bridge error (HTTP {resp.status_code})",
                status_code=resp.status_code,
                detail=body,
            )
        return body
