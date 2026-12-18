# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""MT5 DataGateway: read-side broker gateway implementation for MetaTrader 5."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import structlog

from cadlag_ce.core.broker_types import (
    BrokerBar,
    BrokerBarQuery,
    BrokerInstrument,
    BrokerPriceSnapshot,
    DataSubscription,
    FeedFacts,
    GatewayCapabilities,
    GatewayHealthStatus,
    InstrumentFilter,
)
from cadlag_ce.core.exceptions import BrokerNotSupportedError
from cadlag_ce.data.mt5.connection import MT5BrokerConnection, RequestPriority
from cadlag_ce.data.mt5.timezone_verify import verify_server_clock
from cadlag_ce.data.mt5.translator import MT5Translator

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

logger = structlog.get_logger(__name__)

# Pause between the two server-time samples of the connect-time timezone check. The bridge
# reports whole seconds (``float(tick.time)``), so it must be at least 1 s for a live tick
# to advance. Tests patch it to 0.
TIMEZONE_RESAMPLE_DELAY_SECONDS: float = 2.0


class MT5DataGateway:
    """DataGateway implementation for the MT5 broker via the mt5-bridge sidecar.

    Implements the DataGateway Protocol. Historical bars and price snapshots
    are supported; streaming is not (raises BrokerNotSupportedError).
    """

    CAPABILITY_KEY: str = "data_gateway"

    def __init__(self, connection: MT5BrokerConnection, server_timezone: str = "UTC") -> None:
        self._conn = connection
        self._shutdown_resource = connection
        self._server_timezone = server_timezone
        self._translator = MT5Translator(server_timezone)

    async def connect(self) -> None:
        """Establish connection to the MT5 bridge and verify server timezone.

        Performs connect-time timezone verification by querying the broker's
        server time (via the MT5 bridge health endpoint's ``server_time``
        field, the epoch of the last tick, which MT5 stamps with the server's
        wall clock). The epoch is sampled twice, ``TIMEZONE_RESAMPLE_DELAY_SECONDS``
        apart, and compared with the current UTC time. A live tick yields the
        observed UTC offset, compared with the configured ``server_timezone``:
        a mismatch beyond 5-minute tolerance triggers a WARNING log. A stale
        tick (market closed, quiet symbol) is logged at INFO as
        ``broker_timezone_unverified`` and never as a mismatch.
        Verification is non-fatal: if the health endpoint is unavailable
        or ``server_time`` is absent, it is silently skipped.
        """
        await self._conn.connect()


        try:
            first = (await self._conn.request("health", priority=RequestPriority.MEDIUM)).get("server_time")
            if first is not None:
                await asyncio.sleep(TIMEZONE_RESAMPLE_DELAY_SECONDS)
                second = (await self._conn.request("health", priority=RequestPriority.MEDIUM)).get("server_time")
                if second is not None:
                    result = verify_server_clock(float(second), float(first), self._server_timezone)
                    if not result.conclusive:
                        logger.info("broker_timezone_unverified", reason=result.reason, message=result.message)
                    elif result.match:
                        logger.info("broker_timezone_verified", message=result.message)
                    else:
                        logger.warning("broker_timezone_mismatch", message=result.message)
        except Exception:
            pass

    async def disconnect(self) -> None:
        """Disconnect from the MT5 bridge."""
        await self._conn.disconnect()

    async def health_check(self) -> GatewayHealthStatus:
        """Check MT5 bridge connectivity and account health."""
        raw = await self._conn.request("health", priority=RequestPriority.MEDIUM)
        return self._translator.translate_health(raw)

    async def get_instruments(self, filter: InstrumentFilter | None = None) -> list[BrokerInstrument]:
        """List available instruments, optionally filtered."""
        group = ""
        if filter is not None and filter.symbols:
            group = ",".join(filter.symbols)
        raws = await self._conn.request("symbols_get", priority=RequestPriority.LOW, group=group)
        return MT5Translator.translate_instruments(raws, filter)

    async def get_instrument(self, instrument_id: str) -> BrokerInstrument:
        """Get metadata for a single instrument by ID (symbol name)."""
        raw = await self._conn.request("symbol_info", priority=RequestPriority.LOW, symbol=instrument_id)
        return MT5Translator.translate_instrument(raw)

    async def get_latest_prices(self, instruments: list[str]) -> list[BrokerPriceSnapshot]:
        """Get latest price snapshots for the given instrument symbols."""
        snapshots: list[BrokerPriceSnapshot] = []
        for symbol in instruments:
            raw = await self._conn.request("symbol_info_tick", priority=RequestPriority.MEDIUM, symbol=symbol)
            snapshots.append(self._translator.translate_price_snapshot(raw))
        return snapshots

    async def get_bars(self, query: BrokerBarQuery) -> list[BrokerBar]:
        """Retrieve historical OHLCV bars for the given query."""
        symbol = query.symbol or query.instrument_id or ""
        timeframe = query.timeframe
        mt5_tf = MT5Translator.timeframe_to_mt5(timeframe)

        if query.start is not None and query.end is not None:
            raws = await self._conn.request(
                "copy_rates_range",
                priority=RequestPriority.LOW,
                symbol=symbol,
                timeframe=mt5_tf,
                start=self._translator.query_bound(query.start),
                end=self._translator.query_bound(query.end),
            )
        else:
            count = query.limit or 100
            raws = await self._conn.request(
                "copy_rates_from_pos",
                priority=RequestPriority.LOW,
                symbol=symbol,
                timeframe=mt5_tf,
                start_pos=0,
                count=count,
            )
        return self._translator.translate_bars(raws, symbol, timeframe)

    async def stream_prices(self, subscription: DataSubscription) -> AsyncIterator[BrokerPriceSnapshot]:
        """Not supported by MT5 gateway. Raises BrokerNotSupportedError."""
        raise BrokerNotSupportedError("streaming_prices", "mt5")

    async def stream_bars(self, subscription: DataSubscription) -> AsyncIterator[BrokerBar]:
        """Not supported by MT5 gateway. Raises BrokerNotSupportedError."""
        raise BrokerNotSupportedError("streaming_bars", "mt5")

    def get_capabilities(self) -> GatewayCapabilities:
        """Return the capabilities advertised by the MT5 gateway."""
        return GatewayCapabilities(
            supports_historical_bars=True,
            supports_price_snapshot=True,
            supports_streaming_prices=False,
            supports_streaming_bars=False,
            supported_source_types=frozenset({"ohlcv"}),
            server_clock=self._translator.clock,
            feed=FeedFacts(bar_anchor="server_clock", volume_basis="tick", adjustment="none"),
        )
