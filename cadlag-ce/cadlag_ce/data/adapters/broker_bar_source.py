# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""BrokerBarSource: adapts DataGateway bar polling to the BarSource Protocol."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from cadlag_ce.core.broker_types import BrokerBar, BrokerBarQuery, DataSubscription
from cadlag_ce.core.domain import OHLCVBar
from cadlag_ce.core.exceptions import BrokerNotSupportedError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from datetime import datetime

    from cadlag_ce.data.gateway_registry import GatewayRegistry

logger = logging.getLogger(__name__)


_POLL_SECONDS: dict[str, float] = {
    "M1": 10.0,
    "M5": 30.0,
    "M15": 30.0,
    "M30": 30.0,
    "H1": 60.0,
    "H4": 60.0,
    "D1": 300.0,
    "W1": 600.0,
}

# Bars a poll asks for: the first, the newest completed bar and the one after it; every later one, enough to
# catch up a poll loop that stalled for a while.
_FIRST_POLL_BARS = 2
_POLL_LOOKBACK_BARS = 100



class BrokerBarSource:
    """CE adapter: converts DataGateway bars into OHLCVBar objects.

    Automatically selects streaming or polling based on gateway capabilities.
    """

    CAPABILITY_KEY: str = "bar_source"

    def __init__(self, broker_id: str, gateway_registry: GatewayRegistry) -> None:
        self._broker_id = broker_id
        self._gateway = gateway_registry.get_data(broker_id)
        self._active: dict[str, bool] = {}

    async def subscribe(self, symbol: str, interval: str) -> AsyncIterator[OHLCVBar]:
        """Yield OHLCVBar objects via streaming or polling, based on capability.

        interval is a platform string interval supplied after registry
        integer-minute timeframes have been converted at the execution boundary.
        When the underlying gateway advertises ``supports_streaming_bars=True``,
        consumes ``stream_bars()`` directly for lower latency. Otherwise falls
        back to the existing ``get_bars()`` polling loop.
        """
        self._active[symbol] = True


        caps = self._gateway.get_capabilities()
        if caps.supports_streaming_bars:
            try:
                async for bar in self._stream_bars(symbol, interval):
                    yield bar
                return
            except BrokerNotSupportedError:
                logger.info(
                    "Gateway mis-declared streaming capability for %s; falling back to polling",
                    symbol,
                )

        # Polling fallback
        async for bar in self._poll_bars(symbol, interval):
            yield bar

    async def _stream_bars(self, symbol: str, interval: str) -> AsyncIterator[OHLCVBar]:
        """Consume gateway.stream_bars() and yield converted OHLCVBar objects."""
        subscription = DataSubscription(
            subscription_type="bars",
            instruments=[symbol],
            timeframe=interval,
        )
        async for broker_bar in self._gateway.stream_bars(subscription):  # type: ignore[attr-defined]
            if not self._active.get(symbol, False):
                return
            yield _convert_bar(broker_bar, interval)

    async def _poll_bars(self, symbol: str, interval: str) -> AsyncIterator[OHLCVBar]:
        """Poll gateway.get_bars() at a cadence appropriate for the interval.

        A bar is yielded once a later bar of the series exists, so the newest bar, which may still be forming,
        is never yielded, and a bar that completed between two polls is yielded, in order, by the next poll.
        The first poll yields the newest completed bar.
        """
        poll_interval = _POLL_SECONDS.get(interval, 30.0)
        last_ts: datetime | None = None

        while self._active.get(symbol, False):
            limit = _FIRST_POLL_BARS if last_ts is None else _POLL_LOOKBACK_BARS
            query = BrokerBarQuery(symbol=symbol, timeframe=interval, limit=limit)
            try:
                bars = await self._gateway.get_bars(query)
            except Exception:
                logger.warning("BrokerBarSource poll failed for %s", symbol)
                await asyncio.sleep(poll_interval)
                continue

            ordered = sorted(bars, key=lambda bar: bar.timestamp)
            if last_ts is not None and len(ordered) >= limit and ordered[0].timestamp > last_ts:
                logger.warning(
                    "BrokerBarSource missed bars of %s between %s and %s", symbol, last_ts, ordered[0].timestamp
                )
            for broker_bar in ordered[:-1]:
                if last_ts is not None and broker_bar.timestamp <= last_ts:
                    continue
                last_ts = broker_bar.timestamp
                yield _convert_bar(broker_bar, interval)

            await asyncio.sleep(poll_interval)

    async def unsubscribe(self, symbol: str) -> None:
        """Cancel the subscription for the given symbol. Idempotent."""
        self._active.pop(symbol, None)

    @staticmethod
    def convert_bar(broker_bar: BrokerBar, interval: str = "") -> OHLCVBar:
        """Public static conversion helper for one-off use."""
        return _convert_bar(broker_bar, interval)


def _convert_bar(broker_bar: BrokerBar, interval: str = "") -> OHLCVBar:
    """Map BrokerBar fields to OHLCVBar.

    Passes through: symbol, timestamp, open, high, low, close, volume.
    Drops: instrument_id, timeframe, close_time, provider, raw_payload.
    """
    return OHLCVBar(
        symbol=broker_bar.symbol,
        timestamp=broker_bar.timestamp,
        open=broker_bar.open,
        high=broker_bar.high,
        low=broker_bar.low,
        close=broker_bar.close,
        volume=broker_bar.volume,
        interval=interval or broker_bar.timeframe,
    )
