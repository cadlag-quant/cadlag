# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Bar source that polls the stored OHLCV for new bars on a configurable timer."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from cadlag_ce.data.query_engine import QueryEngine

from cadlag_ce.core.domain import OHLCVBar
from cadlag_ce.data.questdb_init import SUPPORTED_INTERVALS

logger = logging.getLogger(__name__)


def _ensure_utc(ts: datetime) -> datetime:
    """Return ts as UTC-aware; a naive timestamp is read as UTC."""
    if ts.tzinfo is None:
        return ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


class BasicPollingAdapter:
    """CE BarSource: polls the stored OHLCV for new bars on a configurable timer.

    Implements BarSource Protocol. Reads only through the ``QueryEngine``, so a bar that a replace removed is not
    delivered. Default 30s latency is acceptable for D1/H1 strategies but is a documented limitation vs Pro
    sub-second streaming.
    """

    CAPABILITY_KEY: str = "bar_source"

    def __init__(self, query_engine: QueryEngine, polling_interval_seconds: int = 30) -> None:
        self._query_engine = query_engine
        self.polling_interval_seconds = polling_interval_seconds
        self._active: dict[str, bool] = {}


        self._last_seen: dict[str, datetime] = {}

    async def subscribe(self, symbol: str, interval: str) -> AsyncIterator[OHLCVBar]:
        """Yield OHLCVBar from polling the stored OHLCV. Seeds the watermark on first call.

        interval is a platform string interval supplied after registry
        integer-minute timeframes have been converted at the execution boundary.
        An interval outside the supported set raises ``ValueError`` before anything is read.
        """
        if interval not in SUPPORTED_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Must be one of {SUPPORTED_INTERVALS}")
        self._active[symbol] = True
        seed = await self._seed_last_seen(symbol, interval)
        if not self._active.get(symbol, False):
            return  # unsubscribed while the watermark was read
        self._last_seen[symbol] = seed

        while self._active.get(symbol, False):
            try:
                watermark = self._last_seen.get(symbol)
                if watermark is None:
                    return
                bars = await self._fetch_new_bars(symbol, interval, watermark)
                for bar in bars:
                    current = self._last_seen.get(symbol)
                    if current is None:
                        return
                    if bar.timestamp <= current:
                        continue
                    self._last_seen[symbol] = bar.timestamp
                    yield bar
            except Exception:
                logger.warning(
                    "BasicPollingAdapter fetch failed for %s/%s",
                    symbol,
                    interval,
                    exc_info=True,
                )
            await asyncio.sleep(self.polling_interval_seconds)

    async def unsubscribe(self, symbol: str) -> None:
        """Cancel subscription for the given symbol. Idempotent."""
        self._active.pop(symbol, None)
        self._last_seen.pop(symbol, None)

    async def _seed_last_seen(self, symbol: str, interval: str) -> datetime:
        """Seed the watermark from the latest stored bar; the current UTC time when none is stored or it fails."""
        try:
            latest = await asyncio.to_thread(self._query_engine.latest_timestamp, symbol, interval)
        except Exception:
            logger.warning(
                "BasicPollingAdapter watermark seed failed for %s/%s; using current UTC",
                symbol,
                interval,
                exc_info=True,
            )
            return datetime.now(UTC)
        if latest is None:
            return datetime.now(UTC)
        return _ensure_utc(latest)

    async def _fetch_new_bars(self, symbol: str, interval: str, last_seen: datetime) -> list[OHLCVBar]:
        """Read the bars from ``last_seen`` to now through the QueryEngine, auto-routed."""
        frame = await asyncio.to_thread(
            self._query_engine.query_ohlcv,
            symbol,
            interval,
            last_seen.isoformat(),
            datetime.now(UTC).isoformat(),
            source="auto",
        )
        return [
            OHLCVBar(
                symbol=symbol,
                timestamp=_ensure_utc(row["timestamp"]),
                open=row["open"],
                high=row["high"],
                low=row["low"],
                close=row["close"],
                volume=row["volume"],
                interval=interval,
            )
            for row in frame.iter_rows(named=True)
        ]
