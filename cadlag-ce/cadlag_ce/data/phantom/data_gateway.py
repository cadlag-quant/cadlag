# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Phantom DataGateway: in-process streaming synthetic broker for testing."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from cadlag_ce.core.broker_types import (
    PROFIT_MODEL_LINEAR,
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
from cadlag_ce.core.exceptions import BrokerError, BrokerNotSupportedError
from cadlag_ce.data.phantom.sessions import SessionCalendar, floor_to_bar_open
from cadlag_ce.data.phantom.synthesis import GBMJumpDiffusionGenerator

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from cadlag_ce.data.phantom.clock import PhantomClock
    from cadlag_ce.data.phantom.config import (
        PhantomBrokerConfig,
        PhantomInstrumentConfig,
    )


# ---------------------------------------------------------------------------
# Timeframe helpers
# ---------------------------------------------------------------------------

_TIMEFRAME_SECONDS: dict[str, int] = {
    "M1": 60,
    "M5": 300,
    "M15": 900,
    "M30": 1800,
    "H1": 3600,
    "H4": 14400,
    "D1": 86400,
    "W1": 604800,
}


def _timeframe_to_seconds(timeframe: str) -> int:
    """Convert a canonical timeframe string to seconds."""
    return _TIMEFRAME_SECONDS.get(timeframe, 300)


# ---------------------------------------------------------------------------
# PhantomDataGateway
# ---------------------------------------------------------------------------


class PhantomDataGateway:
    """DataGateway implementation backed by GBM+jump-diffusion synthesis.

    Generates OHLCV bars entirely in-process with no external dependencies.
    Supports both historical bar retrieval and asynchronous bar streaming,
    with session-aware timestamp generation.
    """

    CAPABILITY_KEY: str = "data_gateway"

    def __init__(self, config: PhantomBrokerConfig, clock: PhantomClock) -> None:
        self._config = config
        self._clock = clock
        self._connected: bool = False


        self._instruments: dict[str, PhantomInstrumentConfig] = {}
        self._broker_instruments: dict[str, BrokerInstrument] = {}
        self._generators: dict[str, GBMJumpDiffusionGenerator] = {}
        self._calendars: dict[str, SessionCalendar] = {}

        for inst in config.get_instrument_configs():
            self._instruments[inst.symbol] = inst
            self._broker_instruments[inst.symbol] = BrokerInstrument(
                instrument_id=inst.symbol,
                symbol=inst.symbol,
                asset_class=inst.asset_class,
                venue="PHANTOM",
                currency=config.currency,
                status="active",
                price_increment=inst.price_increment,
                lot_size=inst.lot_size,
                profit_model=PROFIT_MODEL_LINEAR,
            )
            self._generators[inst.symbol] = GBMJumpDiffusionGenerator(inst, config.seed)
            self._calendars[inst.symbol] = SessionCalendar(inst.session, inst.session.timezone)

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Mark the gateway as connected (in-process, no-op)."""
        self._connected = True

    async def disconnect(self) -> None:
        """Mark the gateway as disconnected."""
        self._connected = False

    async def health_check(self) -> GatewayHealthStatus:
        """Always healthy — in-process gateway has no external dependencies."""
        return GatewayHealthStatus(
            connected=True,
            trade_allowed=True,
            last_check=datetime.now(UTC),
            latency_ms=0.0,
        )

    # ------------------------------------------------------------------
    # Instruments
    # ------------------------------------------------------------------

    async def get_instruments(self, filter: InstrumentFilter | None = None) -> list[BrokerInstrument]:
        """Return configured phantom instruments, optionally filtered."""
        results = list(self._broker_instruments.values())
        if filter is None:
            return results
        if filter.symbols:
            results = [i for i in results if i.symbol in filter.symbols]
        if filter.asset_classes:
            results = [i for i in results if i.asset_class in filter.asset_classes]
        if filter.status:
            results = [i for i in results if i.status == filter.status]
        if filter.limit is not None:
            results = results[: filter.limit]
        return results

    async def get_instrument(self, instrument_id: str) -> BrokerInstrument:
        """Return the instrument matching instrument_id, or raise BrokerError."""
        if instrument_id not in self._broker_instruments:
            raise BrokerError(f"Unknown phantom instrument: {instrument_id}")
        return self._broker_instruments[instrument_id]

    # ------------------------------------------------------------------
    # Prices
    # ------------------------------------------------------------------

    async def get_latest_prices(self, instruments: list[str]) -> list[BrokerPriceSnapshot]:
        """Synthesize a single-bar price snapshot for each requested symbol."""
        now = datetime.now(UTC)
        snapshots: list[BrokerPriceSnapshot] = []
        for symbol in instruments:
            gen = self._generators.get(symbol)
            inst = self._instruments.get(symbol)
            if gen is None or inst is None:
                continue
            _o, _h, _l, close, volume = gen.generate_bar(inst.start_price, bar_index=0, interval_seconds=60)
            spread = inst.price_increment * 2
            snapshots.append(
                BrokerPriceSnapshot(
                    instrument_id=symbol,
                    symbol=symbol,
                    timestamp=now,
                    bid=close - spread / 2,
                    ask=close + spread / 2,
                    last=close,
                    mid=close,
                    volume=volume,
                    provider="phantom",
                )
            )
        return snapshots

    # ------------------------------------------------------------------
    # Historical bars
    # ------------------------------------------------------------------

    async def get_bars(self, query: BrokerBarQuery) -> list[BrokerBar]:
        """Synthesize historical bars for the given query.

        Walks backward from ``query.end`` (or now) through the session
        calendar, generating deterministic bars via the GBM engine.

        When ``query.start`` is provided without ``query.limit``, the full
        ``[start, end]`` range is synthesized rather than silently truncating
        the result set to the default 100 bars.
        """
        symbol = query.symbol or query.instrument_id or ""
        if symbol not in self._generators:
            raise BrokerError(f"Unknown phantom instrument: {symbol}")

        gen = self._generators[symbol]
        inst = self._instruments[symbol]
        calendar = self._calendars[symbol]
        timeframe = query.timeframe
        interval = _timeframe_to_seconds(timeframe)

        # Determine the end timestamp
        end = query.end or datetime.now(UTC)
        if end.tzinfo is None:
            end = end.replace(tzinfo=UTC)

        start: datetime | None = None
        if query.start is not None:
            start = query.start
            if start.tzinfo is None:
                start = start.replace(tzinfo=UTC)

        # Walk backward: compute bar timestamps, then reverse.
        # Use prev_bar_timestamp so session-closed periods are skipped and
        # bars are never emitted with timestamps outside the trading session.
        timestamps: list[datetime] = []
        # Floor 'end' to the bar that contains it so every bar opens on a boundary, then let the calendar
        # retreat to the most recent valid session timestamp.
        ts = calendar.prev_bar_timestamp(floor_to_bar_open(end, interval) + timedelta(seconds=interval), interval)

        if start is not None and query.limit is None:
            while ts >= start:
                timestamps.append(ts)
                ts = calendar.prev_bar_timestamp(ts, interval)
        else:
            count = query.limit or 100
            for _ in range(count):
                timestamps.append(ts)
                ts = calendar.prev_bar_timestamp(ts, interval)

        timestamps.reverse()

        # Filter by start if provided
        if start is not None:
            timestamps = [t for t in timestamps if t >= start]

        # Generate bars in forward order
        bars: list[BrokerBar] = []
        prev_close = inst.start_price
        for idx, bar_ts in enumerate(timestamps):
            op, hi, lo, cl, vol = gen.generate_bar(prev_close, idx, interval)
            bars.append(
                BrokerBar(
                    instrument_id=symbol,
                    symbol=symbol,
                    timeframe=timeframe,
                    open=op,
                    high=hi,
                    low=lo,
                    close=cl,
                    volume=vol,
                    timestamp=bar_ts,
                    provider="phantom",
                )
            )
            prev_close = cl

        return bars

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    async def stream_bars(self, subscription: DataSubscription) -> AsyncIterator[BrokerBar]:
        """Async generator yielding synthesized bars in real-time.

        Publishes each bar on the shared PhantomClock before yielding,
        ensuring the order matcher processes the bar first.
        """
        if not subscription.instruments:
            return

        symbol = subscription.instruments[0]
        if symbol not in self._generators:
            return

        gen = self._generators[symbol]
        inst = self._instruments[symbol]
        calendar = self._calendars[symbol]
        timeframe = subscription.timeframe or "M1"
        interval = _timeframe_to_seconds(timeframe)

        # Determine starting timestamp
        ts = subscription.replay_from or datetime.now(UTC)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        # Floor replay_from to the bar that holds it, then move to the first valid session bar
        # so the initial bar opens on a boundary and is never emitted during a closed period.
        ts = calendar.next_bar_timestamp(floor_to_bar_open(ts, interval) - timedelta(seconds=interval), interval)

        prev_close = inst.start_price
        bar_index = 0

        while True:
            op, hi, lo, cl, vol = gen.generate_bar(prev_close, bar_index, interval)
            bar = BrokerBar(
                instrument_id=symbol,
                symbol=symbol,
                timeframe=timeframe,
                open=op,
                high=hi,
                low=lo,
                close=cl,
                volume=vol,
                timestamp=ts,
                provider="phantom",
            )

            # Publish on clock before yielding — order matcher runs first
            await self._clock.advance(symbol, interval, bar)

            yield bar

            bar_index += 1
            prev_close = cl

            # Advance timestamp through session calendar
            ts = calendar.next_bar_timestamp(ts, interval)

            # Apply replay mode delay
            await self._replay_delay(interval)

    async def _replay_delay(self, interval_seconds: int) -> None:
        """Apply inter-bar delay based on configured replay mode."""
        mode = self._config.replay_mode
        if mode == "as_fast_as_possible":
            # Yield control to the event loop without real delay
            await asyncio.sleep(0)
        elif mode == "accelerated":
            speedup = max(self._config.speedup, 0.001)
            await asyncio.sleep(interval_seconds / speedup)
        elif mode == "realtime":
            await asyncio.sleep(interval_seconds)

    async def stream_prices(self, subscription: DataSubscription) -> AsyncIterator[BrokerPriceSnapshot]:
        """Not supported — Phantom does not synthesize ticks."""
        raise BrokerNotSupportedError("streaming_prices", "phantom")

    # ------------------------------------------------------------------
    # Capabilities
    # ------------------------------------------------------------------

    def get_capabilities(self) -> GatewayCapabilities:
        """Return Phantom gateway capabilities."""
        return GatewayCapabilities(
            supports_historical_bars=True,
            supports_price_snapshot=True,
            supports_streaming_prices=False,
            supports_streaming_bars=True,
            supported_source_types=frozenset({"ohlcv"}),
            feed=FeedFacts(bar_anchor="utc", volume_basis="synthetic", adjustment="none"),
        )
