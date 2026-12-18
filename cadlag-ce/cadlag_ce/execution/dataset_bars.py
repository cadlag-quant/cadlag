# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Read frozen dataset bars for replay, and convert tabular OHLCV rows to bars."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any

import polars as pl

from cadlag_ce.core.domain import OHLCVBar
from cadlag_ce.core.exceptions import InvalidBindingError
from cadlag_ce.core.snapshot_validation import validate_snapshot_bars

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

__all__ = [
    "iter_frame_rows",
    "load_replay_bars",
    "ohlcv_to_snapshot_bars",
    "to_utc_datetime",
    "warmup_bar_count",
]


def ohlcv_to_snapshot_bars(ohlcv_df: Any, symbol: str, interval: str) -> list[OHLCVBar]:
    """Materialize OHLCV rows to immutable bars, in file order, before executor handoff."""
    bars: list[OHLCVBar] = []
    for row in iter_frame_rows(ohlcv_df):
        bars.append(
            OHLCVBar(
                symbol=str(row.get("symbol") or symbol),
                interval=str(row.get("interval") or interval),
                timestamp=to_utc_datetime(row["timestamp"]),
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
            )
        )
    return bars


def iter_frame_rows(frame: Any) -> Iterable[dict[str, Any]]:
    """Yield dictionary rows from a Polars frame, a pandas frame, or a list of dictionaries."""
    iter_rows = getattr(frame, "iter_rows", None)
    if callable(iter_rows):
        yield from iter_rows(named=True)
        return
    to_dict = getattr(frame, "to_dict", None)
    if callable(to_dict):
        records = to_dict("records")
        if isinstance(records, list):
            yield from records
            return
    if isinstance(frame, list):
        for row in frame:
            if isinstance(row, dict):
                yield dict(row)
                continue
            raise TypeError("snapshot frame list rows must be dictionaries")
        return
    raise TypeError("snapshot frame must provide iter_rows(named=True), to_dict('records'), or list[dict]")


def to_utc_datetime(value: Any) -> datetime:
    """Normalize a supported timestamp representation to a UTC Python ``datetime``."""
    to_pydatetime = getattr(value, "to_pydatetime", None)
    if callable(to_pydatetime):
        value = to_pydatetime()
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, date) and not isinstance(value, datetime):
        value = datetime.combine(value, time.min)
    if not isinstance(value, datetime):
        raise TypeError(f"timestamp value {value!r} cannot be converted to datetime")
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def warmup_bar_count(feature_lookback: int, model_configs: Iterable[Mapping[str, Any]]) -> int:
    """Return the bars a run needs before its window: feature lookback plus the largest model window minus one."""
    window_size = max((max(int(config.get("window_size", 1)), 1) for config in model_configs), default=1)
    return max(feature_lookback, 0) + window_size - 1


def load_replay_bars(
    path: Path,
    *,
    symbol: str,
    interval: str,
    start: datetime,
    end: datetime,
    frozen_start: str | date | None,
    frozen_end: str | date | None,
    warmup: int,
    feature_lookback: int,
) -> list[OHLCVBar]:
    """Read a frozen dataset file and return the window's bars plus up to ``warmup`` earlier bars.

    Blocking: async callers run it through ``asyncio.to_thread``.

    Raises:
        InvalidBindingError: When the file cannot be read, its bars fail the bar checks
            or do not match ``symbol`` and ``interval``, the window falls outside the
            frozen date range, or the window holds no bars.
    """
    window_start, window_end = to_utc_datetime(start), to_utc_datetime(end)
    lower, upper = _frozen_bounds(frozen_start, frozen_end)
    if window_start > window_end:
        raise InvalidBindingError("promotion-grade window start_date is after end_date")
    if window_start < lower or window_end >= upper:
        raise InvalidBindingError(
            f"promotion-grade window {window_start.isoformat()} to {window_end.isoformat()} lies outside the "
            f"dataset's frozen range {lower.date().isoformat()} to {(upper - timedelta(days=1)).date().isoformat()}"
        )
    try:
        bars = ohlcv_to_snapshot_bars(pl.read_parquet(path), symbol, interval)
    except (OSError, pl.exceptions.PolarsError, KeyError, TypeError, ValueError) as exc:
        raise InvalidBindingError(f"dataset file {path} cannot be read: {exc}") from exc
    mismatched = next((bar for bar in bars if bar.symbol != symbol or bar.interval != interval), None)
    if mismatched is not None:
        raise InvalidBindingError(
            f"dataset file bar {mismatched.timestamp.isoformat()} is {mismatched.symbol} {mismatched.interval}, "
            f"not {symbol} {interval}"
        )
    try:
        validate_snapshot_bars(bars, feature_lookback)
    except ValueError as exc:
        raise InvalidBindingError(f"dataset file {path} bars are not valid for replay: {exc}") from exc
    timestamps = [bar.timestamp for bar in bars]
    first = bisect_left(timestamps, window_start)
    last = bisect_right(timestamps, window_end) - 1
    if first > last:
        raise InvalidBindingError(
            f"dataset file {path} has no bars from {window_start.isoformat()} to {window_end.isoformat()}"
        )
    return bars[max(0, first - warmup) : last + 1]


def _frozen_bounds(frozen_start: str | date | None, frozen_end: str | date | None) -> tuple[datetime, datetime]:
    if frozen_start is None or frozen_end is None:
        raise InvalidBindingError("bound dataset version has no frozen date range")
    first = date.fromisoformat(str(frozen_start)[:10])
    last = date.fromisoformat(str(frozen_end)[:10])
    return datetime.combine(first, time.min, UTC), datetime.combine(last + timedelta(days=1), time.min, UTC)
