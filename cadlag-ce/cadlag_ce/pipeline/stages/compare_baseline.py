# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Baseline comparison stage for validation pipelines."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from cadlag_ce.execution.dataset_bars import to_utc_datetime
from cadlag_ce.pipeline.types import StageResult, TradingMetrics, ValidationContext


async def stage_compare_baseline(context: ValidationContext) -> StageResult:
    """Compare the strategy return against a buy-and-hold baseline."""

    if context.ohlcv is None:
        return StageResult(status="FAILED", error="CompareBaseline requires context.ohlcv from LoadDataset")
    if context.trading_metrics is None:
        return StageResult(status="FAILED", error="CompareBaseline requires context.trading_metrics")

    try:
        buy_and_hold_return = _buy_and_hold_return(context.ohlcv, context.start_date, context.end_date)
        strategy_return = _strategy_return(context.trading_metrics)
        context.baseline_comparison = {
            "buy_and_hold_return": buy_and_hold_return,
            "strategy_return": strategy_return,
            "beats_baseline": strategy_return > buy_and_hold_return,
        }
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc))

    return StageResult(status="COMPLETED", output={"baseline_comparison": context.baseline_comparison})


def _buy_and_hold_return(ohlcv: Any, start_date: str | None = None, end_date: str | None = None) -> float:
    """Return normalized buy-and-hold performance from the close prices of the period, or of every bar without one."""

    close_prices = [float(value) for value in _column(ohlcv, "close")]
    if start_date is not None and end_date is not None:
        # The replayed bars can start before the period, with the ones its first features need.
        first, last = to_utc_datetime(start_date), to_utc_datetime(end_date)
        timestamps = _column(ohlcv, "timestamp")
        close_prices = [
            close for at, close in zip(timestamps, close_prices, strict=True) if first <= to_utc_datetime(at) <= last
        ]
    if len(close_prices) < 2:
        raise ValueError("buy-and-hold baseline requires at least two close prices")
    first_close = close_prices[0]
    if first_close == 0.0:
        raise ValueError("buy-and-hold baseline requires a non-zero initial close price")
    return (close_prices[-1] - first_close) / first_close


def _strategy_return(trading_metrics: TradingMetrics) -> float:
    """Return normalized strategy performance from trading metrics."""

    return float(trading_metrics.total_return)


def _column(ohlcv: Any, name: str) -> list[Any]:
    try:
        column = ohlcv[name]
    except (KeyError, TypeError):
        return [row[name] for row in _rows(ohlcv)]

    to_list = getattr(column, "to_list", None)
    if callable(to_list):
        return list(to_list())
    if isinstance(column, Iterable) and not isinstance(column, str | bytes):
        return list(column)
    raise TypeError(f"OHLCV {name} column must be iterable")


def _rows(ohlcv: Any) -> list[dict[str, Any]]:
    iter_rows = getattr(ohlcv, "iter_rows", None)
    if callable(iter_rows):
        return list(iter_rows(named=True))
    to_dict = getattr(ohlcv, "to_dict", None)
    if callable(to_dict):
        records = to_dict("records")
        if isinstance(records, list):
            return [dict(row) for row in records]
    if isinstance(ohlcv, list):
        return [dict(row) for row in ohlcv]
    raise TypeError("OHLCV data must provide a close column or iterable row dictionaries")
