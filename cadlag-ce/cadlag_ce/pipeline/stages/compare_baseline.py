# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Baseline comparison stage for validation pipelines."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from cadlag_ce.pipeline.types import StageResult, TradingMetrics, ValidationContext


async def stage_compare_baseline(context: ValidationContext) -> StageResult:
    """Compare the strategy return against a buy-and-hold baseline."""

    if context.ohlcv is None:
        return StageResult(status="FAILED", error="CompareBaseline requires context.ohlcv from LoadDataset")
    if context.trading_metrics is None:
        return StageResult(status="FAILED", error="CompareBaseline requires context.trading_metrics")

    try:
        buy_and_hold_return = _buy_and_hold_return(context.ohlcv)
        strategy_return = _strategy_return(context.trading_metrics)
        context.baseline_comparison = {
            "buy_and_hold_return": buy_and_hold_return,
            "strategy_return": strategy_return,
            "beats_baseline": strategy_return > buy_and_hold_return,
        }
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc))

    return StageResult(status="COMPLETED", output={"baseline_comparison": context.baseline_comparison})


def _buy_and_hold_return(ohlcv: Any) -> float:
    """Return normalized buy-and-hold performance from close prices."""

    close_prices = _close_prices(ohlcv)
    if len(close_prices) < 2:
        raise ValueError("buy-and-hold baseline requires at least two close prices")
    first_close = close_prices[0]
    if first_close == 0.0:
        raise ValueError("buy-and-hold baseline requires a non-zero initial close price")
    return (close_prices[-1] - first_close) / first_close


def _strategy_return(trading_metrics: TradingMetrics) -> float:
    """Return normalized strategy performance from trading metrics."""

    return float(trading_metrics.total_return)


def _close_prices(ohlcv: Any) -> list[float]:
    try:
        close_column = ohlcv["close"]
    except (KeyError, TypeError):
        rows = _rows(ohlcv)
        return [float(row["close"]) for row in rows]

    to_list = getattr(close_column, "to_list", None)
    if callable(to_list):
        values = to_list()
    elif isinstance(close_column, Iterable) and not isinstance(close_column, str | bytes):
        values = list(close_column)
    else:
        raise TypeError("OHLCV close column must be iterable")
    return [float(value) for value in values]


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
