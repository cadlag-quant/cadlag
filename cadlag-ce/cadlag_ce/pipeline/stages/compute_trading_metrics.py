# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Trading metric extraction stage for validation pipelines."""

from __future__ import annotations

import math
from typing import Any

from cadlag_ce.pipeline.types import StageResult, TradingMetrics, ValidationContext


async def stage_compute_trading_metrics(context: ValidationContext) -> StageResult:
    """Extract trading metrics from the validation backtest result."""

    if context.backtest_result is None:
        return StageResult(status="FAILED", error="ComputeTradingMetrics requires context.backtest_result")
    try:
        context.trading_metrics = _extract_metrics(context.backtest_result)
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc))
    return StageResult(status="COMPLETED", output={"trading_metrics": context.trading_metrics.__dict__})


def _extract_metrics(backtest_result: Any) -> TradingMetrics:
    total_pnl = float(backtest_result.total_pnl)
    initial_cash = float(backtest_result.initial_cash)
    total_return = total_pnl / initial_cash if initial_cash else 0.0
    return TradingMetrics(
        sharpe_ratio=float(backtest_result.sharpe_ratio),
        max_drawdown=float(backtest_result.max_drawdown),
        profit_factor=_persistable_profit_factor(backtest_result),
        win_rate=float(backtest_result.win_rate),
        total_pnl=total_pnl,
        total_trades=int(backtest_result.total_trades),
        total_return=total_return,
    )


def _persistable_profit_factor(backtest_result: Any) -> float | None:
    """Return the JSON-safe profit factor value stored in stage/report output."""

    profit_factor = getattr(backtest_result, "profit_factor", None)
    if profit_factor is None:
        return None
    value = float(profit_factor)
    if not math.isfinite(value):
        return None
    return value
