# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Trading metric extraction stage for validation pipelines."""

from __future__ import annotations

import math
from typing import Any

from cadlag_ce.pipeline.types import PipelineError, StageResult, TradingMetrics, ValidationContext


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
        ending_position=_ending_position(backtest_result),
    )


# The part of the run's largest size up to which a net quantity is a float leftover, not an open position.
_FLAT_TOLERANCE = 1e-9



def _ending_position(backtest_result: Any) -> float:
    """Return the net quantity of the run's symbol still held after the result's last fill.

    The fills are replayed in the order the result lists them, with the comparisons and the arithmetic of the
    portfolio book, so the sizes are the book's own. A net quantity of at most a billionth of the largest size the
    run filled or held on its symbol is a float leftover, and counts as flat: 0.0.

    Raises:
        PipelineError: If a fill cannot be replayed, or a size is too large for a float.
    """
    fills = getattr(backtest_result, "fills", None) or []
    if not fills:
        return 0.0
    orders = {order.order_id: order for order in getattr(backtest_result, "orders", None) or []}
    # Each open bucket's side, 1.0 long or -1.0 short, and its size, which is above 0.
    buckets: dict[tuple[str, str, str], tuple[float, float]] = {}
    largest = 0.0
    for fill in fills:
        order = orders.get(fill.order_id)
        if order is None:
            raise PipelineError(f"Fill {fill.fill_id} names order {fill.order_id}, which the result does not hold")
        if order.direction not in ("BUY", "SELL"):
            raise PipelineError(
                f"Fill {fill.fill_id} names order {order.order_id}, whose direction {order.direction!r} "
                "is neither BUY nor SELL"
            )
        quantity = fill.quantity
        if (
            isinstance(quantity, bool)
            or not isinstance(quantity, int | float)
            or not math.isfinite(quantity)
            or quantity <= 0
        ):
            raise PipelineError(f"Fill {fill.fill_id} has quantity {quantity!r}, which is not a finite number above 0")
        side = 1.0 if order.direction == "BUY" else -1.0
        key = (order.symbol, str(order.strategy_version_id), order.tag)
        held_side, held = buckets.pop(key, (side, 0.0))
        if held_side == side:
            size = held + quantity
        elif quantity <= held:
            side, size = held_side, held - quantity
        else:
            size = quantity - held
        if not math.isfinite(size):
            raise PipelineError(f"Fill {fill.fill_id} makes its position overflow")
        if size > 0:
            buckets[key] = (side, size)
        if order.symbol == backtest_result.symbol:
            largest = max(largest, quantity, size)
    try:
        net = math.fsum(
            side * size for (symbol, _, _), (side, size) in buckets.items() if symbol == backtest_result.symbol
        )
    except OverflowError as exc:
        raise PipelineError("The ending position overflows: the open positions are too large to add up") from exc
    return 0.0 if abs(net) <= _FLAT_TOLERANCE * largest else net


def _persistable_profit_factor(backtest_result: Any) -> float | None:
    """Return the JSON-safe profit factor value stored in stage/report output."""

    profit_factor = getattr(backtest_result, "profit_factor", None)
    if profit_factor is None:
        return None
    value = float(profit_factor)
    if not math.isfinite(value):
        return None
    return value
