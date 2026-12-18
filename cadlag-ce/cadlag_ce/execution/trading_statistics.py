# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Shared TradingStatistics computation for execution portfolios."""

from __future__ import annotations

from itertools import pairwise
from math import sqrt
from statistics import median

from cadlag_ce.core.domain import EquityCurvePoint, Trade, TradingStatistics

__all__ = ["compute_sharpe_ratio", "compute_trading_statistics"]

_YEAR_SECONDS = 365.25 * 86_400.0
_DAY_SECONDS = 86_400.0
# A run at least this long is annualised by its own bars; a shorter one by its bar spacing on a five-day week.
_MIN_SPAN_SECONDS = 28.0 * _DAY_SECONDS
_FIVE_DAY_WEEK = 5.0 / 7.0


def compute_sharpe_ratio(equity_points: list[EquityCurvePoint]) -> float:
    """Annualised Sharpe ratio of the per-bar returns of an equity curve.

    The ratio is scaled by the periods per year of the curve itself (see ``compute_trading_statistics``),
    and is 0.0 when the curve has no returns, no variation, or no time between its points.
    """
    returns = _equity_returns([point.equity for point in equity_points])
    return _sharpe_ratio(returns, _periods_per_year(equity_points))


def compute_trading_statistics(
    *,
    equity_points: list[EquityCurvePoint],
    trades: list[Trade],
    initial_cash: float,
) -> TradingStatistics:
    """Compute canonical and extended trading statistics over a result window.

    Sharpe, Sortino and Calmar are annualised by the periods per year of the equity curve. A curve spanning
    at least 28 days has as many periods per year as it has intervals per year of elapsed time, so each
    market is scaled by its own bars. A shorter curve takes a year divided by its bar spacing (the median
    gap between consecutive points), times 5/7 when that spacing is a day or less. A curve with no time
    between its points gets Sharpe 0.0 and no Sortino or Calmar.
    """
    equity_series = [point.equity for point in equity_points]
    returns = _equity_returns(equity_series)
    periods_per_year = _periods_per_year(equity_points)
    winning_trades = [trade for trade in trades if trade.pnl > 0.0]
    losing_trades = [trade for trade in trades if trade.pnl < 0.0]

    total_pnl = equity_series[-1] - initial_cash if equity_series else 0.0
    sharpe_ratio = _sharpe_ratio(returns, periods_per_year)
    max_drawdown = _max_drawdown(equity_series)
    profit_factor = _profit_factor(winning_trades, losing_trades)
    win_rate = len(winning_trades) / len(trades) if trades else 0.0

    extended = _extended_metrics(
        equity_points=equity_points,
        returns=returns,
        periods_per_year=periods_per_year,
        trades=trades,
        winning_trades=winning_trades,
        losing_trades=losing_trades,
    )

    return TradingStatistics(
        total_pnl=total_pnl,
        sharpe_ratio=sharpe_ratio,
        max_drawdown=max_drawdown,
        profit_factor=profit_factor,
        win_rate=win_rate,
        total_trades=len(trades),
        sortino_ratio=extended.sortino_ratio,
        calmar_ratio=extended.calmar_ratio,
        total_profit=extended.total_profit,
        total_loss=extended.total_loss,
        average_win=extended.average_win,
        average_loss=extended.average_loss,
        max_win=extended.max_win,
        max_loss=extended.max_loss,
        expectancy=extended.expectancy,
        consecutive_wins=extended.consecutive_wins,
        consecutive_losses=extended.consecutive_losses,
        max_win_streak=extended.max_win_streak,
        max_loss_streak=extended.max_loss_streak,
        average_trade_duration_seconds=extended.average_trade_duration_seconds,
        profit_per_day=extended.profit_per_day,
    )


def _equity_returns(equity_series: list[float]) -> list[float]:
    return [
        (equity_series[index] - equity_series[index - 1]) / equity_series[index - 1]
        for index in range(1, len(equity_series))
        if equity_series[index - 1] != 0.0
    ]



def _periods_per_year(equity_points: list[EquityCurvePoint]) -> float | None:
    """Return how many bars of this curve fit in a year, or None when its points span no time."""
    timestamps = [point.timestamp for point in equity_points]
    gaps = [(later - earlier).total_seconds() for earlier, later in pairwise(timestamps)]
    positive_gaps = [gap for gap in gaps if gap > 0.0]
    if not positive_gaps:
        return None
    span = (timestamps[-1] - timestamps[0]).total_seconds()
    if span >= _MIN_SPAN_SECONDS:
        return len(gaps) * _YEAR_SECONDS / span
    # A short run shows too few weeks to read its weekends, so it takes its bar spacing on a five-day week.
    spacing = median(positive_gaps)
    periods = _YEAR_SECONDS / spacing
    return periods * _FIVE_DAY_WEEK if spacing <= _DAY_SECONDS else periods


def _sharpe_ratio(returns: list[float], periods_per_year: float | None) -> float:
    if not returns or periods_per_year is None:
        return 0.0
    mean_return = sum(returns) / len(returns)
    variance = sum((value - mean_return) ** 2 for value in returns) / len(returns)
    std_return = sqrt(variance)
    return mean_return / std_return * sqrt(periods_per_year) if std_return > 0.0 else 0.0


def _max_drawdown(equity_series: list[float]) -> float:
    if not equity_series:
        return 0.0
    peak = equity_series[0]
    max_drawdown = 0.0
    for equity in equity_series:
        peak = max(peak, equity)
        drawdown = (equity - peak) / peak if peak != 0.0 else 0.0
        max_drawdown = min(max_drawdown, drawdown)
    return max_drawdown


def _profit_factor(winning_trades: list[Trade], losing_trades: list[Trade]) -> float | None:
    gross_profit = sum(trade.pnl for trade in winning_trades)
    gross_loss = abs(sum(trade.pnl for trade in losing_trades))
    if gross_loss == 0.0:
        return None
    return gross_profit / gross_loss


class _ExtendedMetrics:
    def __init__(self) -> None:
        self.sortino_ratio: float | None = None
        self.calmar_ratio: float | None = None
        self.total_profit: float | None = None
        self.total_loss: float | None = None
        self.average_win: float | None = None
        self.average_loss: float | None = None
        self.max_win: float | None = None
        self.max_loss: float | None = None
        self.expectancy: float | None = None
        self.consecutive_wins: int | None = None
        self.consecutive_losses: int | None = None
        self.max_win_streak: int | None = None
        self.max_loss_streak: int | None = None
        self.average_trade_duration_seconds: float | None = None
        self.profit_per_day: float | None = None


def _extended_metrics(
    *,
    equity_points: list[EquityCurvePoint],
    returns: list[float],
    periods_per_year: float | None,
    trades: list[Trade],
    winning_trades: list[Trade],
    losing_trades: list[Trade],
) -> _ExtendedMetrics:
    metrics = _ExtendedMetrics()
    metrics.sortino_ratio = _sortino_ratio(returns, periods_per_year)
    metrics.calmar_ratio = _calmar_ratio(equity_points, periods_per_year)

    if not trades:
        return metrics

    total_profit = sum(trade.pnl for trade in winning_trades) if winning_trades else 0.0
    total_loss = sum(trade.pnl for trade in losing_trades) if losing_trades else 0.0
    metrics.total_profit = total_profit if total_profit != 0.0 else None
    metrics.total_loss = total_loss if total_loss != 0.0 else None
    metrics.average_win = total_profit / len(winning_trades) if winning_trades else None
    metrics.average_loss = total_loss / len(losing_trades) if losing_trades else None
    metrics.max_win = max(trade.pnl for trade in winning_trades) if winning_trades else None
    metrics.max_loss = min(trade.pnl for trade in losing_trades) if losing_trades else None

    win_rate = len(winning_trades) / len(trades)
    loss_rate = 1.0 - win_rate
    if metrics.average_win is not None and metrics.average_loss is not None:
        metrics.expectancy = win_rate * metrics.average_win + loss_rate * metrics.average_loss

    _populate_streaks(metrics, trades)
    durations = [(trade.closed_at - trade.opened_at).total_seconds() for trade in trades]
    metrics.average_trade_duration_seconds = sum(durations) / len(durations) if durations else None

    first_open = min(trade.opened_at for trade in trades)
    last_close = max(trade.closed_at for trade in trades)
    days = max(1.0, (last_close - first_open).total_seconds() / 86_400.0)
    metrics.profit_per_day = sum(trade.pnl for trade in trades) / days
    return metrics


def _sortino_ratio(returns: list[float], periods_per_year: float | None) -> float | None:
    if not returns or periods_per_year is None:
        return None
    negative_returns = [value for value in returns if value < 0.0]
    if not negative_returns:
        return None
    mean_return = sum(returns) / len(returns)
    downside_std = sqrt(sum((value - mean_return) ** 2 for value in negative_returns) / len(negative_returns))
    return mean_return / downside_std * sqrt(periods_per_year) if downside_std > 0.0 else None


def _calmar_ratio(equity_points: list[EquityCurvePoint], periods_per_year: float | None) -> float | None:
    if not equity_points or periods_per_year is None:
        return None
    equity_series = [point.equity for point in equity_points]
    max_drawdown = _max_drawdown(equity_series)
    if max_drawdown >= 0.0:
        return None
    total_return = (equity_series[-1] - equity_series[0]) / equity_series[0] if equity_series[0] != 0.0 else 0.0
    annualized_return = total_return * periods_per_year / (len(equity_series) - 1)
    return annualized_return / abs(max_drawdown)


def _populate_streaks(metrics: _ExtendedMetrics, trades: list[Trade]) -> None:
    max_win_streak = 0
    max_loss_streak = 0
    current_win_streak = 0
    current_loss_streak = 0
    for trade in trades:
        if trade.pnl > 0.0:
            current_win_streak += 1
            current_loss_streak = 0
            max_win_streak = max(max_win_streak, current_win_streak)
        elif trade.pnl < 0.0:
            current_loss_streak += 1
            current_win_streak = 0
            max_loss_streak = max(max_loss_streak, current_loss_streak)

    metrics.consecutive_wins = current_win_streak if current_win_streak > 0 else None
    metrics.consecutive_losses = current_loss_streak if current_loss_streak > 0 else None
    metrics.max_win_streak = max_win_streak if max_win_streak > 0 else None
    metrics.max_loss_streak = max_loss_streak if max_loss_streak > 0 else None
