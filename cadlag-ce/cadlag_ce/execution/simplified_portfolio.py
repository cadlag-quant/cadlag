# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Cadlag CE — SimplifiedPortfolio for use_platform_portfolio=False."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import numpy as np

from cadlag_ce.core.domain import (
    BacktestResult,
    EquityCurvePoint,
    ExecutionConfig,
    FillRecord,
    FillSnapshot,
    IntentOutcome,
    OHLCVBar,
    OrderIntent,
    OrderRecord,
    PortfolioState,
    PositionSnapshot,
    ResolvedBindings,
    Trade,
)
from cadlag_ce.execution.trading_statistics import compute_sharpe_ratio, compute_trading_statistics

__all__ = ["SimplifiedPortfolio"]


class SimplifiedPortfolio:
    """Lightweight portfolio for use_platform_portfolio=False. No order FSM, no risk, no fill sim.
    The router supplies the execution bar.

    Returns the same PortfolioState type as PortfolioBook with fully populated fields.
    The router owns unsubmitted intents, so working_orders stays empty.
    last_intents_outcome and recent_fills reflect real execution, not empty defaults.
    """

    def __init__(self, initial_cash: float = 100_000.0, session_id: str = "") -> None:
        self._cash: float = initial_cash
        self._initial_cash: float = initial_cash
        self._positions: dict[str, float] = {}
        self._entry_prices: dict[str, float] = {}
        self._entry_timestamps: dict[str, datetime] = {}
        self._last_prices: dict[str, float] = {}
        self._trade_history: list[Trade] = []
        self._closed_trades: list[Trade] = []
        self._equity_curve: list[EquityCurvePoint] = []

        # Intent outcome buffer — populated per bar, included in next snapshot, then cleared
        self._last_intents: list[IntentOutcome] = []

        # Recent fill history — bounded deque, same semantics as PortfolioBook
        self._recent_fills: deque[FillSnapshot] = deque(maxlen=20)

        # Durable audit trail — attached to BacktestResult by compute_result()
        self._audit_orders: list[OrderRecord] = []
        self._audit_fills: list[FillRecord] = []

        # Per-symbol metadata for PositionSnapshot construction
        self._position_meta: dict[str, dict[str, Any]] = {}

    def update_price(self, symbol: str, price: float) -> None:
        """Refresh a mark without appending an equity point."""
        self._last_prices[symbol] = price

    def process_intent(
        self, intent: OrderIntent, bar: OHLCVBar, *, decision_time: datetime | None = None
    ) -> IntentOutcome:
        """Apply the execution at the market open or the crossed limit's bar close."""
        price = bar.open if intent.order_type == "MARKET" else bar.close
        symbol = intent.symbol
        qty = intent.quantity
        self._last_prices[symbol] = price
        old_qty = self._positions.get(symbol, 0.0)
        position_meta = dict(self._position_meta.get(symbol, {}))
        closed_trade = self._closed_trade_from_intent(
            timestamp=bar.timestamp,
            symbol=symbol,
            direction=intent.direction,
            quantity=qty,
            price=price,
            old_qty=old_qty,
            position_meta=position_meta,
        )

        if intent.direction == "BUY":
            cost = qty * price
            self._cash -= cost
            new_qty = old_qty + qty

            if old_qty < 0:
                if new_qty > 0:
                    # Flipped short -> long
                    self._entry_prices[symbol] = price
                elif new_qty == 0:
                    self._entry_prices.pop(symbol, None)
                # else still short, keep old entry price
            else:
                if new_qty > 0:
                    old_cost = self._entry_prices.get(symbol, 0.0) * old_qty
                    self._entry_prices[symbol] = (old_cost + cost) / new_qty
                elif new_qty == 0:
                    self._entry_prices.pop(symbol, None)

            self._positions[symbol] = new_qty

        elif intent.direction == "SELL":
            proceeds = qty * price
            self._cash += proceeds
            new_qty = old_qty - qty

            if old_qty > 0:
                if new_qty > 0:
                    self._entry_prices[symbol] = self._entry_prices.get(symbol, price)
                elif new_qty == 0:
                    self._entry_prices.pop(symbol, None)
                else:
                    # Flipped long -> short
                    self._entry_prices[symbol] = price
            else:
                if new_qty < 0:
                    old_cost = self._entry_prices.get(symbol, 0.0) * abs(old_qty)
                    self._entry_prices[symbol] = (old_cost + price * qty) / abs(new_qty)
                elif new_qty == 0:
                    self._entry_prices.pop(symbol, None)

            self._positions[symbol] = new_qty

        self._update_entry_timestamp(symbol=symbol, old_qty=old_qty, new_qty=new_qty, timestamp=bar.timestamp)
        if closed_trade is not None:
            self._closed_trades.append(closed_trade)
            self._trade_history.append(closed_trade)

        if new_qty != 0.0:
            self._position_meta[symbol] = {
                "strategy_version": intent.strategy_version or "",
                "chain_id": intent.chain_id,
                "tag": intent.tag,
            }
        else:
            self._position_meta.pop(symbol, None)

        outcome = IntentOutcome(
            intent_id=intent.intent_id,
            symbol=symbol,
            direction=intent.direction,
            quantity=qty,
            disposition="FILLED",
            fill_price=price,
            order_id=str(intent.intent_id),
        )
        self._last_intents.append(outcome)

        self._recent_fills.append(
            FillSnapshot(
                order_id=str(intent.intent_id),
                symbol=symbol,
                direction=intent.direction,
                quantity=qty,
                fill_price=price,
                commission=0.0,
                slippage_bps=None,
                occurred_at=bar.timestamp,
                strategy_version=intent.strategy_version or "",
                chain_id=intent.chain_id,
                tag=intent.tag,
            )
        )

        self._audit_orders.append(
            OrderRecord(
                order_id=intent.intent_id,
                timestamp=decision_time or bar.timestamp,
                symbol=symbol,
                direction=intent.direction,
                quantity=qty,
                order_type=intent.order_type,
                limit_price=intent.limit_price,
                status="FILLED",
                strategy_version_id=_strategy_version_id(intent.strategy_version),
                chain_id=intent.chain_id,
                price=price,
                stop_loss=intent.stop_loss,
                tag=intent.tag,
            )
        )
        self._audit_fills.append(
            FillRecord(
                fill_id=uuid4(),
                order_id=intent.intent_id,
                timestamp=bar.timestamp,
                fill_price=price,
                quantity=qty,
                commission=0.0,
                slippage_bps=0.0,
                filled_at=bar.timestamp,
            )
        )

        return outcome

    def record_intent_outcome(self, outcome: IntentOutcome) -> None:
        """Record intent outcome from external processing (e.g., risk rejection in OrderRouter)."""
        self._last_intents.append(outcome)

    def record_order_audit(self, record: OrderRecord) -> None:
        """Append a durable order audit row for compute_result()."""
        self._audit_orders.append(record)

    @property
    def audit_orders(self) -> list[OrderRecord]:
        """Run-scoped lightweight order audit rows for result/sweep export."""
        return list(self._audit_orders)

    @property
    def audit_fills(self) -> list[FillRecord]:
        """Run-scoped lightweight fill audit rows for result/sweep export."""
        return list(self._audit_fills)

    def snapshot(self, *, consume_intent_buffer: bool = True) -> PortfolioState:
        """PortfolioState — same type PortfolioBook returns.

        Pending markets belong to the router and never appear in working_orders.
        The snapshot includes resolved outcomes and recent executions.
        Clears the intent buffer after snapshot (same semantics as PortfolioBook).
        """
        snap = PortfolioState(
            cash=self._cash,
            positions=self._build_position_snapshots(),
            equity=self._compute_equity(None),
            timestamp=datetime.utcnow(),
            working_orders=[],
            last_intents_outcome=list(self._last_intents),
            recent_fills=list(self._recent_fills),
        )
        if consume_intent_buffer:
            self._last_intents.clear()
        return snap

    def record_bar(self, bar: OHLCVBar) -> None:
        """Record a point-in-time equity mark at the bar timestamp."""
        self._last_prices[bar.symbol] = bar.close
        position_value = self._compute_position_value()
        self._equity_curve.append(
            EquityCurvePoint(
                timestamp=bar.timestamp,
                equity=self._cash + position_value,
                cash=self._cash,
                position_value=position_value,
            )
        )

    def compute_metrics(self) -> dict[str, Any]:
        """Lightweight metric mapping consumed by BasicSequentialOptimizer.

        Returns the same metric keys used by BacktestResult normalization
        without constructing a BacktestResult.
        """
        total_pnl = 0.0
        sharpe = 0.0
        max_dd = 0.0

        if self._equity_curve:
            equity_series = [p.equity for p in self._equity_curve]
            total_pnl = equity_series[-1] - self._initial_cash
            sharpe = compute_sharpe_ratio(self._equity_curve)

            peaks = np.maximum.accumulate(np.array(equity_series))
            drawdowns = (np.array(equity_series) - peaks) / peaks
            max_dd = float(np.min(drawdowns))

        profit_factor, win_rate, total_trades = self._closed_trade_metrics()

        return {
            "total_pnl": total_pnl,
            "sharpe_ratio": sharpe,
            "max_drawdown": max_dd,
            "profit_factor": profit_factor,
            "win_rate": win_rate,
            "total_trades": total_trades,
        }

    def compute_result(self, request: ExecutionConfig, bindings: ResolvedBindings) -> BacktestResult:
        """Post-loop: compute metrics and return canonical BacktestResult fields."""
        result_points = self._trim_equity_curve(request)
        result_trades = self._result_trades(
            request.start_date or datetime.min,
            request.end_date or datetime.max,
        )
        trading_statistics = compute_trading_statistics(
            equity_points=result_points,
            trades=result_trades,
            initial_cash=bindings.initial_cash,
        )
        total_pnl = trading_statistics.total_pnl if trading_statistics.total_pnl is not None else 0.0
        sharpe = trading_statistics.sharpe_ratio if trading_statistics.sharpe_ratio is not None else 0.0
        max_dd = trading_statistics.max_drawdown if trading_statistics.max_drawdown is not None else 0.0
        win_rate = trading_statistics.win_rate if trading_statistics.win_rate is not None else 0.0
        total_trades = int(trading_statistics.total_trades or 0)

        return BacktestResult(
            mode=request.mode,
            promotion_grade=request.promotion_grade,
            total_pnl=total_pnl,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            profit_factor=trading_statistics.profit_factor,
            win_rate=win_rate,
            total_trades=total_trades,
            initial_cash=bindings.initial_cash,
            symbol=request.symbol,
            interval=request.interval,
            start_date=request.start_date or datetime.utcnow(),
            end_date=request.end_date or datetime.utcnow(),
            use_platform_portfolio=False,
            bindings=bindings.ids,
            trading_statistics=trading_statistics,
            orders=list(self._audit_orders),
            fills=list(self._audit_fills),
            equity_curve=result_points,
        )

    def result_equity_curve(self, start: datetime, end: datetime) -> list[EquityCurvePoint]:
        """Return result-window equity points for BacktestResult or sweep raw records."""
        return [p for p in self._equity_curve if start <= p.timestamp <= end]

    def _result_trades(self, start: datetime, end: datetime) -> list[Trade]:
        """Return closed trades whose realization timestamp falls inside the result window."""
        return [trade for trade in self._closed_trades if start <= trade.closed_at <= end]

    def _trim_equity_curve(self, request: ExecutionConfig) -> list[EquityCurvePoint]:
        """Return result-window equity points, excluding warmup marks."""
        start = request.start_date or datetime.min
        end = request.end_date or datetime.max
        return self.result_equity_curve(start, end)

    def _compute_position_value(self) -> float:
        """Current marked value of simplified positions."""
        return sum(
            qty * self._last_prices.get(sym, self._entry_prices.get(sym, 0.0)) for sym, qty in self._positions.items()
        )

    def _compute_equity(self, bar: OHLCVBar | None) -> float:
        """Total equity = cash + sum(position * current or last known market price)."""
        if bar is not None:
            self._last_prices[bar.symbol] = bar.close
        return self._cash + self._compute_position_value()

    def _build_position_snapshots(self) -> list[PositionSnapshot]:
        snapshots = []
        for sym, qty in self._positions.items():
            if qty == 0:
                continue
            avg_entry = self._entry_prices.get(sym, 0.0)
            last_price = self._last_prices.get(sym, avg_entry)
            unrealized = qty * (last_price - avg_entry)
            meta = self._position_meta.get(sym, {})
            snapshots.append(
                PositionSnapshot(
                    symbol=sym,
                    quantity=qty,
                    avg_entry_price=avg_entry,
                    unrealized_pnl=unrealized,
                    realized_pnl=0.0,
                    strategy_version=meta.get("strategy_version", ""),
                    chain_id=meta.get("chain_id"),
                    tag=meta.get("tag", ""),
                )
            )
        return snapshots

    def _closed_trade_from_intent(
        self,
        *,
        timestamp: datetime,
        symbol: str,
        direction: str,
        quantity: float,
        price: float,
        old_qty: float,
        position_meta: dict[str, Any],
    ) -> Trade | None:
        if direction == "SELL" and old_qty > 0.0:
            closed_quantity = min(quantity, old_qty)
            entry_price = self._entry_prices.get(symbol, price)
            pnl = (price - entry_price) * closed_quantity
            trade_direction = "LONG"
        elif direction == "BUY" and old_qty < 0.0:
            closed_quantity = min(quantity, abs(old_qty))
            entry_price = self._entry_prices.get(symbol, price)
            pnl = (entry_price - price) * closed_quantity
            trade_direction = "SHORT"
        else:
            return None

        if closed_quantity <= 0.0:
            return None
        return Trade(
            trade_id=str(uuid4()),
            symbol=symbol,
            direction=trade_direction,
            size=closed_quantity,
            entry_price=entry_price,
            exit_price=price,
            pnl=pnl,
            commission=0.0,
            opened_at=self._entry_timestamps.get(symbol, timestamp),
            closed_at=timestamp,
            strategy_version=position_meta.get("strategy_version", ""),
            tag=position_meta.get("tag", ""),
            chain_id=position_meta.get("chain_id"),
        )

    def _closed_trade_metrics(self) -> tuple[float | None, float, int]:
        pnl_values = [float(trade.pnl) for trade in self._closed_trades]
        if not pnl_values:
            return None, 0.0, 0

        winning_count = sum(1 for pnl in pnl_values if pnl > 0.0)
        gross_profit = sum(pnl for pnl in pnl_values if pnl > 0.0)
        gross_loss = abs(sum(pnl for pnl in pnl_values if pnl < 0.0))
        profit_factor = gross_profit / gross_loss if gross_loss else None
        win_rate = winning_count / len(pnl_values)
        return profit_factor, win_rate, len(pnl_values)

    def _update_entry_timestamp(self, *, symbol: str, old_qty: float, new_qty: float, timestamp: datetime) -> None:
        if (old_qty == 0.0 and new_qty != 0.0) or old_qty > 0.0 > new_qty or old_qty < 0.0 < new_qty:
            self._entry_timestamps[symbol] = timestamp
        elif new_qty == 0.0:
            self._entry_timestamps.pop(symbol, None)


def _strategy_version_id(value: str | None) -> UUID:
    if not value:
        return uuid4()
    try:
        return UUID(value)
    except ValueError:
        return uuid4()
