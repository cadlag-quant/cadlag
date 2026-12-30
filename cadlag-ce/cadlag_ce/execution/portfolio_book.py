# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""
Cadlag CE — Portfolio Book

Canonical position tracker with structured bucket attribution, PnL tracking,
and BacktestResult assembly.  Replaces the previous OrderBook-based tracking.
"""

from __future__ import annotations

import uuid
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any
from uuid import UUID

import structlog

from cadlag_ce.core.domain import (
    BacktestResult,
    EquityCurvePoint,
    ExecutionConfig,
    FillRecord,
    FillResult,
    FillSnapshot,
    IntentOutcome,
    OHLCVBar,
    OrderIntent,
    OrderRecord,
    PortfolioState,
    PositionBucketKey,
    PositionSnapshot,
    Trade,
    VersionBindings,
    WorkingOrderSnapshot,
)
from cadlag_ce.execution.trading_statistics import compute_sharpe_ratio, compute_trading_statistics

if TYPE_CHECKING:
    from cadlag_ce.execution.adapters.base import OrderResult

log = structlog.get_logger()

__all__ = [
    "CashLedger",
    "PortfolioBook",
    "Position",
]


# ---------------------------------------------------------------------------
# Supporting dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CashLedger:

    """Tracks cash balance throughout a session."""

    initial_cash: float
    current_cash: float


@dataclass
class Position:

    """A single open position in the portfolio."""

    position_id: str
    symbol: str
    direction: str  # "LONG" | "SHORT"
    size: float
    entry_price: float
    current_price: float
    unrealized_pnl: float
    commission: float
    opened_at: datetime
    strategy_version: str
    tag: str
    chain_id: str | None = None
    financing_fee: float = 0.0  # Adds up over the fills, and is shared out on a part close, as commission is

    def bucket_key(self) -> PositionBucketKey:
        """Return the structured bucket key for this open position."""
        return PositionBucketKey(
            symbol=self.symbol,
            strategy_version=self.strategy_version,
            chain_id=self.chain_id,
            tag=self.tag,
        )

    def update_price(self, price: float) -> None:
        """Update current_price and recalculate unrealized PnL."""
        self.current_price = price
        if self.direction == "LONG":
            self.unrealized_pnl = (price - self.entry_price) * self.size
        else:
            self.unrealized_pnl = (self.entry_price - price) * self.size


def _direction_sign(direction: str) -> float:
    """Return +1 for LONG, -1 for SHORT."""
    return 1.0 if direction == "LONG" else -1.0


def _fill_direction_to_position_direction(order_direction: str) -> str:
    """Map order direction BUY/SELL to position direction LONG/SHORT."""
    return "LONG" if order_direction == "BUY" else "SHORT"


# ---------------------------------------------------------------------------
# PortfolioBook — implements PortfolioAccounting Protocol
# ---------------------------------------------------------------------------


class PortfolioBook:
    """Runtime accounting book for a single execution session.

    One PortfolioBook instance per execution session (backtest chain or live chain).
    """

    CAPABILITY_KEY: str = "portfolio_accounting"

    def __init__(self, session_id: str, initial_cash: float) -> None:
        self._session_id = session_id
        self._cash = CashLedger(initial_cash=initial_cash, current_cash=initial_cash)
        self._positions: dict[str, Position] = {}
        self._trade_history: list[Trade] = []
        self._working_orders: dict[str, WorkingOrderSnapshot] = {}
        self._last_intents: list[IntentOutcome] = []
        self._recent_fills: deque[FillSnapshot] = deque(maxlen=20)
        self._audit_orders: list[OrderRecord] = []
        self._audit_fills: list[FillRecord] = []
        self._equity_curve: list[EquityCurvePoint] = []

    # ------------------------------------------------------------------
    # PortfolioAccounting Protocol implementation
    # ------------------------------------------------------------------

    def process_fill(
        self,
        fill: FillResult,
        order_intent: OrderIntent,
    ) -> None:
        """Apply a fill to the portfolio book.

        Routes to one of four sub-cases based on existing position direction
        relative to the fill direction:

        - No existing position: open new LONG (BUY) or SHORT (SELL).
        - Same direction (BUY into LONG, SELL into SHORT): scale in by increasing
          size and re-averaging the entry price.
        - Opposite direction, fill qty <= pos.size: partial or full close.
        - Opposite direction, fill qty > pos.size: flip — close existing fully
          then open a new position in the opposite direction for the residual.
        """
        bucket_key = self._bucket_key_from_order_intent(order_intent)
        pos_key = self._pos_key(bucket_key)

        existing = self._positions.get(pos_key)

        if existing is None:
            self._open_position(bucket_key, fill)
            self._record_fill_snapshot(fill, order_intent)
        else:
            fill_pos_dir = _fill_direction_to_position_direction(fill.direction)
            if fill_pos_dir == existing.direction:
                # Scale in: same-direction fill increases the position
                self._scale_in_position(existing, fill)
                self._record_fill_snapshot(fill, order_intent)
            elif fill.quantity <= existing.size:
                # Partial or full close
                self.close_position(bucket_key.symbol, fill, order_intent)
            else:
                # Flip: close existing fully, open residual in opposite direction
                close_qty = existing.size
                close_commission = fill.commission * close_qty / fill.quantity if fill.quantity > 0 else fill.commission
                close_financing = (
                    fill.financing_fee * close_qty / fill.quantity if fill.quantity > 0 else fill.financing_fee
                )
                close_fill = FillResult(
                    fill_price=fill.fill_price,
                    quantity=close_qty,
                    direction=fill.direction,
                    commission=close_commission,
                    spread_cost_bps=fill.spread_cost_bps,
                    slippage_cost_bps=fill.slippage_cost_bps,
                    timestamp=fill.timestamp,
                    order_id=fill.order_id,
                    financing_fee=close_financing,
                )
                self.close_position(bucket_key.symbol, close_fill, order_intent, record_fill=False)
                # After close, pos_key is gone — open residual as new position
                residual_qty = fill.quantity - close_qty
                residual_commission = fill.commission - close_commission
                residual_fill = FillResult(
                    fill_price=fill.fill_price,
                    quantity=residual_qty,
                    direction=fill.direction,
                    commission=residual_commission,
                    spread_cost_bps=fill.spread_cost_bps,
                    slippage_cost_bps=fill.slippage_cost_bps,
                    timestamp=fill.timestamp,
                    order_id=fill.order_id,
                    financing_fee=fill.financing_fee - close_financing,
                )
                self._open_position(bucket_key, residual_fill)
                self._record_fill_snapshot(fill, order_intent)

    def _open_position(
        self,
        bucket_key: PositionBucketKey,
        fill: FillResult,
    ) -> None:
        """Open a brand-new position and update cash.

        LONG (BUY)  entry: debit  cash = price * qty + commission + financing fee.
        SHORT (SELL) entry: credit cash = price * qty - commission - financing fee.
        """
        pos_direction = _fill_direction_to_position_direction(fill.direction)
        pos_key = self._pos_key(bucket_key)

        if fill.direction == "BUY":
            self._cash.current_cash -= fill.fill_price * fill.quantity + fill.commission + fill.financing_fee
        else:
            # Short sale: receive proceeds, pay commission and financing
            self._cash.current_cash += fill.fill_price * fill.quantity - fill.commission - fill.financing_fee

        self._positions[pos_key] = Position(
            position_id=str(uuid.uuid4()),
            symbol=bucket_key.symbol,
            direction=pos_direction,
            size=fill.quantity,
            entry_price=fill.fill_price,
            current_price=fill.fill_price,
            unrealized_pnl=0.0,
            commission=fill.commission,
            opened_at=fill.timestamp,
            strategy_version=bucket_key.strategy_version,
            tag=bucket_key.tag,
            chain_id=bucket_key.chain_id,
            financing_fee=fill.financing_fee,
        )
        log.info(
            "accounting.position.opened",
            symbol=bucket_key.symbol,
            direction=pos_direction,
            size=fill.quantity,
            entry_price=fill.fill_price,
            session_id=self._session_id,
        )

    def _scale_in_position(self, pos: Position, fill: FillResult) -> None:
        """Increase an existing position in the same direction.

        Re-averages the entry price across old and new size.
        LONG scale-in (BUY): debit cash. SHORT scale-in (SELL): credit cash.
        """
        if fill.direction == "BUY":
            self._cash.current_cash -= fill.fill_price * fill.quantity + fill.commission + fill.financing_fee
        else:
            self._cash.current_cash += fill.fill_price * fill.quantity - fill.commission - fill.financing_fee

        total_qty = pos.size + fill.quantity
        # Re-average: weighted average of old and new entry prices
        pos.entry_price = (pos.entry_price * pos.size + fill.fill_price * fill.quantity) / total_qty
        pos.commission += fill.commission
        pos.financing_fee += fill.financing_fee
        pos.size = total_qty
        pos.update_price(pos.current_price)
        log.info(
            "accounting.position.scaled_in",
            symbol=pos.symbol,
            direction=pos.direction,
            added_qty=fill.quantity,
            new_size=pos.size,
            new_avg_price=pos.entry_price,
            session_id=self._session_id,
        )

    def record_submission(self, intent: OrderIntent, result: OrderResult) -> None:
        """Record or refresh a non-terminal working-order snapshot."""
        if result.status not in {"SUBMITTED", "PARTIALLY_FILLED"}:
            self.remove_working_order(result.order_id)
            return

        bucket_key = self._bucket_key_from_order_intent(intent)
        quantity = result.quantity if result.quantity > 0.0 else intent.quantity
        filled_quantity = result.filled_quantity
        self._working_orders[result.order_id] = WorkingOrderSnapshot(
            order_id=result.order_id,
            symbol=intent.symbol,
            direction=intent.direction,
            quantity=quantity,
            filled_quantity=filled_quantity,
            leaves_quantity=max(quantity - filled_quantity, 0.0),
            order_type=intent.order_type,
            status=result.status,
            submitted_at=result.timestamp or datetime.utcnow(),
            strategy_version=bucket_key.strategy_version,
            chain_id=bucket_key.chain_id,
            limit_price=intent.limit_price,
            tag=bucket_key.tag,
        )

    def remove_working_order(self, order_id: str) -> None:
        """Remove a working-order snapshot when one exists."""
        self._working_orders.pop(order_id, None)

    def snapshot(
        self,
        *,
        tag: str | None = None,
        strategy_version: str | None = None,
        chain_id: str | None = None,
        consume_intent_buffer: bool = True,
    ) -> PortfolioState:
        """Return an immutable PortfolioState snapshot of the current book."""
        snapshots = [
            PositionSnapshot(
                symbol=pos.symbol,
                # Positive = LONG, negative = SHORT (signed quantity convention)
                quantity=pos.size if pos.direction == "LONG" else -pos.size,
                avg_entry_price=pos.entry_price,
                unrealized_pnl=pos.unrealized_pnl,
                realized_pnl=0.0,
                strategy_version=pos.strategy_version,
                chain_id=pos.chain_id,
                tag=pos.tag,
            )
            for pos in self.get_positions(tag=tag, strategy_version=strategy_version, chain_id=chain_id)
        ]
        working_orders = [
            order
            for order in self._working_orders.values()
            if _matches_bucket_fields(order, tag=tag, strategy_version=strategy_version, chain_id=chain_id)
        ]
        state = PortfolioState(
            cash=self._cash.current_cash,
            equity=self.equity,
            positions=snapshots,
            timestamp=datetime.utcnow(),
            working_orders=working_orders,
            last_intents_outcome=list(self._last_intents),
            recent_fills=list(self._recent_fills),
        )
        if consume_intent_buffer:
            self._last_intents.clear()
        return state

    @property
    def equity(self) -> float:
        """Current equity = cash + current market value of all open positions.

        LONG positions contribute +current_price * size (asset held).
        SHORT positions contribute -current_price * size (liability to cover).
        With no position closed yet, this equals initial_cash - commissions - financing fees + unrealized PnL.
        """
        return self._cash.current_cash + self._position_market_value()

    def close_position(
        self,
        symbol: str,
        fill: FillResult,
        order_intent: OrderIntent,
        *,
        record_fill: bool = True,
    ) -> Trade:
        """Close or partially close an existing position and record the Trade.

        When fill.quantity < pos.size, realizes PnL only for the closed
        portion and reduces the open position (partial close). When
        fill.quantity >= pos.size, the position is fully liquidated.

        Calculates realized PnL from exit price, entry price, direction, commissions and financing fees.
        Updates cash with exit proceeds, commission and financing fee.
        Returns the resulting Trade record.
        """
        bucket_key = self._bucket_key_from_order_intent(order_intent, symbol=symbol)
        pos_key = self._pos_key(bucket_key)
        pos = self._positions.get(pos_key)

        if pos is None:
            raise KeyError(
                "No open position for "
                f"symbol={bucket_key.symbol!r} strategy_version={bucket_key.strategy_version!r} "
                f"chain_id={bucket_key.chain_id!r} tag={bucket_key.tag!r} in session {self._session_id!r}"
            )

        close_qty = min(fill.quantity, pos.size)
        direction_sign = _direction_sign(pos.direction)
        # The fill's charges for the closed quantity, and the closed quantity's share of the position's own.
        fill_share = close_qty / fill.quantity if fill.quantity > 0 else 1.0
        pos_share = close_qty / pos.size
        close_commission = fill.commission * fill_share
        pos_commission_share = pos.commission * pos_share
        close_financing = fill.financing_fee * fill_share
        pos_financing_share = pos.financing_fee * pos_share

        realized_pnl = (
            (fill.fill_price - pos.entry_price) * close_qty * direction_sign
            - (close_commission + pos_commission_share)
            - (close_financing + pos_financing_share)
        )

        if pos.direction == "LONG":
            # SELL to close LONG: receive exit proceeds
            self._cash.current_cash += fill.fill_price * close_qty - close_commission - close_financing
        else:
            # BUY to cover SHORT: pay to buy back shares
            self._cash.current_cash -= fill.fill_price * close_qty + close_commission + close_financing

        trade = Trade(
            trade_id=str(uuid.uuid4()),
            symbol=symbol,
            direction=pos.direction,
            size=close_qty,
            entry_price=pos.entry_price,
            exit_price=fill.fill_price,
            pnl=realized_pnl,
            commission=close_commission + pos_commission_share,
            opened_at=pos.opened_at,
            closed_at=fill.timestamp,
            strategy_version=pos.strategy_version,
            tag=pos.tag,
            chain_id=pos.chain_id,
            financing_fee=close_financing + pos_financing_share,
        )
        self._trade_history.append(trade)
        if record_fill:
            self._record_fill_snapshot(fill, order_intent)

        residual = pos.size - close_qty
        if residual <= 0.0:
            del self._positions[pos_key]
        else:
            # Partial close: reduce size, commission and financing proportionally
            pos.size = residual
            pos.commission = pos.commission - pos_commission_share
            pos.financing_fee = pos.financing_fee - pos_financing_share
            pos.update_price(pos.current_price)

        log.info(
            "accounting.position.closed",
            symbol=symbol,
            direction=pos.direction if residual > 0 else trade.direction,
            realized_pnl=realized_pnl,
            close_qty=close_qty,
            residual=residual,
            session_id=self._session_id,
        )
        return trade

    @property
    def trade_history(self) -> list[Trade]:
        """Ordered list of completed Trade records (closed positions)."""
        return list(self._trade_history)

    # ------------------------------------------------------------------
    # Additional helpers
    # ------------------------------------------------------------------

    def update_price(self, symbol: str, price: float) -> None:
        """Update current price for all open positions in the given symbol."""
        for pos in self._positions.values():
            if pos.symbol == symbol:
                pos.update_price(price)

    def record_bar(self, bar: OHLCVBar) -> None:
        """Record a point-in-time equity curve mark for result assembly."""
        self.update_price(bar.symbol, bar.close)
        position_value = self._position_market_value()
        self._equity_curve.append(
            EquityCurvePoint(
                timestamp=bar.timestamp,
                equity=self._cash.current_cash + position_value,
                cash=self._cash.current_cash,
                position_value=position_value,
            )
        )

    def compute_metrics(
        self,
        *,
        tag: str | None = None,
        strategy_version: str | None = None,
        chain_id: str | None = None,
    ) -> dict[str, Any]:
        """Return lightweight run metrics from the recorded equity and trade history.

        Non-finite metrics (e.g. profit factor when there are no losing trades)
        are returned as ``None`` so that JSON serialization never emits ``NaN``
        or ``Infinity``.
        """
        if tag is not None or strategy_version is not None or chain_id is not None:
            trades = [
                trade
                for trade in self._trade_history
                if _matches_bucket_fields(trade, tag=tag, strategy_version=strategy_version, chain_id=chain_id)
            ]
            positions = self.get_positions(tag=tag, strategy_version=strategy_version, chain_id=chain_id)
            realized_pnl = sum(trade.pnl for trade in trades)
            unrealized_pnl = sum(position.unrealized_pnl for position in positions)
            points = [
                EquityCurvePoint(
                    timestamp=datetime.utcnow(),
                    equity=self._cash.initial_cash + realized_pnl + unrealized_pnl,
                    cash=self._cash.initial_cash + realized_pnl,
                    position_value=sum(_signed_position_value(position) for position in positions),
                )
            ]
            return self._compute_metrics(points=points, trades=trades, initial_cash=self._cash.initial_cash)
        return self._compute_metrics(
            points=self._equity_curve,
            trades=self._trade_history,
            initial_cash=self._cash.initial_cash,
        )

    def _compute_metrics(
        self,
        *,
        points: list[EquityCurvePoint],
        trades: list[Trade],
        initial_cash: float,
    ) -> dict[str, Any]:
        """Compute lightweight metrics over an explicit equity/trade window."""
        equity_series = [point.equity for point in points] or [self.equity]
        sharpe_ratio = compute_sharpe_ratio(points)

        peak = equity_series[0]
        max_drawdown = 0.0
        for equity in equity_series:
            peak = max(peak, equity)
            drawdown = (equity - peak) / peak if peak != 0.0 else 0.0
            max_drawdown = min(max_drawdown, drawdown)

        winning_trades = [trade for trade in trades if trade.pnl > 0.0]
        losing_trades = [trade for trade in trades if trade.pnl < 0.0]
        gross_profit = sum(trade.pnl for trade in winning_trades)
        gross_loss = abs(sum(trade.pnl for trade in losing_trades))
        profit_factor: float | None = gross_profit / gross_loss if gross_loss > 0.0 else None
        win_rate = len(winning_trades) / len(trades) if trades else 0.0
        last_point = points[-1] if points else None

        return {
            "equity": equity_series[-1],
            "cash": last_point.cash if last_point is not None else self._cash.current_cash,
            "total_pnl": equity_series[-1] - initial_cash,
            "unrealized_pnl": sum(pos.unrealized_pnl for pos in self._positions.values()),
            "sharpe_ratio": sharpe_ratio,
            "max_drawdown": max_drawdown,
            "win_rate": win_rate,
            "profit_factor": profit_factor,
            "total_trades": float(len(trades)),
        }

    def compute_result(self, request: ExecutionConfig, bindings: VersionBindings | object) -> BacktestResult:
        """Assemble a canonical BacktestResult from portfolio state and audit rows."""
        if request.start_date is None or request.end_date is None:
            raise ValueError("start_date and end_date are required to compute a BacktestResult")
        initial_cash = self._initial_cash_from_bindings(bindings)
        equity_curve = self.result_equity_curve(request.start_date, request.end_date)
        trades = self._result_trades(request.start_date, request.end_date)
        trading_statistics = compute_trading_statistics(
            equity_points=equity_curve,
            trades=trades,
            initial_cash=initial_cash,
        )
        total_pnl = trading_statistics.total_pnl if trading_statistics.total_pnl is not None else 0.0
        sharpe_ratio = trading_statistics.sharpe_ratio if trading_statistics.sharpe_ratio is not None else 0.0
        max_drawdown = trading_statistics.max_drawdown if trading_statistics.max_drawdown is not None else 0.0
        win_rate = trading_statistics.win_rate if trading_statistics.win_rate is not None else 0.0
        total_trades = int(trading_statistics.total_trades or 0)

        return BacktestResult(
            mode=request.mode,
            promotion_grade=request.promotion_grade,
            total_pnl=total_pnl,
            sharpe_ratio=sharpe_ratio,
            max_drawdown=max_drawdown,
            profit_factor=trading_statistics.profit_factor,
            win_rate=win_rate,
            total_trades=total_trades,
            initial_cash=initial_cash,
            symbol=request.symbol,
            interval=request.interval,
            start_date=request.start_date,
            end_date=request.end_date,
            use_platform_portfolio=True,
            bindings=self._binding_ids(bindings),
            trading_statistics=trading_statistics,
            orders=list(self._audit_orders),
            fills=list(self._audit_fills),
            equity_curve=equity_curve,
        )

    def get_open_position(
        self,
        symbol: str,
        tag: str | None = None,
        *,
        strategy_version: str | None = None,
        chain_id: str | None = None,
    ) -> Position | None:
        """Return an open position by structured bucket fields, or by unique symbol match."""
        candidates = [position for position in self._positions.values() if position.symbol == symbol]
        normalized_tag = None if tag in (None, "") else tag
        if normalized_tag is not None:
            candidates = [position for position in candidates if position.tag == normalized_tag]
        if strategy_version is not None:
            candidates = [position for position in candidates if position.strategy_version == strategy_version]
        if chain_id is not None:
            candidates = [position for position in candidates if position.chain_id == chain_id]

        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        raise ValueError(
            "Multiple open positions match the requested lookup; provide strategy_version and tag to disambiguate"
        )

    def get_positions(
        self,
        tag: str | None = None,
        strategy_version: str | None = None,
        chain_id: str | None = None,
    ) -> list[Position]:
        """Return open positions matching structured bucket fields."""
        return [
            position
            for position in self._positions.values()
            if _matches_bucket_fields(position, tag=tag, strategy_version=strategy_version, chain_id=chain_id)
        ]

    def get_aggregate_exposure(self) -> float:
        """Return absolute notional exposure across all open positions."""
        return sum(abs(position.current_price * position.size) for position in self._positions.values())

    def get_pnl_by_bucket(self) -> dict[PositionBucketKey, float]:
        """Return unrealized PnL keyed by structured position bucket."""
        return {position.bucket_key(): position.unrealized_pnl for position in self._positions.values()}

    def record_intent_outcome(self, outcome: IntentOutcome) -> None:
        """Record an intent outcome for inclusion in the next snapshot."""
        self._last_intents.append(outcome)

    def record_order_audit(self, record: OrderRecord) -> None:
        """Append a durable order audit row for result persistence."""
        self._audit_orders.append(record)

    @property
    def audit_orders(self) -> list[OrderRecord]:
        """Run-scoped order audit rows accumulated for BacktestResult construction."""
        return list(self._audit_orders)

    @property
    def audit_fills(self) -> list[FillRecord]:
        """Run-scoped fill audit rows accumulated for BacktestResult construction."""
        return list(self._audit_fills)

    def result_equity_curve(self, start: datetime, end: datetime) -> list[EquityCurvePoint]:
        """Return serialized equity points inside the requested result window."""
        return [point for point in self._equity_curve if start <= point.timestamp <= end]

    def _record_fill_snapshot(self, fill: FillResult, order_intent: OrderIntent) -> None:
        """Capture a fill event with symbol and tag context from its order intent."""
        bucket_key = self._bucket_key_from_order_intent(order_intent)
        order_id = _coerce_uuid(fill.order_id)
        self._recent_fills.append(
            FillSnapshot(
                order_id=fill.order_id or "",
                symbol=order_intent.symbol,
                direction=fill.direction,
                quantity=fill.quantity,
                fill_price=fill.fill_price,
                commission=fill.commission,
                slippage_bps=fill.slippage_cost_bps,
                occurred_at=fill.timestamp,
                strategy_version=bucket_key.strategy_version,
                chain_id=bucket_key.chain_id,
                tag=bucket_key.tag,
            )
        )
        self._audit_fills.append(
            FillRecord(
                fill_id=uuid.uuid4(),
                order_id=order_id,
                timestamp=fill.timestamp,
                fill_price=fill.fill_price,
                quantity=fill.quantity,
                commission=fill.commission,
                financing_fee=fill.financing_fee,
                slippage_bps=fill.slippage_cost_bps,
                filled_at=fill.timestamp,
            )
        )

    @staticmethod
    def _bucket_key_from_order_intent(
        order_intent: OrderIntent,
        *,
        symbol: str | None = None,
    ) -> PositionBucketKey:
        """Build the structured portfolio bucket key for an intent or raise on missing lineage."""
        expected_symbol = order_intent.symbol if symbol is None else symbol
        if expected_symbol != order_intent.symbol:
            raise ValueError("symbol must match order_intent.symbol for portfolio bucketing")
        if order_intent.strategy_version is None:
            raise ValueError("OrderIntent.strategy_version is required for portfolio bucketing")
        return PositionBucketKey(
            symbol=expected_symbol,
            strategy_version=order_intent.strategy_version,
            chain_id=order_intent.chain_id,
            tag=order_intent.tag,
        )

    @staticmethod
    def _pos_key(bucket_key: PositionBucketKey) -> str:
        """Internal key derived from the structured bucket fields."""
        chain_component = bucket_key.chain_id or ""
        return f"{bucket_key.symbol}::{chain_component}::{bucket_key.strategy_version}::{bucket_key.tag}"

    def _position_market_value(self) -> float:
        """Return signed market value across all open positions."""
        return sum(
            pos.current_price * pos.size if pos.direction == "LONG" else -pos.current_price * pos.size
            for pos in self._positions.values()
        )

    def _trim_equity_curve(self, request: ExecutionConfig) -> list[EquityCurvePoint]:
        """Return serialized equity points inside the requested result window."""
        if request.start_date is None or request.end_date is None:
            return list(self._equity_curve)
        return self.result_equity_curve(request.start_date, request.end_date)

    def _result_trades(self, start: datetime, end: datetime) -> list[Trade]:
        """Return closed trades whose realization timestamp falls inside the result window."""
        return [trade for trade in self._trade_history if start <= trade.closed_at <= end]

    def _binding_ids(self, bindings: VersionBindings | object) -> VersionBindings:
        """Extract ID-only bindings from either VersionBindings or a resolved binding object."""
        if isinstance(bindings, VersionBindings):
            return bindings
        candidate = getattr(bindings, "ids", None)
        if isinstance(candidate, VersionBindings):
            return candidate
        raise TypeError("bindings must be VersionBindings or expose VersionBindings via .ids")

    def _initial_cash_from_bindings(self, bindings: VersionBindings | object) -> float:
        """Extract resolved initial cash, falling back to the ledger's initial cash."""
        candidate = getattr(bindings, "initial_cash", self._cash.initial_cash)
        if isinstance(candidate, int | float):
            return float(candidate)
        return self._cash.initial_cash


def _coerce_uuid(value: str | UUID | None) -> UUID:
    """Return a UUID for audit linkage, generating one when no UUID-like value exists."""
    if isinstance(value, UUID):
        return value
    if value:
        try:
            return UUID(value)
        except ValueError:
            pass
    return uuid.uuid4()


def _matches_bucket_fields(
    value: Any,
    *,
    tag: str | None,
    strategy_version: str | None,
    chain_id: str | None,
) -> bool:
    if tag is not None and value.tag != tag:
        return False
    if strategy_version is not None and value.strategy_version != strategy_version:
        return False
    return not (chain_id is not None and value.chain_id != chain_id)


def _signed_position_value(position: Position) -> float:
    value = position.current_price * position.size
    return value if position.direction == "LONG" else -value
