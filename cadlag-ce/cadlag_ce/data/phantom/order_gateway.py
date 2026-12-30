# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Phantom OrderGateway: stateful order matching against synthesized bars."""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from cadlag_ce.core.broker_types import (
    POSITION_MODEL_NETTING,
    BrokerAccountInfo,
    BrokerDeal,
    BrokerOrder,
    BrokerOrderCheckResult,
    BrokerOrderRequest,
    BrokerOrderResult,
    BrokerPosition,
)
from cadlag_ce.core.exceptions import BrokerConnectionError, BrokerError

if TYPE_CHECKING:
    from cadlag_ce.core.broker_types import BrokerBar
    from cadlag_ce.data.phantom.clock import PhantomClock
    from cadlag_ce.data.phantom.config import (
        PhantomBrokerConfig,
        PhantomInstrumentConfig,
    )


class PhantomOrderGateway:
    """OrderGateway backed by stateful in-memory order matching.

    Orders are matched against bars published on the shared PhantomClock.
    Supports market, limit, and stop orders with netting-mode position
    tracking, per-instrument commission, and margin bookkeeping.
    """

    CAPABILITY_KEY: str = "order_gateway"

    def __init__(self, config: PhantomBrokerConfig, clock: PhantomClock) -> None:
        self._config = config
        self._clock = clock
        self._connected: bool = False


        self._instruments: dict[str, PhantomInstrumentConfig] = {
            inst.symbol: inst for inst in config.get_instrument_configs()
        }

        # Order / position / deal state
        # Every accepted order, open or closed, with its latest status.
        self._orders: dict[str, BrokerOrder] = {}
        self._positions: dict[str, BrokerPosition] = {}
        self._deals: list[BrokerDeal] = []

        # Account seeded from config
        self._account = BrokerAccountInfo(
            account_id=config.account_id,
            broker="phantom",
            balance=config.initial_balance,
            equity=config.initial_balance,
            margin_used=0.0,
            margin_free=config.initial_balance,
            margin_level=0.0,
            currency=config.currency,
            leverage=config.leverage,
            trade_allowed=True,
            position_model=POSITION_MODEL_NETTING,
            environment="simulated",
        )

        # Subscribe to clock for each configured instrument
        for inst in config.get_instrument_configs():
            # Subscribe with "*" wildcard so the order matcher receives bars for
            # any interval that PhantomDataGateway publishes (M1, M5, H1, etc.).
            clock.subscribe(inst.symbol, "*", self._on_bar)

    # ------------------------------------------------------------------
    # Connection lifecycle
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Mark the gateway as connected (in-process, no-op)."""
        self._connected = True

    async def disconnect(self) -> None:
        """Mark the gateway as disconnected."""
        self._connected = False

    # ------------------------------------------------------------------
    # Order submission
    # ------------------------------------------------------------------

    async def submit_order(self, request: BrokerOrderRequest) -> BrokerOrderResult:
        """Accept an order and store it as pending for matching.

        With ``drop_submit_response`` set, the stored order's answer is lost: ``BrokerConnectionError`` is raised.
        """
        broker_order_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        broker_comment = request.broker_comment or request.execution_tag
        raw_payload = dict(request.raw_payload)
        if request.execution_tag:
            raw_payload.setdefault("execution_tag", request.execution_tag)

        order = BrokerOrder(
            broker_order_id=broker_order_id,
            client_order_id=request.client_order_id,
            symbol=request.symbol,
            side=request.side,
            order_type=request.order_type,
            quantity=request.quantity,
            filled_quantity=0.0,
            status="pending",
            created_at=now,
            price=request.price,
            stop_price=request.stop_price,
            broker_comment=broker_comment,
            raw_payload=raw_payload,
        )
        self._orders[broker_order_id] = order
        if self._config.drop_submit_response:
            raise BrokerConnectionError("the answer to the order was dropped (drop_submit_response)")

        return BrokerOrderResult(
            client_order_id=request.client_order_id,
            broker_order_id=broker_order_id,
            status="pending",
            filled_quantity=0.0,
            filled_price=0.0,
            broker_comment=broker_comment,
            raw_payload=raw_payload,
        )

    async def check_order(self, request: BrokerOrderRequest) -> BrokerOrderCheckResult:
        """Pre-trade check — always permissive (no margin enforcement)."""
        return BrokerOrderCheckResult(
            retcode=0,
            margin_required=0.0,
            margin_free=self._account.margin_free,
            balance_after=self._account.balance,
            comment="phantom ok",
        )

    async def cancel_order(self, broker_order_id: str) -> bool:
        """Cancel a pending order. Returns False if already filled or unknown."""
        order = self._orders.get(broker_order_id)
        if order is None:
            return False
        if order.status != "pending":
            return False
        self._orders[broker_order_id] = replace(order, status="cancelled")
        return True

    # ------------------------------------------------------------------
    # State queries
    # ------------------------------------------------------------------

    async def get_open_orders(self) -> list[BrokerOrder]:
        """Return all currently pending orders."""
        return [o for o in self._orders.values() if o.status == "pending"]

    async def resolve_order(self, client_order_id: str, since: datetime) -> BrokerOrder | None:
        """Look up one order by its full client order ID: an open one, or a closed one created since ``since``."""
        matches = [
            order
            for order in self._orders.values()
            if order.client_order_id == client_order_id and (order.status == "pending" or order.created_at >= since)
        ]
        if len(matches) > 1:
            raise BrokerError(f"at least two orders carry client order id {client_order_id!r}")
        return matches[0] if matches else None

    async def get_positions(self) -> list[BrokerPosition]:
        """Return all open positions (netting mode)."""
        return [p for p in self._positions.values() if p.quantity != 0.0]

    async def get_deals(
        self, from_date: datetime | None = None, broker_order_ids: set[str] | None = None
    ) -> list[BrokerDeal]:
        """Return deal history, optionally filtered by start date and broker order IDs."""
        return [
            deal
            for deal in self._deals
            if (from_date is None or deal.executed_at >= from_date)
            and (broker_order_ids is None or deal.broker_order_id in broker_order_ids)
        ]

    async def get_account(self) -> BrokerAccountInfo:
        """Return current account state."""
        return self._account

    # ------------------------------------------------------------------
    # Clock handler — order matching
    # ------------------------------------------------------------------

    async def _on_bar(self, bar: BrokerBar) -> None:
        """Match open orders against the incoming bar."""
        symbol = bar.symbol
        orders_to_fill: list[tuple[str, float]] = []

        # Snapshot order ids to tolerate mutation during iteration
        for order_id, order in list(self._orders.items()):
            if order.symbol != symbol or order.status != "pending":
                continue

            fill_price = self._match_order(order, bar)
            if fill_price is not None:
                orders_to_fill.append((order_id, fill_price))

        for order_id, fill_price in orders_to_fill:
            self._fill_order(order_id, self._orders[order_id], fill_price, bar.timestamp)

    def _match_order(self, order: BrokerOrder, bar: BrokerBar) -> float | None:
        """Determine if and at what price an order should fill against this bar."""
        otype = order.order_type
        side = order.side

        if otype == "market":
            # Market orders fill at next bar open (order created before this bar)
            return bar.open

        if otype == "limit":
            limit_price = order.price
            if limit_price is None:
                return None
            if side == "buy" and bar.low <= limit_price:
                return limit_price
            if side == "sell" and bar.high >= limit_price:
                return limit_price

        if otype == "stop":
            stop_price = order.stop_price
            if stop_price is None:
                return None
            if side == "buy" and bar.high >= stop_price:
                return stop_price
            if side == "sell" and bar.low <= stop_price:
                return stop_price

        return None

    def _fill_order(
        self,
        order_id: str,
        order: BrokerOrder,
        fill_price: float,
        fill_time: datetime,
    ) -> None:
        """Execute a fill: update order, position, deal, commission, account."""
        symbol = order.symbol
        qty = order.quantity
        side = order.side
        inst = self._instruments.get(symbol)

        # Compute commission
        commission = 0.0
        if inst is not None:
            commission = (fill_price * qty * inst.commission_rate) + (inst.commission_per_lot * qty / inst.lot_size)

        # Update order status
        filled_order = replace(order, filled_quantity=qty, status="filled")
        self._orders[order_id] = filled_order

        # Update position (netting mode)
        realized_pnl = self._update_position(symbol, side, qty, fill_price)

        # Record deal
        deal = BrokerDeal(
            deal_id=str(uuid.uuid4()),
            broker_order_id=order_id,
            symbol=symbol,
            side=side,
            quantity=qty,
            price=fill_price,
            commission=commission,
            profit=realized_pnl,
            executed_at=fill_time,
            broker_comment=order.broker_comment,
            raw_payload={**order.raw_payload, "broker_order_id": order_id},
        )
        self._deals.append(deal)

        # Update account
        self._account.balance -= commission
        self._account.balance += realized_pnl

        # Recompute margin
        self._recompute_margin()

    def _update_position(self, symbol: str, side: str, qty: float, fill_price: float) -> float:
        """Update netting position and return realized PnL."""
        pos = self._positions.get(symbol)
        signed_qty = qty if side == "buy" else -qty
        realized_pnl = 0.0

        if pos is None or pos.quantity == 0.0:
            # New position
            pos_side = "buy" if signed_qty > 0 else "sell"
            self._positions[symbol] = BrokerPosition(
                broker_order_id="",
                symbol=symbol,
                side=pos_side,
                quantity=abs(signed_qty),
                entry_price=fill_price,
                current_price=fill_price,
                unrealized_pnl=0.0,
            )
            return 0.0

        # Existing position
        current_signed_qty = pos.quantity if pos.side == "buy" else -pos.quantity
        new_signed_qty = current_signed_qty + signed_qty

        if (current_signed_qty > 0 and signed_qty > 0) or (current_signed_qty < 0 and signed_qty < 0):
            # Same direction — weighted average entry
            total_qty = abs(new_signed_qty)
            wavg = (abs(current_signed_qty) * pos.entry_price + abs(signed_qty) * fill_price) / total_qty
            self._positions[symbol] = BrokerPosition(
                broker_order_id="",
                symbol=symbol,
                side=pos.side,
                quantity=total_qty,
                entry_price=wavg,
                current_price=fill_price,
                unrealized_pnl=0.0,
            )
        elif abs(signed_qty) <= abs(current_signed_qty):
            # Partial or full close (reducing position)
            close_qty = abs(signed_qty)
            if pos.side == "buy":
                realized_pnl = close_qty * (fill_price - pos.entry_price)
            else:
                realized_pnl = close_qty * (pos.entry_price - fill_price)

            remaining = abs(current_signed_qty) - close_qty
            if remaining > 0.0:
                self._positions[symbol] = BrokerPosition(
                    broker_order_id="",
                    symbol=symbol,
                    side=pos.side,
                    quantity=remaining,
                    entry_price=pos.entry_price,
                    current_price=fill_price,
                    unrealized_pnl=0.0,
                )
            else:
                # Position fully closed
                self._positions[symbol] = BrokerPosition(
                    broker_order_id="",
                    symbol=symbol,
                    side=pos.side,
                    quantity=0.0,
                    entry_price=0.0,
                    current_price=0.0,
                    unrealized_pnl=0.0,
                )
        else:
            # Reversal: close current + open opposite
            close_qty = abs(current_signed_qty)
            if pos.side == "buy":
                realized_pnl = close_qty * (fill_price - pos.entry_price)
            else:
                realized_pnl = close_qty * (pos.entry_price - fill_price)

            # Open new position in opposite direction
            new_qty = abs(new_signed_qty)
            new_side = "buy" if new_signed_qty > 0 else "sell"
            self._positions[symbol] = BrokerPosition(
                broker_order_id="",
                symbol=symbol,
                side=new_side,
                quantity=new_qty,
                entry_price=fill_price,
                current_price=fill_price,
                unrealized_pnl=0.0,
            )

        return realized_pnl

    def _recompute_margin(self) -> None:
        """Recompute margin fields on the account from current positions."""
        margin_used = 0.0
        unrealized_pnl = 0.0

        for pos in self._positions.values():
            if pos.quantity == 0.0:
                continue
            inst = self._instruments.get(pos.symbol)
            margin_rate = inst.margin_rate if inst is not None else 1.0
            margin_used += pos.quantity * pos.entry_price * margin_rate

            # Unrealized PnL based on current price
            if pos.side == "buy":
                unrealized_pnl += pos.quantity * (pos.current_price - pos.entry_price)
            else:
                unrealized_pnl += pos.quantity * (pos.entry_price - pos.current_price)

        equity = self._account.balance + unrealized_pnl
        margin_free = equity - margin_used
        margin_level = (equity / margin_used * 100.0) if margin_used > 0 else 0.0

        self._account.equity = equity
        self._account.margin_used = margin_used
        self._account.margin_free = margin_free
        self._account.margin_level = margin_level
