# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Persistence boundary for live and paper orders and fills."""

from __future__ import annotations

from datetime import timedelta
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

from cadlag_ce.core.broker_types import BrokerDeal, BrokerOrderResult
from cadlag_ce.core.domain import FillRecord, OHLCVBar, OrderIntent, OrderRecord
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.order_identity import extract_magic_number

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    import asyncpg

    from cadlag_ce.core.protocols import OrderGateway
    from cadlag_ce.registry.registry import Registry

__all__ = [
    "EXTERNAL_CLOSE_FILL_PREFIX",
    "INTERNAL_OFFSET_FILL_PREFIX",
    "LiveOrderPersister",
    "external_close_fill_id",
    "internal_offset_fill_id",
]


EXTERNAL_CLOSE_FILL_PREFIX = "external-close:"
INTERNAL_OFFSET_FILL_PREFIX = "internal-offset:"

# A deal carries the broker's own clock, or the open of the bar that filled it for the in-process simulated broker, so
# it can be stamped earlier than the row of its order. The deal read starts this far before the session's first order.
_DEAL_LOOKBACK = timedelta(days=1)

_ORDER_STATUSES = frozenset(
    {
        "PENDING",
        "SUBMITTED",
        "PARTIALLY_FILLED",
        "FILLED",
        "CANCELLED",
        "REJECTED",
        "EXPIRED",
    }
)


class LiveOrderPersister:
    """Persist live and paper order/fill rows for runtime sessions."""

    def __init__(self, registry: Registry | asyncpg.Pool) -> None:
        self._pool = cast("asyncpg.Pool", getattr(registry, "pool", registry))

    async def persist_order(
        self,
        intent: OrderIntent,
        result: OrderResult | BrokerOrderResult,
        session_id: UUID,
    ) -> UUID:
        """Persist or update one order row and return its identifier."""
        async with self._pool.acquire() as conn:
            return await self._insert_order(conn, intent, result, session_id)

    async def _insert_order(
        self,
        conn: asyncpg.Connection,
        intent: OrderIntent,
        result: OrderResult | BrokerOrderResult,
        session_id: UUID,
    ) -> UUID:
        strategy_version_id = _strategy_version_id(intent)
        client_order_id = _client_order_id(result)
        status = _canonical_order_status(result)
        quantity = _submitted_quantity(intent, result)
        broker_order_id = _broker_order_id(result)
        magic_number = extract_magic_number(client_order_id)

        row = await conn.fetchrow(
            """
            INSERT INTO orders (
                session_id,
                strategy_version_id,
                chain_id,
                symbol,
                direction,
                quantity,
                order_type,
                price,
                stop_loss,
                client_order_id,
                broker_order_id,
                magic_number,
                status,
                tag
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8,
                $9, $10, $11, $12, $13, $14
            )
            ON CONFLICT (client_order_id) DO UPDATE
            SET session_id = EXCLUDED.session_id,
                strategy_version_id = EXCLUDED.strategy_version_id,
                chain_id = EXCLUDED.chain_id,
                symbol = EXCLUDED.symbol,
                direction = EXCLUDED.direction,
                quantity = EXCLUDED.quantity,
                order_type = EXCLUDED.order_type,
                price = EXCLUDED.price,
                stop_loss = EXCLUDED.stop_loss,
                broker_order_id = EXCLUDED.broker_order_id,
                magic_number = EXCLUDED.magic_number,
                status = EXCLUDED.status,
                tag = EXCLUDED.tag,
                updated_at = now()
            RETURNING id
            """,
            session_id,
            strategy_version_id,
            intent.chain_id,
            intent.symbol,
            intent.direction,
            quantity,
            intent.order_type,
            intent.limit_price,
            intent.stop_loss,
            client_order_id,
            broker_order_id,
            magic_number,
            status,
            intent.tag,
        )
        return cast("UUID", row["id"])

    async def persist_fill(self, order_id: UUID, deal: BrokerDeal) -> UUID:
        """Persist or update one broker deal as a fill row, and bring its order's status up to date with it."""
        return await self._record_fill(
            order_id=order_id,
            broker_fill_id=deal.deal_id,
            fill_price=deal.price,
            fill_size=deal.quantity,
            commission=deal.commission,
            slippage=_slippage_from_payload(deal.raw_payload),
            filled_at=deal.executed_at,
        )

    async def persist_paper_fill(
        self,
        order_id: UUID,
        result: OrderResult,
        intent: OrderIntent,
        bar: OHLCVBar,
        *,
        slippage_bps: float,
    ) -> UUID:
        """Persist an immediate paper fill from an adapter result, with the slippage its adapter applied."""
        _ = intent
        fill_price = result.fill_price
        if fill_price is None:
            raise ValueError("paper fill result requires fill_price")
        fill_size = result.filled_quantity if result.filled_quantity > 0 else result.quantity
        return await self._record_fill(
            order_id=order_id,
            broker_fill_id=_paper_broker_fill_id(order_id),
            fill_price=fill_price,
            fill_size=fill_size,
            commission=result.commission,
            slippage=slippage_bps,
            filled_at=bar.timestamp,
        )

    async def mark_order_cancelled(self, order_id: UUID) -> None:
        """Set an order's status to ``CANCELLED``; the fills it already has stay."""
        async with self._pool.acquire() as conn:
            status = await conn.execute(
                "UPDATE orders SET status = 'CANCELLED', updated_at = now() WHERE id = $1",
                order_id,
            )
        if status.endswith(" 0"):
            raise ValueError(f"order not found: {order_id}")

    async def persist_external_close(
        self,
        order_id: UUID,
        quantity: float,
        price: float,
        closed_at: datetime,
    ) -> UUID:
        """Persist the one fill of a position part closed outside the platform and fill its order.

        The fill carries no commission and no slippage, and its ``broker_fill_id`` is
        ``external-close:<order id>``. Its order has no broker order id, so broker reconciliation never matches it.
        """
        return await self._record_fill(
            order_id=order_id,
            broker_fill_id=external_close_fill_id(order_id),
            fill_price=price,
            fill_size=quantity,
            commission=0.0,
            slippage=0.0,
            filled_at=closed_at,
        )

    async def persist_internal_offsets(
        self,
        session_id: UUID,
        legs: Sequence[tuple[OrderIntent, OrderResult]],
    ) -> list[UUID]:
        """Persist the legs of position parts that offset each other, all or none, and return their order IDs.

        Each leg is a filled order with no broker order id and one fill, from the result's quantity, price and
        time, with no commission and no slippage and ``broker_fill_id`` ``internal-offset:<order id>``. Its order
        has no broker order id, so broker reconciliation never matches it. A failure leaves none of the legs.
        """
        order_ids: list[UUID] = []
        async with self._pool.acquire() as conn, conn.transaction():
            for intent, result in legs:
                order_id = await self._insert_order(conn, intent, result, session_id)
                await self._insert_fill(
                    conn,
                    order_id=order_id,
                    broker_fill_id=internal_offset_fill_id(order_id),
                    fill_price=result.fill_price if result.fill_price is not None else 0.0,
                    fill_size=result.filled_quantity,
                    commission=0.0,
                    slippage=0.0,
                    filled_at=result.timestamp,
                )
                await self._set_status_from_fills(conn, order_id)
                order_ids.append(order_id)
        return order_ids

    async def reconcile_fills(self, session_id: UUID, gateway: OrderGateway) -> set[str]:
        """Persist newly reported broker fills for a session.

        The broker's deals are read from shortly before the session's first broker order, not from the start of
        the broker's default history window.
        """
        orders = await self.get_orders_by_session(session_id)
        broker_orders = [(order.broker_order_id, order) for order in orders if order.broker_order_id is not None]
        if not broker_orders:
            return set()

        existing = await self._existing_broker_fill_ids(session_id)
        newly_persisted: set[str] = set()
        since = min(order.created_at for _, order in broker_orders) - _DEAL_LOOKBACK
        order_ids = {broker_id: order.order_id for broker_id, order in broker_orders}
        for deal in await gateway.get_deals(from_date=since, broker_order_ids=set(order_ids)):
            order_id = order_ids.get(deal.broker_order_id)
            if order_id is None or deal.deal_id in existing or deal.deal_id in newly_persisted:
                continue
            await self.persist_fill(order_id, deal)
            newly_persisted.add(deal.deal_id)
        return newly_persisted

    async def get_orders_by_session(self, session_id: UUID) -> list[OrderRecord]:
        """Return persisted orders for one runtime session."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id,
                       session_id,
                       strategy_version_id,
                       chain_id,
                       symbol,
                       direction,
                       quantity,
                       order_type,
                       price,
                       stop_loss,
                       client_order_id,
                       broker_order_id,
                       magic_number,
                       status,
                       tag,
                       created_at,
                       updated_at
                FROM orders
                WHERE session_id = $1
                ORDER BY created_at ASC, id ASC
                """,
                session_id,
            )
        return [_order_record(row) for row in rows]

    async def get_fills_by_session(self, session_id: UUID) -> list[FillRecord]:
        """Return persisted fills for all orders in one runtime session."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT f.id,
                       f.order_id,
                       f.broker_fill_id,
                       f.fill_price,
                       f.fill_size,
                       f.commission,
                       f.slippage,
                       f.filled_at
                FROM fills f
                JOIN orders o ON o.id = f.order_id
                WHERE o.session_id = $1
                ORDER BY f.filled_at ASC, f.id ASC
                """,
                session_id,
            )
        return [_fill_record(row) for row in rows]

    async def _set_status_from_fills(self, conn: asyncpg.Connection, order_id: UUID) -> str:
        row = await conn.fetchrow(
            """
            SELECT o.quantity,
                   o.status,
                   COALESCE(SUM(ABS(f.fill_size)), 0)::double precision AS filled_quantity
            FROM orders o
            LEFT JOIN fills f ON f.order_id = o.id
            WHERE o.id = $1
            GROUP BY o.id, o.quantity, o.status
            """,
            order_id,
        )
        if row is None:
            raise ValueError(f"order not found: {order_id}")
        order_quantity = float(row["quantity"])
        filled_quantity = float(row["filled_quantity"])
        if filled_quantity + 1e-12 >= order_quantity:
            status = "FILLED"
        elif row["status"] == "CANCELLED":
            # A late partial fill never turns a cancelled order back into a working one.
            status = "CANCELLED"
        else:
            status = "PARTIALLY_FILLED"
        await conn.execute(
            "UPDATE orders SET status = $2, updated_at = now() WHERE id = $1",
            order_id,
            status,
        )
        return status

    async def _record_fill(
        self,
        *,
        order_id: UUID,
        broker_fill_id: str,
        fill_price: float,
        fill_size: float,
        commission: float,
        slippage: float,
        filled_at: Any,
    ) -> UUID:
        """Write a fill and its order's status in one transaction.

        A cancel that cuts the write short leaves neither, so a fill is never recorded under an order whose status
        still says it is open.
        """
        async with self._pool.acquire() as conn, conn.transaction():
            # Writers of one order's fills run one at a time, so each computes the status from every fill recorded.
            await conn.execute("SELECT 1 FROM orders WHERE id = $1 FOR UPDATE", order_id)
            fill_id = await self._insert_fill(
                conn,
                order_id=order_id,
                broker_fill_id=broker_fill_id,
                fill_price=fill_price,
                fill_size=fill_size,
                commission=commission,
                slippage=slippage,
                filled_at=filled_at,
            )
            await self._set_status_from_fills(conn, order_id)
            return fill_id

    async def _insert_fill(
        self,
        conn: asyncpg.Connection,
        *,
        order_id: UUID,
        broker_fill_id: str,
        fill_price: float,
        fill_size: float,
        commission: float,
        slippage: float,
        filled_at: Any,
    ) -> UUID:
        # A broker's fill ID repeats across accounts, so it names a fill within its order only, and a repeat
        # never moves a fill to another order.
        row = await conn.fetchrow(
            """
            INSERT INTO fills (
                order_id,
                broker_fill_id,
                fill_price,
                fill_size,
                commission,
                slippage,
                filled_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            ON CONFLICT (order_id, broker_fill_id) DO UPDATE
            SET fill_price = EXCLUDED.fill_price,
                fill_size = EXCLUDED.fill_size,
                commission = EXCLUDED.commission,
                slippage = EXCLUDED.slippage,
                filled_at = EXCLUDED.filled_at
            RETURNING id
            """,
            order_id,
            broker_fill_id,
            fill_price,
            fill_size,
            commission,
            slippage,
            filled_at,
        )
        return cast("UUID", row["id"])

    async def _existing_broker_fill_ids(self, session_id: UUID) -> set[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT f.broker_fill_id
                FROM fills f
                JOIN orders o ON o.id = f.order_id
                WHERE o.session_id = $1
                  AND f.broker_fill_id IS NOT NULL
                """,
                session_id,
            )
        return {cast("str", row["broker_fill_id"]) for row in rows}


def _strategy_version_id(intent: OrderIntent) -> UUID:
    if intent.strategy_version is None:
        raise ValueError("OrderIntent.strategy_version must be stamped before order persistence")
    try:
        return UUID(intent.strategy_version)
    except ValueError as exc:
        raise ValueError("OrderIntent.strategy_version must be a UUID string before order persistence") from exc


def _client_order_id(result: OrderResult | BrokerOrderResult) -> str | None:
    client_order_id = result.client_order_id
    return client_order_id or None


def _broker_order_id(result: OrderResult | BrokerOrderResult) -> str | None:
    if isinstance(result, BrokerOrderResult):
        return result.broker_order_id or None
    return result.broker_order_id


def _submitted_quantity(intent: OrderIntent, result: OrderResult | BrokerOrderResult) -> float:
    if isinstance(result, OrderResult) and result.quantity > 0:
        return result.quantity
    return intent.quantity


def _canonical_order_status(result: OrderResult | BrokerOrderResult) -> str:
    status = result.status.upper() if isinstance(result, OrderResult) else _broker_status(result.status)
    if status not in _ORDER_STATUSES:
        raise ValueError(f"unsupported order status: {status!r}")
    return status


def _broker_status(status: str) -> str:
    normalized = status.strip().lower()
    if normalized in {"filled", "done"}:
        return "FILLED"
    if normalized in {"partial", "partially_filled", "partially-filled"}:
        return "PARTIALLY_FILLED"
    if normalized in {"rejected", "failed"}:
        return "REJECTED"
    if normalized in {"cancelled", "canceled"}:
        return "CANCELLED"
    if normalized == "expired":
        return "EXPIRED"
    if normalized in {"pending", "submitted", "accepted", "open", "placed"}:
        return "SUBMITTED"
    return "SUBMITTED"


def _paper_broker_fill_id(order_id: UUID) -> str:
    return f"paper:{order_id}"


def internal_offset_fill_id(order_id: UUID) -> str:
    """Return the ``broker_fill_id`` of an internal offset's one fill."""
    return f"{INTERNAL_OFFSET_FILL_PREFIX}{order_id}"


def external_close_fill_id(order_id: UUID) -> str:
    """Return the ``broker_fill_id`` of the fill that records a position part closed outside the platform."""
    return f"{EXTERNAL_CLOSE_FILL_PREFIX}{order_id}"


def _slippage_from_payload(payload: dict[str, Any]) -> float:
    value = payload.get("slippage", payload.get("slippage_bps", 0.0))
    if value is None:
        return 0.0
    return float(value)


def _order_record(row: asyncpg.Record) -> OrderRecord:
    price = cast("float | None", row["price"])
    return OrderRecord(
        order_id=cast("UUID", row["id"]),
        timestamp=cast("Any", row["created_at"]),
        symbol=cast("str", row["symbol"]),
        direction=cast("str", row["direction"]),
        quantity=float(row["quantity"]),
        order_type=cast("str", row["order_type"]),
        limit_price=price,
        status=cast("str", row["status"]),
        session_id=cast("UUID", row["session_id"]),
        strategy_version_id=cast("UUID", row["strategy_version_id"]),
        chain_id=cast("str | None", row["chain_id"]),
        tag=cast("str", row["tag"]),
        price=price,
        stop_loss=cast("float | None", row["stop_loss"]),
        client_order_id=cast("str | None", row["client_order_id"]),
        broker_order_id=cast("str | None", row["broker_order_id"]),
        magic_number=cast("int | None", row["magic_number"]),
        created_at=cast("Any", row["created_at"]),
        updated_at=cast("Any", row["updated_at"]),
    )


def _fill_record(row: asyncpg.Record) -> FillRecord:
    return FillRecord(
        fill_id=cast("UUID", row["id"]),
        order_id=cast("UUID", row["order_id"]),
        timestamp=cast("Any", row["filled_at"]),
        fill_price=float(row["fill_price"]),
        quantity=float(row["fill_size"]),
        commission=float(row["commission"] or 0.0),
        slippage_bps=float(row["slippage"] or 0.0),
        broker_fill_id=cast("str | None", row["broker_fill_id"]),
        filled_at=cast("Any", row["filled_at"]),
    )
