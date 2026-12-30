# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Persistence boundary for live and paper orders and fills."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, cast
from uuid import UUID
from weakref import WeakValueDictionary

import structlog

from cadlag_ce.core.broker_types import BrokerDeal, BrokerOrderResult
from cadlag_ce.core.domain import FillRecord, OHLCVBar, OrderIntent, OrderRecord
from cadlag_ce.core.order_comment import matches_client_order_id
from cadlag_ce.core.order_fsm import (
    ALL_STATES,
    IN_DOUBT_STATES,
    WORKING_STATES,
    InvalidTransitionError,
    OrderStateMachine,
    OrderStatus,
)
from cadlag_ce.core.user_code import storable
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.adapters.broker_order_adapter import order_status_from_broker
from cadlag_ce.execution.order_identity import parse_client_order_id
from cadlag_ce.execution.session_ownership import owned_session, require_owned
from cadlag_ce.registry.audit import AuditLog

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Collection, Coroutine, Iterable, Sequence
    from datetime import datetime

    import asyncpg

    from cadlag_ce.core.broker_types import BrokerOrder
    from cadlag_ce.core.protocols import OrderGateway
    from cadlag_ce.registry.registry import Registry

__all__ = [
    "EXTERNAL_CLOSE_FILL_PREFIX",
    "INTERNAL_OFFSET_FILL_PREFIX",
    "NOT_RECEIVED",
    "DroppedOrder",
    "LiveOrderPersister",
    "LookupWrite",
    "OrderMemory",
    "SaveNotConfirmedError",
    "SavedDeals",
    "SessionDealQuery",
    "external_close_fill_id",
    "internal_offset_fill_id",
    "rejection_text",
    "run_to_its_end",
]

logger = structlog.get_logger(__name__)

_T = TypeVar("_T")


EXTERNAL_CLOSE_FILL_PREFIX = "external-close:"
INTERNAL_OFFSET_FILL_PREFIX = "internal-offset:"

# A deal carries the broker's own clock, or the open of the bar that filled it for the in-process simulated broker, so
# it can be stamped earlier than the row of its order. A session's first deal read starts this far before its first order.
_DEAL_LOOKBACK = timedelta(days=1)
# A broker can list a deal after a later one, so the next read starts this far before the latest saved one.
_DEAL_OVERLAP = timedelta(hours=1)

# Why an order was rejected, when the broker answered that it has no such order, and when it rejected the order without
# saying why.
NOT_RECEIVED = "not received by the broker"
_REJECTED_BY_THE_BROKER = "rejected by the broker"

_FILL_TOLERANCE = 1e-12
# How far the recorded fills of an order may stay behind a reported quantity and still reach it.
_REPORT_TOLERANCE = 1e-9

# How long one check waits for the database to say whether a commit without a reply was applied.
_COMMIT_CHECK_SECONDS = 1.0
_COMMIT_POLL_SECONDS = 0.05

_ORDER_COLUMNS = """
    o.id,
    o.session_id,
    o.strategy_version_id,
    o.chain_id,
    o.symbol,
    o.direction,
    o.quantity,
    o.order_type,
    o.price,
    o.stop_loss,
    o.client_order_id,
    o.broker_order_id,
    o.broker_metadata,
    o.status,
    o.tag,
    o.created_at,
    o.updated_at
"""

# The transaction that last wrote the row. A row lock leaves it, so it tells whether the row changed since it was read.
_ORDER_REVISION = "o.xmin::text::bigint AS revision"


@dataclass(frozen=True)
class SessionDealQuery:
    """What to ask the broker for to read a session's deals: its broker order IDs and the start of the window."""

    since: datetime
    broker_order_ids: frozenset[str]


@dataclass(frozen=True)
class SavedDeals:
    """What one pass over the broker's deals did: the deal IDs it newly saved, and the deals it held back unsaved."""

    new_ids: set[str]
    held_deals: tuple[BrokerDeal, ...]


@dataclass(frozen=True)
class LookupWrite:
    """The committed result of what an ask wrote on its order: its status before and after, and the order as saved."""

    previous: str
    committed: str
    order: OrderRecord
    # True when the row had changed since the ask started, so the answer decided nothing.
    stale: bool = False



@dataclass(frozen=True)
class _RowState:
    """What an ask is about: an order's status and broker order ID, and the revision its row had when it was read."""

    status: str
    broker_order_id: str | None
    revision: int


class SaveNotConfirmedError(RuntimeError):
    """The database did not say whether a change was saved.

    The persister keeps the change and finishes it once the database answers. Until then nothing may be decided on
    what it may have changed. ``when_saved()`` adds what is to be done once if the change turns out to be saved.
    """

    def __init__(self, session_ids: Collection[UUID], save: _Write | None = None) -> None:
        self.session_ids = tuple(sorted(session_ids))
        self._save = save
        names = ", ".join(str(session_id) for session_id in self.session_ids)
        super().__init__(f"the database did not confirm a saved change of session {names}")

    def when_saved(self, call: Callable[[], None]) -> None:
        """Have ``call`` made once when the change turns out to be saved, and never when it was not."""
        if self._save is not None:
            self._save.committed.append(call)



@dataclass(frozen=True)
class DroppedOrder:
    """A saved closing order that was not sent because another order appeared, until its rejection is saved."""

    session_id: UUID
    intent: OrderIntent
    result: OrderResult


class OrderMemory:
    """What this process knows about live orders and the records do not hold yet.

    It belongs to no chain, close-out or caller, so what one of them learned is still known when another one acts.
    """



    def __init__(self, report_advanced: Callable[[str], None] | None = None) -> None:
        # Told the client order ID of an order whose reported quantity rises, since its session's book shows it.
        self._report_advanced = report_advanced
        # The highest filled quantity that the broker reported, by client order ID, until the recorded fills reach it.
        self._reported: dict[str, float] = {}
        # The deals that a read of a session returned and that are not known to be saved, by session and deal ID.
        self._unsaved_deals: dict[UUID, dict[str, BrokerDeal]] = {}
        # The orders that became unresolved while their session could trade, each with its session and the reason that
        # its pause stores, until the pause that this asks for is made. The session starts no send meanwhile.
        self._awaiting_pause: dict[UUID, tuple[UUID, str]] = {}
        # The late orders whose broker order ID is not saved yet, by the ID of their row.
        self.unsaved_tickets: dict[UUID, tuple[OrderRecord, str]] = {}
        # The other orders whose cancel the broker accepted for a close-out, or refused with the order gone from its list,
        # each with its session and broker order ID. They stay: a list that shows one open again ends its proof.
        self.awaiting_proof: dict[UUID, tuple[UUID, str]] = {}
        # The late orders and the cancelled ones whose deals are proven complete.
        self.proven: set[UUID] = set()
        self.dropped: dict[UUID, DroppedOrder] = {}

    def report(self, client_order_id: str | None, quantity: float) -> None:
        """Note the filled quantity that the broker reports for an order; a lower one than before changes nothing."""
        if client_order_id and quantity > self._reported.get(client_order_id, 0.0):
            self._reported[client_order_id] = quantity
            if self._report_advanced is not None:
                self._report_advanced(client_order_id)

    def reported(self, order: OrderRecord) -> float:
        """Return the filled quantity that is reported for an order; ``FILLED`` reports its whole quantity."""
        whole = order.quantity if order.status.upper() == OrderStatus.FILLED else 0.0
        return max(whole, self._reported.get(order.client_order_id or "", 0.0))

    def forget_report(self, client_order_id: str | None) -> None:
        """Drop the report of an order that can never be asked about again."""
        self._reported.pop(client_order_id or "", None)

    def note_read(self, session_id: UUID, deals: Iterable[BrokerDeal]) -> dict[str, BrokerDeal]:
        """Keep deals that were read until they are saved, and return all that are kept for the session.

        The next read of the session starts from its latest saved deal, which can be later than one of these.
        """
        kept = self._unsaved_deals.setdefault(session_id, {})
        kept.update({deal.deal_id: deal for deal in deals})
        return kept

    def await_pause(self, session_id: UUID, order_id: UUID, reason: str) -> None:
        """Note an order that became unresolved: its session starts no send until it is paused or the order is known.

        ``reason`` says why the outcome is not known, for whoever pauses the session first.
        """
        self._awaiting_pause[order_id] = (session_id, reason)

    def awaiting_pause(self, session_id: UUID) -> set[UUID]:
        """Return the session's unresolved orders that it has not been paused for yet."""
        return {order_id for order_id, (owner, _) in self._awaiting_pause.items() if owner == session_id}

    def pause_reason(self, order_id: UUID) -> str | None:
        """Return the reason noted with an unresolved order, or ``None`` when no pause is awaited for it."""
        awaited = self._awaiting_pause.get(order_id)
        return None if awaited is None else awaited[1]

    def pause_settled(self, order_id: UUID) -> None:
        """Note that the pause for an unresolved order is made, or not needed any more."""
        self._awaiting_pause.pop(order_id, None)

    def await_proof(self, order: OrderRecord, broker_order_id: str) -> None:
        """Note an order that a close-out cancelled or tried to cancel: its deals have to be proven complete."""
        if order.session_id is not None:
            self.awaiting_proof[order.order_id] = (order.session_id, broker_order_id)
            self.proven.discard(order.order_id)

    def lacks_proof(self, order_id: UUID) -> bool:
        """Return whether a close-out cancelled or tried to cancel an order whose deals are not proven complete."""
        return order_id in self.awaiting_proof and order_id not in self.proven

    def filled_with_no_deal(self, orders: Iterable[OrderRecord], fills: Iterable[FillRecord]) -> list[OrderRecord]:
        """Return the orders whose recorded fills fall short of what the broker reported, and drop reached reports.

        An order with no broker order ID is left out: no read can find its deals, and an external close or an internal
        offset has its fill written with it.
        """
        filled: dict[UUID, float] = {}
        for fill in fills:
            filled[fill.order_id] = filled.get(fill.order_id, 0.0) + abs(fill.quantity)
        short: list[OrderRecord] = []
        for order in orders:
            if order.broker_order_id is None:
                continue
            if filled.get(order.order_id, 0.0) + _REPORT_TOLERANCE < self.reported(order):
                short.append(order)
            else:
                self.forget_report(order.client_order_id)
        return short


class _BookOfSession(Protocol):
    """The part of a portfolio book that holds one session, as a write of the session's records has to tell it."""

    def begin_write(self) -> None: ...

    def end_write(self, *, changed: bool) -> None: ...

    def owe_repair(self) -> None: ...


@dataclass(eq=False)
class _Write:
    """One transaction, the sessions it writes to and the status moves written in it.

    The moves are logged once it is committed. ``committed`` are called after the log, in the part of the commit that no
    cancellation cuts short, or once the database confirms a commit whose reply was lost.
    """

    conn: asyncpg.Connection
    books: WeakValueDictionary[UUID, _BookOfSession] = field(default_factory=WeakValueDictionary)
    session_ids: set[UUID] = field(default_factory=set)
    open_books: list[_BookOfSession] = field(default_factory=list)
    moves: list[tuple[UUID, str, str, bool]] = field(default_factory=list)
    saves_a_fill: bool = False
    committed: list[Callable[[], None]] = field(default_factory=list)
    transaction_id: str | None = None

    def touch(self, session_id: UUID | None) -> None:
        """Note a session that is written to, before the write: no view of its book is taken until the end."""
        if session_id is None or session_id in self.session_ids:
            return
        self.session_ids.add(session_id)
        book = self.books.get(session_id)
        if book is not None:
            book.begin_write()
            self.open_books.append(book)

    def leave_books(self, *, changed: bool) -> None:
        """Let views be taken again, after the repair that a change asks for."""
        while self.open_books:
            self.open_books.pop().end_write(changed=changed)


class LiveOrderPersister:
    """Persist live and paper order/fill rows for runtime sessions."""

    def __init__(self, registry: Registry | asyncpg.Pool) -> None:
        self._pool = cast("asyncpg.Pool", getattr(registry, "pool", registry))
        self._fsm = OrderStateMachine()
        self._memory = OrderMemory(self._owe_repair_for_report)
        # The writes whose commit got no reply, until the database says what became of them.
        self._unconfirmed: list[_Write] = []
        self._books: WeakValueDictionary[UUID, _BookOfSession] = WeakValueDictionary()

    def _share_book(self, session_id: UUID, book: _BookOfSession) -> None:
        """Tell the book that holds a session of every write to the session's records, whoever makes it."""
        self._books[session_id] = book


    def _owe_repair_for_report(self, client_order_id: str) -> None:
        """Have the book that shows an order brought up to date with the quantity that the broker now reports for it."""
        identity = parse_client_order_id(client_order_id)
        book = None if identity is None else self._books.get(identity.session_id)
        if book is not None:
            book.owe_repair()



    @asynccontextmanager
    async def _writing(self) -> AsyncIterator[_Write]:
        """Open a transaction, commit it when the block ends, and only then log the moves written in it.

        A block that raises or is cancelled is rolled back and logs nothing. A cancellation that arrives during the
        commit takes effect after it, so a move that was saved is always logged. A commit that gets no reply is checked
        with the database: one that was applied ends as any other, one that was not raises its error, and one that
        cannot be told raises ``SaveNotConfirmedError`` and is kept.
        """
        conn = await self._pool.acquire()
        write = _Write(conn, self._books)
        try:
            transaction = conn.transaction()
            await transaction.start()
            try:
                yield write
                write.transaction_id = await conn.fetchval("SELECT pg_current_xact_id_if_assigned()::text")
            except BaseException:
                await transaction.rollback()
                raise
        except BaseException:
            write.leave_books(changed=False)
            await self._pool.release(conn)
            raise
        await run_to_its_end(self._commit(transaction, write))

    async def _commit(self, transaction: asyncpg.transaction.Transaction, write: _Write) -> None:
        try:
            await transaction.commit()
        except Exception as exc:
            # The failed connection goes back first: the pool can have no other one for the check.
            with suppress(Exception):
                await self._pool.release(write.conn, timeout=_COMMIT_CHECK_SECONDS)
            if write.transaction_id is None:
                write.leave_books(changed=False)
                raise
            self._unconfirmed.append(write)
            saved = await self._confirm(write)
            if saved is None:
                # A repair is owed, and it fails for as long as the database does not answer.
                write.leave_books(changed=True)
                raise SaveNotConfirmedError(write.session_ids, write) from exc
            if not saved:
                raise
            return
        try:
            self._finish(write)
        finally:
            await self._pool.release(write.conn)

    def _finish(self, write: _Write) -> None:
        """Do what follows from a write that is saved: its log, what its callers asked for, and what its books owe."""
        try:
            for order_id, current, target, late_fill in write.moves:
                self._fsm.transition(current, target, str(order_id), late_fill=late_fill)
            for call in write.committed:
                call()
        finally:
            write.leave_books(changed=bool(write.moves) or write.saves_a_fill)

    async def _confirm(self, write: _Write) -> bool | None:
        """Ask what became of an unconfirmed write and finish it, once; ``None`` when the database cannot tell."""
        saved = await self._was_committed(str(write.transaction_id))
        if saved is None:
            return None
        if write in self._unconfirmed:
            self._unconfirmed.remove(write)
            if saved:
                self._finish(write)
            else:
                write.leave_books(changed=False)
        return saved

    async def _confirm_saves(self, session_ids: Collection[UUID]) -> UUID | None:
        """Finish the unconfirmed writes of the sessions; return a session with one that stays unknown, or ``None``."""
        for write in list(self._unconfirmed):
            touched = write.session_ids.intersection(session_ids)
            if touched and await self._confirm(write) is None:
                return min(touched)
        return None

    async def _was_committed(self, transaction_id: str) -> bool | None:
        """Return whether the server committed a transaction, or ``None`` when that cannot be told in the time."""
        loop = asyncio.get_running_loop()
        ends_at = loop.time() + _COMMIT_CHECK_SECONDS
        try:
            async with asyncio.timeout_at(ends_at), self._pool.acquire() as conn:
                try:
                    while True:
                        status = await conn.fetchval("SELECT pg_xact_status($1::text::xid8)", transaction_id)
                        # The server can still be committing after the client lost the connection.
                        if status != "in progress" or loop.time() + _COMMIT_POLL_SECONDS >= ends_at:
                            break
                        await asyncio.sleep(_COMMIT_POLL_SECONDS)
                except (Exception, asyncio.CancelledError):
                    # The connection's return would wait, past the limit, for a silent server.
                    conn.terminate()
                    raise
        except Exception:
            logger.warning("live_order_persister.commit_check_failed", exc_info=True)
            return None
        return {"committed": True, "aborted": False}.get(str(status))

    async def persist_pending_order(self, intent: OrderIntent, client_order_id: str, session_id: UUID) -> UUID:
        """Save a live order that is about to be sent as ``PENDING``, commit it, and return its identifier.

        ``intent.quantity`` is the quantity that will be sent. The row has no broker order ID until the broker
        answers. A client order ID that is already saved raises ``ValueError`` and writes nothing.
        """
        async with self._writing() as write:
            order_id = await self._insert_row(
                write,
                intent,
                session_id,
                client_order_id=client_order_id,
                broker_order_id=None,
                quantity=intent.quantity,
                status=OrderStatus.PENDING,
                rejection=None,
            )
        if order_id is None:
            raise ValueError(f"an order is already saved under client order id {client_order_id!r}")
        return order_id

    async def persist_order(
        self,
        intent: OrderIntent,
        result: OrderResult | BrokerOrderResult,
        session_id: UUID,
    ) -> UUID:
        """Persist or update one order row and return its identifier.

        An order saved before under the same client order ID takes the result: its broker order ID, its quantity and
        its status, which is checked as a move from the saved one. A rejected order keeps its row, with the reason in
        ``broker_metadata``. A result under another broker order ID than the saved one raises ``ValueError``.
        """
        async with self._writing() as write:
            return await self._insert_order(write, intent, result, session_id)

    async def _insert_order(
        self,
        write: _Write,
        intent: OrderIntent,
        result: OrderResult | BrokerOrderResult,
        session_id: UUID,
    ) -> UUID:
        conn = write.conn
        client_order_id = _client_order_id(result)
        status = _canonical_order_status(result)
        quantity = _submitted_quantity(intent, result)
        broker_order_id = _broker_order_id(result)
        rejection = None
        if status == OrderStatus.REJECTED:
            text = result.error_message if isinstance(result, OrderResult) else result.broker_comment
            rejection = rejection_text(text, client_order_id)

        inserted = await self._insert_row(
            write,
            intent,
            session_id,
            client_order_id=client_order_id,
            broker_order_id=broker_order_id,
            quantity=quantity,
            status=status,
            rejection=rejection,
        )
        if inserted is not None:
            return inserted

        saved = await conn.fetchrow(
            "SELECT id, session_id, status, broker_order_id FROM orders WHERE client_order_id = $1 FOR UPDATE",
            client_order_id,
        )
        write.touch(cast("UUID", saved["session_id"]))
        _require_same_broker_order_id(saved["broker_order_id"], broker_order_id)
        order_id = cast("UUID", saved["id"])
        await self._move(write, order_id, cast("str", saved["status"]), status)
        await conn.execute(
            """
            UPDATE orders
            SET session_id = $2,
                strategy_version_id = $3,
                chain_id = $4,
                symbol = $5,
                direction = $6,
                quantity = $7,
                order_type = $8,
                price = $9,
                stop_loss = $10,
                broker_order_id = COALESCE($11, broker_order_id),
                tag = $12,
                updated_at = now()
            WHERE id = $1
            """,
            order_id,
            session_id,
            _strategy_version_id(intent),
            intent.chain_id,
            intent.symbol,
            intent.direction,
            quantity,
            intent.order_type,
            intent.limit_price,
            intent.stop_loss,
            broker_order_id,
            intent.tag,
        )
        if rejection is not None:
            await self._store_rejection(conn, order_id, rejection)
        return order_id

    async def _insert_row(
        self,
        write: _Write,
        intent: OrderIntent,
        session_id: UUID,
        *,
        client_order_id: str | None,
        broker_order_id: str | None,
        quantity: float,
        status: str,
        rejection: str | None,
    ) -> UUID | None:
        """Insert a new order row, or return ``None`` when its client order ID is already saved."""
        write.touch(session_id)
        row = await write.conn.fetchrow(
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
                broker_metadata,
                status,
                tag
            )
            VALUES (
                $1, $2, $3, $4, $5, $6, $7, $8,
                $9, $10, $11, $12::jsonb, $13, $14
            )
            ON CONFLICT (client_order_id) DO NOTHING
            RETURNING id
            """,
            session_id,
            _strategy_version_id(intent),
            intent.chain_id,
            intent.symbol,
            intent.direction,
            quantity,
            intent.order_type,
            intent.limit_price,
            intent.stop_loss,
            client_order_id,
            broker_order_id,
            None if rejection is None else json.dumps({"rejection": rejection}),
            status,
            intent.tag,
        )
        return None if row is None else cast("UUID", row["id"])

    async def _move(
        self,
        write: _Write,
        order_id: UUID,
        current: str,
        target: str,
        *,
        late_fill: bool = False,
        further_deal: bool = False,
    ) -> str:
        """Write a saved order's status, and return it. Every change of a saved status is made and checked here.

        A write that keeps the status is no move and is not checked, except for a ``further_deal`` that leaves a
        partially filled order partially filled, which is a listed move. A move that is not listed raises
        ``InvalidTransitionError``. The move is logged once the transaction is committed.
        """
        if current == target and not further_deal:
            return current
        if not self._fsm.validate_transition(current, target, late_fill=late_fill):
            raise InvalidTransitionError(str(order_id), current, target)
        await write.conn.execute(
            "UPDATE orders SET status = $2, updated_at = now() WHERE id = $1",
            order_id,
            target,
        )
        write.moves.append((order_id, current, target, late_fill))
        return target

    async def _store_rejection(self, conn: asyncpg.Connection, order_id: UUID, rejection: str) -> None:
        # Merged, so a row that was migrated with a magic number keeps it.
        await conn.execute(
            """
            UPDATE orders
            SET broker_metadata = COALESCE(broker_metadata, '{}'::jsonb) || $2::jsonb, updated_at = now()
            WHERE id = $1
            """,
            order_id,
            json.dumps({"rejection": rejection}),
        )

    async def persist_fill(self, order_id: UUID, deal: BrokerDeal) -> UUID:
        """Persist or update one broker deal as a fill row, and bring its order's status up to date with it.

        It waits while another task owns the order's session, and owns it for the write. A deal of another broker order
        than the saved one raises ``ValueError`` and writes nothing.
        """
        async with self._pool.acquire() as conn:
            session_id = await conn.fetchval("SELECT session_id FROM orders WHERE id = $1", order_id)
        if session_id is None:
            raise ValueError(f"order not found: {order_id}")
        async with owned_session(cast("UUID", session_id)):
            return await self._record_fill(order_id=order_id, deal_of=deal.broker_order_id, **_deal_fill(deal))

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
            financing_fee=0.0,
            slippage=slippage_bps,
            filled_at=bar.timestamp,
        )

    async def mark_order_cancelled(self, order_id: UUID) -> None:
        """Set an order's status to ``CANCELLED``; the fills it already has stay.

        An order that is already in another final state raises ``InvalidTransitionError`` and keeps its state.
        """
        async with self._writing() as write:
            row, _ = await self._select_order(write, order_id)
            await self._move(write, order_id, row.status, OrderStatus.CANCELLED)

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
            financing_fee=0.0,
            slippage=0.0,
            filled_at=closed_at,
        )

    async def _save_external_close(
        self, intent: OrderIntent, result: OrderResult, session_id: UUID, committed: Callable[[UUID], None]
    ) -> UUID:
        """Save the filled order that records a part closed outside the platform with its one fill, both or neither.

        ``committed`` is told the order's ID once they are saved, also when only a later check shows it.
        """
        async with self._writing() as write:
            order_id = await self._insert_order(write, intent, result, session_id)
            await self._insert_fill(
                write,
                order_id=order_id,
                broker_fill_id=external_close_fill_id(order_id),
                fill_price=result.fill_price if result.fill_price is not None else 0.0,
                fill_size=result.filled_quantity,
                commission=0.0,
                financing_fee=0.0,
                slippage=0.0,
                filled_at=result.timestamp,
            )
            await self._set_status_from_fills(write, order_id)
            write.committed.append(partial(committed, order_id))
        return order_id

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
        async with self._writing() as write:
            for intent, result in legs:
                order_id = await self._insert_order(write, intent, result, session_id)
                await self._insert_fill(
                    write,
                    order_id=order_id,
                    broker_fill_id=internal_offset_fill_id(order_id),
                    fill_price=result.fill_price if result.fill_price is not None else 0.0,
                    fill_size=result.filled_quantity,
                    commission=0.0,
                    financing_fee=0.0,
                    slippage=0.0,
                    filled_at=result.timestamp,
                )
                await self._set_status_from_fills(write, order_id)
                order_ids.append(order_id)
        return order_ids

    async def reconcile_fills(self, session_id: UUID, gateway: OrderGateway) -> set[str]:
        """Persist newly reported broker fills for a session.

        The broker's deals are read from shortly before the latest deal that the session has saved, or from before its
        first broker order while it has none, not from the start of the broker's default history window.

        It waits while another task owns the session, and owns it from the read to the last write. While it is not
        known whether an earlier change of the session was saved, it raises ``SaveNotConfirmedError`` and reads nothing,
        since what it saves could be that change again.
        """
        async with owned_session(session_id):
            unknown = await self._confirm_saves({session_id})
            if unknown is not None:
                raise SaveNotConfirmedError({unknown})
            query = await self._session_deal_query(session_id)
            if query is None:
                return set()
            deals = await gateway.get_deals(from_date=query.since, broker_order_ids=set(query.broker_order_ids))
            return (await self._save_deals(session_id, deals)).new_ids


    async def _session_deal_query(self, session_id: UUID) -> SessionDealQuery | None:
        """Return what to ask the broker for to read the session's new deals, or ``None`` when no order can have one."""
        orders = await self.get_orders_by_session(session_id)
        created = {order.broker_order_id: order.created_at for order in orders if order.broker_order_id is not None}
        if not created:
            return None
        async with self._pool.acquire() as conn:
            # The fills that the platform wrote itself carry its own clock, and say nothing about what the broker listed.
            latest = await conn.fetchval(
                """
                SELECT MAX(f.filled_at)
                FROM fills f
                JOIN orders o ON o.id = f.order_id
                WHERE o.session_id = $1
                  AND NOT starts_with(f.broker_fill_id, $2)
                  AND NOT starts_with(f.broker_fill_id, $3)
                """,
                session_id,
                INTERNAL_OFFSET_FILL_PREFIX,
                EXTERNAL_CLOSE_FILL_PREFIX,
            )
        since = min(created.values()) - _DEAL_LOOKBACK if latest is None else latest - _DEAL_OVERLAP
        return SessionDealQuery(since=since, broker_order_ids=frozenset(created))

    async def _save_deals(
        self,
        session_id: UUID,
        deals: Sequence[BrokerDeal],
        *,
        held: Collection[str] = (),
        held_order_ids: Collection[UUID] = (),
    ) -> SavedDeals:
        """Save the deals of the session's orders, except those of the orders held back.

        An order is held back by its broker order ID in ``held``, or by its own ID in ``held_order_ids``, under
        whatever broker order ID it is saved by now.

        A deal that the session has already saved is skipped, so the saved fill keeps its price, size and charges. Deals
        of an earlier read that were not saved are saved with these. The oldest goes first: when a save fails, no later
        deal is saved, and the next read, which starts from the latest saved one, still covers those that are left.
        The task has to own the session.
        """
        require_owned(session_id)
        unsaved = self._memory.note_read(session_id, deals)
        orders = await self.get_orders_by_session(session_id)
        order_ids = {order.broker_order_id: order.order_id for order in orders if order.broker_order_id is not None}
        held_back = {*held, *(order.broker_order_id for order in orders if order.order_id in held_order_ids)}
        async with self._pool.acquire() as conn:
            existing = await self._existing_broker_fill_ids(conn, session_id)
        new_ids: set[str] = set()
        held_deals: list[BrokerDeal] = []
        for deal in _in_execution_order(unsaved.values()):
            order_id = order_ids.get(deal.broker_order_id)
            if order_id is not None and deal.deal_id not in existing:
                if deal.broker_order_id in held_back:
                    # Whoever holds it back saves it with its order's status; until then it is kept.
                    held_deals.append(deal)
                    continue
                if await self._save_new_deal(order_id, deal):
                    new_ids.add(deal.deal_id)
            unsaved.pop(deal.deal_id, None)
        return SavedDeals(new_ids=new_ids, held_deals=tuple(held_deals))

    async def _save_new_deal(self, order_id: UUID, deal: BrokerDeal) -> bool:
        """Save a deal unless its session has it, and return whether it was new.

        The saved deals are read again under the order's lock: another writer can have saved this one since the
        caller looked, and what it saved is kept. The task has to own the order's session, and the deal has to be the
        order's own.
        """
        async with self._writing() as write:
            order, _ = await self._select_order(write, order_id)
            _require_own_deal(order, deal.broker_order_id)
            new_deals = await self._new_deals(write.conn, order, [deal])
            await self._book_deals(write, order, new_deals)
            return bool(new_deals)

    # --- what an ask about an order writes, and the writes of a late order ---



    async def _order_revisions(self, session_id: UUID) -> dict[UUID, _RowState]:
        """Return the state of each of the session's order rows, for an ask that starts now.

        Any later write of a row or of one of its fills gives the row another revision, whoever makes it.
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"SELECT o.id, o.status, o.broker_order_id, {_ORDER_REVISION} FROM orders o WHERE o.session_id = $1",
                session_id,
            )
        return {
            cast("UUID", row["id"]): _RowState(
                status=cast("str", row["status"]),
                broker_order_id=cast("str | None", row["broker_order_id"]),
                revision=cast("int", row["revision"]),
            )
            for row in rows
        }

    async def _record_lookup(
        self,
        order_id: UUID,
        found: BrokerOrder | None,
        deals: Sequence[BrokerDeal],
        *,
        revision: int,
        decide: bool,
        committed: Callable[[LookupWrite], None] | None = None,
    ) -> LookupWrite:
        """Write what the broker answered about one order, with the order's own deals, in one transaction.

        The answer decides only about an order that is still in doubt, and only while its row has the ``revision`` that
        it had when the ask started: a found order gives it its broker order ID, quantity and status; with no such order
        and ``decide``, an order that never had a broker order ID is rejected as not received, and one that had is
        cancelled and keeps its fills, or is filled when they reach its quantity.

        The deals are facts: they are saved in every case, and the order takes the status that its saved deals prove.
        An answer under another broker order ID than the saved one raises ``ValueError`` and writes nothing. The task
        has to own the order's session. ``committed`` is told the result once it is saved, also when the caller is
        cancelled meanwhile.
        """
        async with self._writing() as write:
            conn = write.conn
            row, current = await self._select_order(write, order_id)
            require_owned(cast("UUID", row.session_id))
            stale = current != revision
            if found is not None:
                _require_same_broker_order_id(row.broker_order_id, found.broker_order_id)
            ticket = row.broker_order_id or (None if found is None else found.broker_order_id)
            new_deals = await self._new_deals(conn, row, [deal for deal in deals if deal.broker_order_id == ticket])

            if stale or row.status not in IN_DOUBT_STATES or (found is None and not decide):
                if new_deals and row.status in IN_DOUBT_STATES and row.broker_order_id is None:
                    # Its deals can only be read again under the broker order ID that they came with.
                    await conn.execute("UPDATE orders SET broker_order_id = $2 WHERE id = $1", order_id, ticket)
                await self._book_deals(write, row, new_deals)
            elif found is not None:
                await conn.execute(
                    "UPDATE orders SET broker_order_id = $2, quantity = $3, updated_at = now() WHERE id = $1",
                    order_id,
                    ticket,
                    found.quantity,
                )
                await self._take_report(write, row, found, new_deals)
            else:
                status = await self._book_deals(write, row, new_deals)
                _, quantity, filled = await self._fill_progress(conn, order_id)
                if ticket is None:
                    await self._move(write, order_id, status, OrderStatus.REJECTED)
                    await self._store_rejection(conn, order_id, NOT_RECEIVED)
                elif _reaches(filled, quantity):
                    await self._move(write, order_id, status, OrderStatus.FILLED)
                else:
                    await self._move(write, order_id, status, OrderStatus.CANCELLED)

            return await self._written(write, row, stale=stale, committed=committed)

    async def _written(
        self, write: _Write, row: OrderRecord, *, stale: bool, committed: Callable[[LookupWrite], None] | None
    ) -> LookupWrite:
        """Return what a write made of an order that was ``row`` before it, and have ``committed`` told at the commit."""
        order, _ = await self._select_order(write, row.order_id)
        result = LookupWrite(previous=row.status, committed=order.status, order=order, stale=stale)
        if committed is not None:
            write.committed.append(partial(committed, result))
        return result

    async def _take_report(
        self, write: _Write, row: OrderRecord, found: BrokerOrder, new_deals: Sequence[BrokerDeal]
    ) -> None:
        """Bring an order in doubt to the status that the broker reports, after its new deals.

        Deals that reach the quantity fill the order whatever else is reported, and an order that is reported as
        working and has a fill is partially filled. A rejected order stays rejected, and its deals are saved.
        """
        reported = order_status_from_broker(found.status)
        if reported == OrderStatus.REJECTED:
            await self._move(write, row.order_id, row.status, reported)
            reason = rejection_text(found.broker_comment, row.client_order_id)
            await self._store_rejection(write.conn, row.order_id, reason)
            await self._book_deals(write, row, new_deals)
            return
        status = await self._book_deals(write, row, new_deals)
        _, quantity, filled = await self._fill_progress(write.conn, row.order_id)
        if _reaches(filled, quantity):
            reported = OrderStatus.FILLED
        elif filled > 0.0 and reported == OrderStatus.SUBMITTED:
            reported = OrderStatus.PARTIALLY_FILLED
        await self._move(write, row.order_id, status, reported)

    async def _mark_unresolved(
        self,
        order_id: UUID,
        *,
        revision: int,
        deals: Sequence[BrokerDeal] = (),
        committed: Callable[[LookupWrite], None] | None = None,
    ) -> LookupWrite:
        """Record that the broker could not be asked about an order in doubt: it is unresolved, or stays so.

        ``deals`` are those of the order that were read all the same. They are saved, and fill the order when they reach
        its quantity; a part of it says nothing about the rest, so the doubt stays. An order that has left doubt, or whose
        row no longer has the ``revision`` that it had when the ask started, takes only what its deals prove. The task
        has to own the order's session. ``committed`` is told the result as ``_record_lookup()`` tells it.
        """
        async with self._writing() as write:
            row, current = await self._select_order(write, order_id)
            require_owned(cast("UUID", row.session_id))
            stale = current != revision
            own = [deal for deal in deals if deal.broker_order_id == row.broker_order_id]
            new_deals = await self._new_deals(write.conn, row, own)
            if stale or row.status not in IN_DOUBT_STATES:
                await self._book_deals(write, row, new_deals)
            else:
                for deal in new_deals:
                    await self._insert_fill(write, order_id=order_id, **_deal_fill(deal))
                _, quantity, filled = await self._fill_progress(write.conn, order_id)
                target = OrderStatus.FILLED if _reaches(filled, quantity) else OrderStatus.UNRESOLVED
                await self._move(write, order_id, row.status, target)
            return await self._written(write, row, stale=stale, committed=committed)


    async def _record_final_status(
        self,
        order_id: UUID,
        found: BrokerOrder | None,
        deals: Sequence[BrokerDeal],
        *,
        revision: int,
        outcome: str | None,
        committed: Callable[[LookupWrite], None] | None = None,
    ) -> LookupWrite:
        """Write how an order ended that worked at the broker and that its open orders no longer show.

        The order's own deals are saved first, and it is ``FILLED`` when its saved fills reach its quantity, whatever
        else is known. Otherwise it takes ``outcome``, or keeps its status when that is ``None``. An order whose row no
        longer has the ``revision`` it had before the open orders were read, takes only what its deals prove. ``found``
        is the broker's report, whose text is kept for a rejected order. The task has to own the order's session.
        ``committed`` is told the result as ``_record_lookup()`` tells it.
        """
        async with self._writing() as write:
            row, current = await self._select_order(write, order_id)
            require_owned(cast("UUID", row.session_id))
            stale = current != revision
            own = [deal for deal in deals if deal.broker_order_id == row.broker_order_id]
            status = await self._book_deals(write, row, await self._new_deals(write.conn, row, own))
            if not stale and row.status in WORKING_STATES:
                _, quantity, filled = await self._fill_progress(write.conn, order_id)
                target = OrderStatus.FILLED if _reaches(filled, quantity) else outcome
                if target is not None:
                    await self._move(write, order_id, status, target)
                if target == OrderStatus.REJECTED:
                    reason = rejection_text(None if found is None else found.broker_comment, row.client_order_id)
                    await self._store_rejection(write.conn, order_id, reason)
            return await self._written(write, row, stale=stale, committed=committed)

    async def _record_observed_ticket(self, order_id: UUID, broker_order_id: str) -> None:
        """Save the broker order ID of a rejected order that was found open at the broker, with its audit action.

        The order keeps its status and its rejection reason. An order that is not rejected, or that already has a
        broker order ID, raises ``ValueError``. A failure writes neither the ID nor the action.
        """
        async with self._writing() as write:
            session_id = await write.conn.fetchval(
                """
                UPDATE orders SET broker_order_id = $2, updated_at = now()
                WHERE id = $1 AND status = 'REJECTED' AND broker_order_id IS NULL
                RETURNING session_id
                """,
                order_id,
                broker_order_id,
            )
            if session_id is None:
                raise ValueError(f"not a rejected order without a broker order id: {order_id}")
            write.touch(cast("UUID", session_id))
            await AuditLog(self._pool).log(
                entity_type="order",
                entity_id=str(order_id),
                action="late_order_observed",
                new_value={"broker_order_id": broker_order_id},
                conn=write.conn,
            )

    async def _late_order_rows(self, session_id: UUID) -> list[OrderRecord]:
        """Return the session's rejected orders that a close-out saw open at the broker.

        The audit action that names the broker order ID is the only evidence. The reason text is not: a broker's own
        rejection can carry a broker order ID and the same words.
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {_ORDER_COLUMNS}
                FROM orders o
                WHERE o.session_id = $1
                  AND o.status = 'REJECTED'
                  AND EXISTS (
                      SELECT 1 FROM audit_events e
                      WHERE e.entity_type = 'order'
                        AND e.entity_id = o.id::text
                        AND e.action = 'late_order_observed'
                        AND e.new_value ->> 'broker_order_id' = o.broker_order_id
                  )
                ORDER BY o.created_at ASC, o.id ASC
                """,
                session_id,
            )
        return [_order_record(row) for row in rows]

    async def _select_order(self, write: _Write, order_id: UUID) -> tuple[OrderRecord, int]:
        """Lock a saved order's row for the open transaction, and return it with its revision."""
        row = await write.conn.fetchrow(
            f"SELECT {_ORDER_COLUMNS}, {_ORDER_REVISION} FROM orders o WHERE o.id = $1 FOR UPDATE", order_id
        )
        if row is None:
            raise ValueError(f"order not found: {order_id}")
        order = _order_record(row)
        write.touch(order.session_id)
        return order, cast("int", row["revision"])

    async def _new_deals(
        self, conn: asyncpg.Connection, order: OrderRecord, deals: Sequence[BrokerDeal]
    ) -> list[BrokerDeal]:
        """Return the deals that the order's session has not saved, each once, in the order the broker executed them."""
        existing = await self._existing_broker_fill_ids(conn, cast("UUID", order.session_id))
        new = {deal.deal_id: deal for deal in deals if deal.deal_id not in existing}
        return _in_execution_order(new.values())

    async def _book_deals(self, write: _Write, order: OrderRecord, new_deals: Sequence[BrokerDeal]) -> str:
        """Save an order's new deals one after the other, let its status follow each, and return the last status."""
        status, *_ = await self._fill_progress(write.conn, order.order_id)
        further = bool(new_deals) and bool(await self._fill_ids(write.conn, order.order_id))
        for deal in new_deals:
            await self._insert_fill(write, order_id=order.order_id, **_deal_fill(deal))
            status = await self._follow_new_fill(write, order.order_id, further=further)
            further = True
        return status

    async def get_orders_by_session(self, session_id: UUID) -> list[OrderRecord]:
        """Return persisted orders for one runtime session."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {_ORDER_COLUMNS}
                FROM orders o
                WHERE o.session_id = $1
                ORDER BY o.created_at ASC, o.id ASC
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
                       f.financing_fee,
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

    async def _set_status_from_fills(self, write: _Write, order_id: UUID) -> str:
        """Bring an order's status up to date with its recorded fills, and return it.

        Fills that reach the quantity fill the order, a cancelled one included, since the broker filled it before the
        cancel took effect. Any other order in a final state keeps it, and so does an order with no fill.
        """
        current, quantity, filled = await self._fill_progress(write.conn, order_id)
        if filled <= 0.0 or current in (OrderStatus.REJECTED, OrderStatus.EXPIRED):
            return current
        if _reaches(filled, quantity):
            late_fill = current == OrderStatus.CANCELLED
            return await self._move(write, order_id, current, OrderStatus.FILLED, late_fill=late_fill)
        if current in (OrderStatus.CANCELLED, OrderStatus.FILLED):
            return current
        return await self._move(write, order_id, current, OrderStatus.PARTIALLY_FILLED)

    async def _follow_new_fill(self, write: _Write, order_id: UUID, *, further: bool) -> str:
        """Bring an order's status up to date after one written fill, and return it.

        A ``further`` fill, a new one after the order's first, that leaves a remainder is a move of its own, also when
        it brings the order back from doubt, which is a move as well. The first fill is none: it can be the one that
        the broker reported when the order became partially filled.
        """
        status = await self._set_status_from_fills(write, order_id)
        if further and status == OrderStatus.PARTIALLY_FILLED:
            await self._move(write, order_id, status, status, further_deal=True)
        return status

    async def _fill_ids(self, conn: asyncpg.Connection, order_id: UUID) -> set[str]:
        rows = await conn.fetch("SELECT broker_fill_id FROM fills WHERE order_id = $1", order_id)
        return {cast("str", row["broker_fill_id"]) for row in rows}

    async def _fill_progress(self, conn: asyncpg.Connection, order_id: UUID) -> tuple[str, float, float]:
        """Return an order's status, its quantity and the quantity of its recorded fills."""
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
        return cast("str", row["status"]), float(row["quantity"]), float(row["filled_quantity"])

    async def _record_fill(
        self,
        *,
        order_id: UUID,
        broker_fill_id: str,
        fill_price: float,
        fill_size: float,
        commission: float,
        financing_fee: float,
        slippage: float,
        filled_at: Any,
        deal_of: str | None = None,
    ) -> UUID:
        """Write a fill and its order's status in one transaction.

        A cancel that cuts the write short leaves neither, so a fill is never recorded under an order whose status
        still says it is open. ``deal_of`` is the broker order ID that a broker deal came under, and ``None`` for a
        fill that is no broker deal. The task has to own the session to write a deal, and the deal has to be the
        order's own.
        """
        async with self._writing() as write:
            # Writers of one order's fills run one at a time, so each computes the status from every fill recorded.
            order, _ = await self._select_order(write, order_id)
            if deal_of is not None:
                _require_own_deal(order, deal_of)
            earlier = await self._fill_ids(write.conn, order_id)
            fill_id = await self._insert_fill(
                write,
                order_id=order_id,
                broker_fill_id=broker_fill_id,
                fill_price=fill_price,
                fill_size=fill_size,
                commission=commission,
                financing_fee=financing_fee,
                slippage=slippage,
                filled_at=filled_at,
            )
            # A write that repeats a fill updates it, and is no further deal.
            further = bool(earlier) and broker_fill_id not in earlier
            await self._follow_new_fill(write, order_id, further=further)
            return fill_id

    async def _insert_fill(
        self,
        write: _Write,
        *,
        order_id: UUID,
        broker_fill_id: str,
        fill_price: float,
        fill_size: float,
        commission: float,
        financing_fee: float,
        slippage: float,
        filled_at: Any,
    ) -> UUID:
        # A broker's fill ID repeats across accounts, so it names a fill within its order only, and a repeat
        # never moves a fill to another order.
        write.saves_a_fill = True
        row = await write.conn.fetchrow(
            """
            INSERT INTO fills (
                order_id,
                broker_fill_id,
                fill_price,
                fill_size,
                commission,
                financing_fee,
                slippage,
                filled_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
            ON CONFLICT (order_id, broker_fill_id) DO UPDATE
            SET fill_price = EXCLUDED.fill_price,
                fill_size = EXCLUDED.fill_size,
                commission = EXCLUDED.commission,
                financing_fee = EXCLUDED.financing_fee,
                slippage = EXCLUDED.slippage,
                filled_at = EXCLUDED.filled_at
            RETURNING id
            """,
            order_id,
            broker_fill_id,
            fill_price,
            fill_size,
            commission,
            financing_fee,
            slippage,
            filled_at,
        )
        # A saved fill is a change of its order, also when the order's status stays as it is.
        await write.conn.execute("UPDATE orders SET updated_at = now() WHERE id = $1", order_id)
        return cast("UUID", row["id"])

    async def _existing_broker_fill_ids(self, conn: asyncpg.Connection, session_id: UUID) -> set[str]:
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
    return result.broker_order_id or None


def _submitted_quantity(intent: OrderIntent, result: OrderResult | BrokerOrderResult) -> float:
    if isinstance(result, BrokerOrderResult):
        return intent.quantity if result.accepted_quantity is None else result.accepted_quantity
    return result.quantity if result.quantity > 0 else intent.quantity


def _canonical_order_status(result: OrderResult | BrokerOrderResult) -> str:
    status = result.status.upper() if isinstance(result, OrderResult) else order_status_from_broker(result.status)
    if status not in ALL_STATES:
        raise ValueError(f"unsupported order status: {status!r}")
    return status


def _in_execution_order(deals: Iterable[BrokerDeal]) -> list[BrokerDeal]:
    return sorted(deals, key=lambda deal: (deal.executed_at, deal.deal_id))


def _reaches(filled: float, quantity: float) -> bool:
    return filled > 0.0 and filled + _FILL_TOLERANCE >= quantity


async def run_to_its_end(work: Coroutine[Any, Any, _T]) -> _T:
    """Await work to its end, also when the caller is cancelled meanwhile, and then let the cancellation through."""
    task = asyncio.ensure_future(work)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            cancelled = exc
    if cancelled is not None:
        raise cancelled from task.exception()
    return task.result()


def _require_same_broker_order_id(saved: str | None, reported: str | None) -> None:
    """Refuse a second broker order ID for one saved order: which of the two is its own cannot be told."""
    if saved and reported and saved != reported:
        raise ValueError(f"the broker reports order {reported}, but the order is saved under broker order {saved}")


def _require_own_deal(order: OrderRecord, deal_of: str) -> None:
    """Refuse to save a broker deal for a task that does not own the order's session, or on another broker order."""
    require_owned(cast("UUID", order.session_id))
    if not deal_of or deal_of != order.broker_order_id:
        raise ValueError(
            f"the deal is of broker order {deal_of or 'none'}, but order {order.order_id} is saved under broker order "
            f"{order.broker_order_id or 'none'}"
        )


def rejection_text(text: str | None, client_order_id: str | None) -> str:
    """Return why the broker rejected an order, as it can be stored.

    A broker that returns the order's own comment as its text gives the order's identity, not a reason.
    """
    said = (text or "").strip()
    if not said or matches_client_order_id(said, client_order_id or ""):
        return _REJECTED_BY_THE_BROKER
    return cast("str", storable(text))


def _deal_fill(deal: BrokerDeal) -> dict[str, Any]:
    return {
        "broker_fill_id": deal.deal_id,
        "fill_price": deal.price,
        "fill_size": deal.quantity,
        "commission": deal.commission,
        "financing_fee": deal.financing_fee,
        "slippage": _slippage_from_payload(deal.raw_payload),
        "filled_at": deal.executed_at,
    }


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


def _json_object(value: Any) -> dict[str, Any] | None:
    # The driver returns a JSONB column as its JSON text.
    return cast("dict[str, Any] | None", json.loads(value) if isinstance(value, str) else value)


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
        broker_metadata=_json_object(row["broker_metadata"]),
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
        financing_fee=float(row["financing_fee"] or 0.0),
        slippage_bps=float(row["slippage"] or 0.0),
        broker_fill_id=cast("str | None", row["broker_fill_id"]),
        filled_at=cast("Any", row["filled_at"]),
    )
