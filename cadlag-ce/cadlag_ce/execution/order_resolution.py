# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.



"""Asking the broker about live orders whose outcome is not known, and about those that have left its open orders.

A check asks and writes; it never sends or cancels an order, changes a session or raises an alert. Each caller picks
the function that says when to stop asking, and acts on the ``Resolution`` it gets back.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, TypeVar

import structlog

from cadlag_ce.core.config import MAX_BROKER_TIMEOUT_SECONDS
from cadlag_ce.core.exceptions import BrokerError
from cadlag_ce.core.order_fsm import IN_DOUBT_STATES, WORKING_STATES, OrderStatus
from cadlag_ce.execution.adapters.broker_order_adapter import order_status_from_broker
from cadlag_ce.execution.live_order_persister import NOT_RECEIVED, SaveNotConfirmedError, _reaches, run_to_its_end
from cadlag_ce.execution.session_ownership import owned_session, require_owned

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from uuid import UUID

    from cadlag_ce.core.broker_types import BrokerDeal, BrokerOrder
    from cadlag_ce.core.domain import OrderRecord
    from cadlag_ce.core.protocols import OrderGateway
    from cadlag_ce.execution.live_order_persister import LiveOrderPersister, LookupWrite

__all__ = [
    "ASK_INTERVAL_SECONDS",
    "CANNOT_ASK_ERRORS",
    "NOT_RECEIVED",
    "RETRIED_BY_THE_ASKS",
    "Absent",
    "DealsReachQuantity",
    "Failed",
    "FinalStatusNotReadError",
    "Found",
    "LeftDoubt",
    "OrderCheck",
    "OrderToAsk",
    "Resolution",
    "WriteFailed",
    "after_send",
    "capture_working",
    "final_status_at_recovery",
    "left_row_wait_seconds",
    "not_listed",
    "one_attempt",
    "order_events",
    "read_final_status",
    "require_usable_timeout",
    "send_wait_seconds",
    "unresolved_once",
    "until_wait",
]

logger = structlog.get_logger(__name__)

_T = TypeVar("_T")

ASK_INTERVAL_SECONDS = 5.0

# What a broker that cannot be asked raises. None of them says that the broker has no such order.
CANNOT_ASK_ERRORS = (BrokerError, TimeoutError, OSError)

# The broker's clock and the database's differ, so an order can be stamped before its row was created.
_HISTORY_LOOKBACK = timedelta(days=1)

# How many final-status reads in a row recovery makes of an order whose row changes under each of them.
_RECOVERY_READS = 3

_sleep = asyncio.sleep
_monotonic = time.monotonic


def _utcnow() -> datetime:
    return datetime.now(UTC)


def require_usable_timeout(broker_timeout: float | None) -> None:
    """Raise ``ValueError`` for a broker timeout that no wait can be made of; ``None`` is a broker without one."""
    # A timeout that is not a number fails the comparison too.
    if broker_timeout is not None and not 0.0 < broker_timeout <= MAX_BROKER_TIMEOUT_SECONDS:
        raise ValueError(
            f"a broker timeout must be more than 0 and at most {MAX_BROKER_TIMEOUT_SECONDS:g} seconds, "
            f"not {broker_timeout}"
        )


def send_wait_seconds(broker_timeout: float | None) -> float:
    """Return how long a chain asks about its own unanswered send, from its first ask."""
    require_usable_timeout(broker_timeout)
    return 30.0 if broker_timeout is None else 3.0 * broker_timeout


def left_row_wait_seconds(broker_timeout: float | None) -> float:
    """Return how old a saved order that was left ``PENDING`` has to be before a miss or a failure settles it."""
    require_usable_timeout(broker_timeout)
    return 60.0 if broker_timeout is None else 6.0 * broker_timeout


@dataclass(frozen=True)
class OrderToAsk:
    """One order to ask the broker about, as its saved row has it.

    ``revision`` is what the row had when a read of the order's final status started; an ask about an order in doubt reads
    its own.
    """

    order_id: UUID
    session_id: UUID
    client_order_id: str
    broker_order_id: str | None
    status: str
    created_at: datetime
    revision: int | None = None

    @classmethod
    def from_record(cls, record: OrderRecord) -> OrderToAsk:
        """Build it from the saved row, whose creation time bounds what is read from the broker's history."""
        if record.session_id is None or record.client_order_id is None:
            raise ValueError(f"not a saved live order: {record.order_id}")
        return cls(
            order_id=record.order_id,
            session_id=record.session_id,
            client_order_id=record.client_order_id,
            broker_order_id=record.broker_order_id,
            status=record.status,
            created_at=record.created_at,
        )


@dataclass(frozen=True)
class Found:
    """The broker holds the order, or held it, and its deals were read.

    ``revision`` is the revision that the order's row had when the ask started, here and in the other answers.
    """

    order: BrokerOrder
    deals: tuple[BrokerDeal, ...]
    revision: int = field(kw_only=True)


@dataclass(frozen=True)
class Absent:
    """The broker has no such order; ``deals`` are those of the broker order ID that the row holds."""

    deals: tuple[BrokerDeal, ...] = ()
    revision: int = field(kw_only=True)


@dataclass(frozen=True)
class Failed:
    """The broker could not be asked, or an order it found could not be read in full.

    ``deals`` are those of the order that the check had read all the same; they are saved, and decide nothing else.
    """

    cause: str
    deals: tuple[BrokerDeal, ...] = ()
    revision: int = field(kw_only=True)


@dataclass(frozen=True)
class LeftDoubt:
    """The order was no longer in doubt when the ask started, so the broker was not asked; ``order`` is its row.

    ``deals`` are those that the check had read for it before.
    """

    order: OrderRecord
    deals: tuple[BrokerDeal, ...] = ()
    revision: int = field(kw_only=True)


@dataclass(frozen=True)
class DealsReachQuantity:
    """The deals of an order that is gone from the open orders make up its quantity, so nothing more was asked."""

    revision: int = field(kw_only=True)


@dataclass(frozen=True)
class WriteFailed:
    """The saved orders could not be read or written, which says nothing about the broker."""

    cause: str


_Observation = Found | Absent | Failed | LeftDoubt | WriteFailed


@dataclass(frozen=True)
class Resolution:
    """What a check ended with for one order: its status before and after, and what the last ask saw.

    ``order`` is the row as the check left it, or ``None`` when it wrote nothing. ``cause`` says why the order is in
    doubt: the broker could not be asked, or a write failed. Three things keep a decision from being made: ``failure`` is
    what the broker read that failed says, ``write_failed`` is true when the records could not be read or written, or a
    save is not confirmed, and ``stale`` is true when the order's row had changed since the ask started.
    """

    target: OrderToAsk
    previous: str
    committed: str
    observation: _Observation | DealsReachQuantity
    cause: str | None = None
    write_failed: bool = False
    order: OrderRecord | None = None
    failure: str | None = None
    stale: bool = False

    @property
    def status(self) -> str:
        """The order's status as far as it is known to be saved."""
        return self.committed

    @property
    def in_doubt(self) -> bool:
        """Return whether the order's outcome is still not known, or what was learned could not be saved."""
        return self.write_failed or self.committed in IN_DOUBT_STATES


class _RecordsError(Exception):
    """Carries a failed read or write of the saved orders past the handling of the broker's errors.

    ``SaveNotConfirmedError`` is never carried in it: every caller has to see that one as it is.
    """


# What a caller may pass over when it reads the session ahead of its asks: an ask that needs the read makes it again.
# A save whose result is not known is not among them, since nothing may be asked, sent or decided after it.
RETRIED_BY_THE_ASKS = (*CANNOT_ASK_ERRORS, _RecordsError)


class OrderCheck:
    """One operation's questions to the broker about the orders in doubt of one session.

    Use it as an ``async with`` block, which owns the session from its start to its end: it waits for the session's
    present owner first, and no poll or other check of the session reads or saves anything meanwhile. Inside the block
    ``targets`` are all of the session's orders in doubt, read once the session was owned. Another poll of the session
    may not be made in the block; ``read_session()`` is the check's own.

    For the whole operation, the deals that the session read returns for a target are held back, whichever broker
    order ID its saved row has by then, and are saved only together with what the ask about it ends with. A check that
    does not ask about every target says so with ``ask_only()``, and the others' deals are saved by the session read.
    ``time_left`` gives the seconds
    left for broker calls, and is read just before each one; the wait for the session and the reads and writes of the
    saved orders are not limited. A ``broker_timeout`` that no wait can be made of raises ``ValueError``.

    ``add_working()`` adds orders that worked at the broker and that its open orders no longer show. Their deals are held
    back in the same way, for ``read_final_status()``.

    Each block is an operation of its own, also when one check is used for several: it reads the orders in doubt and
    the session's deals anew.

    ``settled`` is told each result that a write of the check has saved, once and as soon as it is saved, also when the
    caller is cancelled meanwhile: what follows from a saved move belongs there.
    """

    def __init__(
        self,
        gateway: OrderGateway,
        persister: LiveOrderPersister,
        session_id: UUID,
        broker_timeout: float | None,
        *,
        time_left: Callable[[], float] | None = None,
        settled: Callable[[Resolution], None] | None = None,
    ) -> None:
        require_usable_timeout(broker_timeout)
        self._gateway = gateway
        self._persister = persister
        self._session_id = session_id
        self._time_left = time_left
        self._settled = settled
        self._held_deals: tuple[BrokerDeal, ...] | None = None
        self._ownership = AsyncExitStack[bool | None]()
        self.targets: tuple[OrderToAsk, ...] = ()
        self._asked: tuple[OrderToAsk, ...] = ()
        self._working: tuple[OrderToAsk, ...] = ()
        self.broker_timeout = broker_timeout

    async def __aenter__(self) -> OrderCheck:
        async with AsyncExitStack[bool | None]() as entering:
            await entering.enter_async_context(owned_session(self._session_id))
            self._held_deals, self._working = None, ()
            records = await self._persister.get_orders_by_session(self._session_id)
            self.targets = tuple(OrderToAsk.from_record(row) for row in records if row.status in IN_DOUBT_STATES)
            self._asked = self.targets
            self._ownership = entering.pop_all()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._ownership.aclose()

    def ask_only(self, targets: Sequence[OrderToAsk]) -> None:
        """Say that the check asks about these targets and no others, so that only their deals are held back.

        It comes before the check's first read of the session, and raises ``RuntimeError`` after it.
        """
        self._require_unread()
        self._asked = tuple(target for target in self.targets if target in targets)

    def add_working(self, rows: Sequence[OrderToAsk]) -> None:
        """Hold back the deals of working orders that the broker's open orders lack, until their status is written.

        It comes before the check's first read of the session, which would save them, and raises ``RuntimeError`` after it.
        """
        self._require_unread()
        self._working = (*self._working, *rows)

    def _require_unread(self) -> None:
        require_owned(self._session_id)
        if self._held_deals is not None:
            raise RuntimeError("the check has read the session's deals already")

    async def read_session(self) -> None:
        """Save the new deals of the session's other orders, once in the operation.

        The first read that succeeds is kept, and one that fails is tried again by the next call. A broker that
        cannot be asked raises one of ``CANNOT_ASK_ERRORS``, and a deal whose save is not confirmed raises
        ``SaveNotConfirmedError``.
        """
        require_owned(self._session_id)
        if self._held_deals is not None:
            return
        query = await _of_records(self._persister._session_deal_query(self._session_id))
        if query is None:
            self._held_deals = ()
            return
        deals = await self._ask_broker(
            lambda: self._gateway.get_deals(from_date=query.since, broker_order_ids=set(query.broker_order_ids))
        )
        # By the saved row too: a target can have got its broker order ID since it was read.
        kept = (*self._asked, *self._working)
        held = {target.broker_order_id for target in kept if target.broker_order_id is not None}
        held_order_ids = {target.order_id for target in kept}
        saved = await _of_records(
            self._persister._save_deals(self._session_id, deals, held=held, held_order_ids=held_order_ids)
        )
        self._held_deals = saved.held_deals

    async def _ask_broker(self, call: Callable[[], Awaitable[_T]]) -> _T:
        if self._time_left is None:
            return await call()
        left = self._time_left()
        if left <= 0.0:
            raise TimeoutError("no time left for the ask")
        limit = asyncio.timeout(left)
        try:
            async with limit:
                return await call()
        except TimeoutError as exc:
            if limit.expired():
                raise TimeoutError(f"the broker did not answer within the {left:g} seconds left") from exc
            raise

    async def observe(self, target: OrderToAsk) -> _Observation:
        """Ask once about one order, and read its deals when the broker holds it or the row has a broker order ID.

        Nothing is written for the order itself. While it is not known whether an earlier change of the session was
        saved, the broker is not asked and nothing is read, since a read could write that change again.
        """
        require_owned(self._session_id)
        if target not in self._asked:
            raise ValueError(f"order {target.order_id} is not one of this check's targets")
        try:
            await self._require_known_saves()
            state = (await _of_records(self._persister._order_revisions(self._session_id)))[target.order_id]
            if state.status not in IN_DOUBT_STATES:
                deals = self._with_held(state.broker_order_id)
                return LeftDoubt(await self._saved_row(target), deals, revision=state.revision)
        except (_RecordsError, SaveNotConfirmedError) as exc:
            return WriteFailed(str(exc))
        since, revision = target.created_at - _HISTORY_LOOKBACK, state.revision

        def failed(cause: str) -> Failed:
            # A deal that was read is a fact, whatever became of the ask.
            return Failed(cause, self._with_held(state.broker_order_id), revision=revision)

        try:
            found = await self._ask_broker(lambda: self._gateway.resolve_order(target.client_order_id, since))
            if found is not None:
                self._note_report(target, found)
            ticket = state.broker_order_id if found is None else found.broker_order_id
            if found is not None and state.broker_order_id not in (None, ticket):
                return failed(_another_order(ticket, state.broker_order_id))
            if not ticket:
                if found is None:
                    return Absent(revision=revision)
                return failed("the broker gave the order no broker order ID")
            # The session's read comes first: a deal saved for this order alone must not hide another order's.
            await self.read_session()
            deals = await self._deals_of(target, ticket)
        except CANNOT_ASK_ERRORS as exc:
            return failed(_ask_failed(target, exc))
        except (_RecordsError, SaveNotConfirmedError) as exc:
            return WriteFailed(str(exc))
        return Absent(deals, revision=revision) if found is None else Found(found, deals, revision=revision)

    async def _require_known_saves(self) -> None:
        unknown = await self._persister._confirm_saves({self._session_id})
        if unknown is not None:
            raise SaveNotConfirmedError({unknown})

    async def _saved_row(self, target: OrderToAsk) -> OrderRecord:
        rows = await _of_records(self._persister.get_orders_by_session(self._session_id))
        return next(row for row in rows if row.order_id == target.order_id)

    async def _deals_of(self, target: OrderToAsk, ticket: str) -> tuple[BrokerDeal, ...]:
        """Read one order's own deals, and return them with those that the session read held back."""
        since = target.created_at - _HISTORY_LOOKBACK
        own = await self._ask_broker(lambda: self._gateway.get_deals(from_date=since, broker_order_ids={ticket}))
        self._persister._memory.note_read(self._session_id, own)
        return self._with_held(ticket, own)

    def _with_held(self, ticket: str | None, own: Sequence[BrokerDeal] = ()) -> tuple[BrokerDeal, ...]:
        by_id = {deal.deal_id: deal for deal in (*(self._held_deals or ()), *own) if deal.broker_order_id == ticket}
        return tuple(by_id.values())

    def _note_report(self, target: OrderToAsk, found: BrokerOrder) -> None:
        whole = found.status == "filled"
        self._persister._memory.report(
            target.client_order_id, max(found.quantity, found.filled_quantity) if whole else found.filled_quantity
        )

    async def settle(self, target: OrderToAsk, observation: _Observation, *, decide: bool) -> Resolution:
        """Write what an ask saw.

        A miss or a failure changes the order's status only with ``decide``, and no answer changes that of an order
        that has left doubt or whose row has changed since the ask started. The deals that were read are saved in every
        case, with the status they prove.
        """
        require_owned(self._session_id)
        if isinstance(observation, WriteFailed):
            return _write_failed(target, observation)
        if isinstance(observation, LeftDoubt) and not observation.deals:
            order = observation.order
            resolution = Resolution(target, order.status, order.status, observation, order=order)
            self._report(resolution)
            return resolution
        failure = observation.cause if isinstance(observation, Failed) else None

        def shows(row: OrderRecord) -> bool:
            if isinstance(observation, Failed):
                return row.status == OrderStatus.UNRESOLVED or (
                    bool(observation.deals) and row.status == OrderStatus.FILLED
                )
            found = observation.order.broker_order_id if isinstance(observation, Found) else target.broker_order_id
            return row.status not in IN_DOUBT_STATES and row.broker_order_id == found

        return await self._save(
            Resolution(target, target.status, target.status, observation, cause=failure, failure=failure),
            lambda committed: self._write(target, observation, decide=decide, committed=committed),
            shows,
        )

    async def _save(
        self,
        unwritten: Resolution,
        write: Callable[[Callable[[LookupWrite], None]], Awaitable[LookupWrite | None]],
        shows: Callable[[OrderRecord], bool],
    ) -> Resolution:
        """Make a write of the check and return what it saved, or ``unwritten`` when there was nothing to write.

        ``shows`` tells, of a row that is read again after a write that raised, whether it holds what was written.
        """
        target = unwritten.target
        saved: list[Resolution] = []

        def resolution_of(written: LookupWrite) -> Resolution:
            return replace(
                unwritten,
                previous=written.previous,
                committed=written.committed,
                order=written.order,
                stale=written.stale,
            )

        def report(resolution: Resolution) -> None:
            saved.append(resolution)
            self._report(resolution)

        try:
            written = await write(lambda written: report(resolution_of(written)))
        except SaveNotConfirmedError as exc:
            # Asked once more before the order is left in doubt; a write that proves saved is told by then.
            await self._persister._confirm_saves({self._session_id})
            return saved[0] if saved else _write_failed(target, WriteFailed(str(exc)))
        except _RecordsError as exc:
            if not saved:
                # A write that raises may have been saved all the same, so the row says what is known.
                await run_to_its_end(self._read_again(unwritten, shows, report))
            return saved[0] if saved else _write_failed(target, WriteFailed(str(exc)))
        except asyncio.CancelledError as exc:
            if isinstance(exc.__cause__, SaveNotConfirmedError):
                await run_to_its_end(self._persister._confirm_saves({self._session_id}))
            elif exc.__cause__ is not None and not saved:
                # The write failed as well, after the cancellation.
                await run_to_its_end(self._read_again(unwritten, shows, report))
            raise
        return unwritten if written is None else resolution_of(written)

    async def _read_again(
        self, unwritten: Resolution, shows: Callable[[OrderRecord], bool], report: Callable[[Resolution], None]
    ) -> None:
        """Report what a write whose outcome is not known has saved; one that saved no move has nothing to report.

        A move that another writer saved meanwhile is not reported: the write itself was refused then.
        """
        try:
            row = await self._saved_row(unwritten.target)
        except Exception:
            return
        if shows(row) and row.status != unwritten.target.status:
            report(replace(unwritten, committed=row.status, order=row))


    async def _final_status_of(self, target: OrderToAsk, *, at_recovery: bool) -> Resolution:
        """Read how one order ended that its broker's open orders no longer show, and write it."""
        require_owned(self._session_id)
        if target not in self._working or target.revision is None:
            raise ValueError(f"order {target.order_id} is not one of this check's working orders")
        revision, ticket = target.revision, target.broker_order_id
        deals: tuple[BrokerDeal, ...] = ()
        found: BrokerOrder | None = None
        observation: Found | Absent | Failed | DealsReachQuantity
        try:
            await self._require_known_saves()
            if ticket is None:
                raise BrokerError("the order is saved without a broker order ID")
            await self.read_session()
            # Kept when the reads that follow fail: a deal that was read is saved in every case.
            deals = self._with_held(ticket)
            filled, quantity = await self._known_fills(target, deals)
            if not _reaches(filled, quantity):
                # Nothing more is read about an order that is filled whole already, so no such read can fail either.
                deals = await self._deals_of(target, ticket)
                filled, quantity = await self._known_fills(target, deals)
            if _reaches(filled, quantity):
                observation = DealsReachQuantity(revision=revision)
            else:
                since = target.created_at - _HISTORY_LOOKBACK
                found = await self._ask_broker(lambda: self._gateway.resolve_order(target.client_order_id, since))
                if found is None:
                    observation = Absent(deals, revision=revision)
                else:
                    self._note_report(target, found)
                    if found.broker_order_id != ticket:
                        raise BrokerError(_another_order(found.broker_order_id, ticket))
                    has_fill = filled > 0.0 or target.status == OrderStatus.PARTIALLY_FILLED
                    if has_fill and order_status_from_broker(found.status) == OrderStatus.REJECTED:
                        # No order moves from a part fill to rejected, so the answer settles nothing.
                        raise BrokerError("the broker reports the order as rejected, although a part of it is filled")
                    observation = Found(found, deals, revision=revision)
        except CANNOT_ASK_ERRORS as exc:
            observation = Failed(_ask_failed(target, exc), revision=revision)
        except (_RecordsError, SaveNotConfirmedError) as exc:
            return _write_failed(target, WriteFailed(str(exc)))

        outcome, cause = _ending(observation, at_recovery=at_recovery)
        failure = observation.cause if isinstance(observation, Failed) else None
        return await self._save(
            Resolution(target, target.status, target.status, observation, cause=cause, failure=failure),
            lambda committed: _of_records(
                self._persister._record_final_status(
                    target.order_id, found, deals, revision=revision, outcome=outcome, committed=committed
                )
            ),
            lambda row: row.status in (outcome, OrderStatus.FILLED),
        )

    async def _known_fills(self, target: OrderToAsk, deals: Sequence[BrokerDeal]) -> tuple[float, float]:
        """Return the quantity of an order's saved fills and unsaved deals together, and the order's quantity."""
        row = await self._saved_row(target)
        fills = await _of_records(self._persister.get_fills_by_session(self._session_id))
        by_id = {str(fill.broker_fill_id): abs(fill.quantity) for fill in fills if fill.order_id == target.order_id}
        by_id.update({deal.deal_id: abs(deal.quantity) for deal in deals if deal.deal_id not in by_id})
        return sum(by_id.values()), row.quantity

    def _report(self, resolution: Resolution) -> None:
        order = resolution.order
        if order is not None and order.status == OrderStatus.REJECTED and order.broker_order_id is None:

            self._persister._memory.forget_report(order.client_order_id)
        if self._settled is None:
            return
        try:
            self._settled(resolution)
        except Exception as exc:
            # The move is saved whatever becomes of its report.
            logger.warning(
                "order_resolution.report_failed", client_order_id=resolution.target.client_order_id, cause=_cause(exc)
            )

    async def _write(
        self,
        target: OrderToAsk,
        observation: Found | Absent | Failed | LeftDoubt,
        *,
        decide: bool,
        committed: Callable[[LookupWrite], None],
    ) -> LookupWrite | None:
        revision = observation.revision
        if isinstance(observation, Failed) and decide:
            return await _of_records(
                self._persister._mark_unresolved(
                    target.order_id, revision=revision, deals=observation.deals, committed=committed
                )
            )
        if isinstance(observation, Absent | Failed) and not (decide or observation.deals):
            return None
        found = observation.order if isinstance(observation, Found) else None
        return await _of_records(
            self._persister._record_lookup(
                target.order_id, found, observation.deals, revision=revision, decide=decide, committed=committed
            )
        )


def _write_failed(target: OrderToAsk, failure: WriteFailed) -> Resolution:
    logger.warning("order_resolution.write_failed", client_order_id=target.client_order_id, cause=failure.cause)
    return Resolution(target, target.status, target.status, failure, cause=failure.cause, write_failed=True)


async def _of_records(call: Awaitable[_T]) -> _T:
    # The database's connection errors are OSErrors as the broker's are, so they are told apart where they are raised.
    try:
        return await call
    except SaveNotConfirmedError:
        raise
    except Exception as exc:
        raise _RecordsError(_cause(exc)) from exc


def _cause(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def _ask_failed(target: OrderToAsk, exc: Exception) -> str:
    """Log an ask that failed, and return why it did."""
    cause = _cause(exc)
    logger.warning("order_resolution.ask_failed", client_order_id=target.client_order_id, cause=cause)
    return cause


def _another_order(reported: str | None, saved: str | None) -> str:
    return f"the broker reports order {reported}, but the order is saved under broker order {saved}"


def _ending(
    observation: Found | Absent | Failed | DealsReachQuantity, *, at_recovery: bool
) -> tuple[str | None, str | None]:
    """Return the status that a final-status read gives its order, ``None`` for no move, and why it is in doubt.

    A read that failed, and an order that the broker still reports as working, wait for the next read. Recovery has no
    next read, so there the order is unresolved.
    """
    for_the_next_read = OrderStatus.UNRESOLVED if at_recovery else None
    if isinstance(observation, DealsReachQuantity):
        return OrderStatus.FILLED, None
    if isinstance(observation, Absent):
        return OrderStatus.UNRESOLVED, "the broker no longer lists the order and has no such order"
    if isinstance(observation, Failed):
        return for_the_next_read, observation.cause
    reported = order_status_from_broker(observation.order.status)
    if reported in WORKING_STATES:
        return for_the_next_read, "the broker still reports the order as working, but its open orders lack it"
    return reported, None


def _seconds_until_settled_by_age(check: OrderCheck, target: OrderToAsk) -> float:
    """Return the seconds until the row's wait has run out, counted from its saved creation time; 0 once it has.

    The database's clock can be ahead of this one, so a row can be stamped in the time to come: its wait still ends
    the full wait after that stamp.
    """
    ends_at = target.created_at + timedelta(seconds=left_row_wait_seconds(check.broker_timeout))
    return max((ends_at - _utcnow()).total_seconds(), 0.0)


async def _sleep_until(at: float) -> None:
    while (left := at - _monotonic()) > 0.0:
        await _sleep(left)


class _AskSteps:
    """The fixed steps at which asks start: every five seconds from the first one, one at a time.

    An ask that runs past the next step is followed at once by one ask, however many steps it missed. One that starts
    late takes the place of the steps that passed before it.
    """

    def __init__(self) -> None:
        self.start = _monotonic()
        self._step = 0

    def started(self) -> float:
        """Note that an ask starts now, and return the time."""
        now = _monotonic()
        self._step = max(self._step, self._passed(now))
        return now

    def next_start(self) -> float:
        """Return when the next ask is due: now, when its step has passed."""
        now = _monotonic()
        return max(self.start + max(self._step + 1, self._passed(now)) * ASK_INTERVAL_SECONDS, now)

    def _passed(self, now: float) -> int:
        return int((now - self.start) // ASK_INTERVAL_SECONDS)


def _ends_the_asking(resolution: Resolution) -> bool:
    return resolution.write_failed or not resolution.in_doubt


async def after_send(check: OrderCheck, target: OrderToAsk) -> Resolution:
    """Ask about the chain's own send, just made, that got no usable answer.

    It asks at once and then every five seconds. A found order ends the asking, and so does one whose row has left doubt
    by the time an ask starts. Otherwise the last ask that started
    before the wait ran out decides, once it has run out and even when its answer came later: no such order rejects
    the order as not received, and a broker that cannot be asked leaves it unresolved.
    """
    steps = _AskSteps()
    end = steps.start + send_wait_seconds(check.broker_timeout)
    while True:
        observation = await check.observe(target)
        if isinstance(observation, Found | LeftDoubt | WriteFailed):
            break
        await _sleep_until(min(steps.next_start(), end))
        # The clock is read again after the sleep: an ask that would start late is not one of the wait.
        if steps.started() >= end:
            break
    return await check.settle(target, observation, decide=True)


async def until_wait(check: OrderCheck, target: OrderToAsk) -> Resolution:
    """Ask about a saved order that was left ``PENDING``, until its wait has run out and one more ask has settled it.

    It asks at once and then every five seconds. A found order ends the asking. A miss or a failure settles the order
    only when its ask started once the wait, which counts from the row's creation, had run out.
    """
    steps = _AskSteps()
    end = steps.start + _seconds_until_settled_by_age(check, target)
    while True:
        late_enough = steps.started() >= end
        resolution = await check.settle(target, await check.observe(target), decide=late_enough)
        if late_enough or _ends_the_asking(resolution):
            return resolution
        now = _monotonic()
        await _sleep_until(min(steps.next_start(), max(end, now)))


async def one_attempt(check: OrderCheck, target: OrderToAsk) -> Resolution:
    """Ask once about a saved order that was left ``PENDING``.

    A miss or a failure settles it only when the ask started once the row's wait had run out; before that the order
    stays ``PENDING``.
    """
    late_enough = _seconds_until_settled_by_age(check, target) <= 0.0
    return await check.settle(target, await check.observe(target), decide=late_enough)


async def unresolved_once(check: OrderCheck, target: OrderToAsk) -> Resolution:
    """Ask again, once, about an ``UNRESOLVED`` order, whose wait has run out already.

    With no such order at the broker, one that never had a broker order ID is rejected as not received, and one that
    had is cancelled and keeps its fills, or is filled when they reach its quantity.
    """
    return await check.settle(target, await check.observe(target), decide=True)





async def capture_working(persister: LiveOrderPersister, session_id: UUID) -> tuple[OrderToAsk, ...]:
    """Return the session's orders that work at the broker, each with the revision its row has now.

    Take them before the broker's open orders are read: an order whose row changes later is not known to be gone from
    that list.
    """
    # The revisions come first, so a change between the two reads makes a row look older than it is, never newer.
    states = await persister._order_revisions(session_id)
    working = {order_id: state for order_id, state in states.items() if state.status in WORKING_STATES}
    return tuple(
        replace(OrderToAsk.from_record(row), revision=working[row.order_id].revision)
        for row in (await persister.get_orders_by_session(session_id) if working else ())
        if row.order_id in working and row.status in WORKING_STATES
    )


def not_listed(captured: Sequence[OrderToAsk], open_orders: Sequence[BrokerOrder]) -> tuple[OrderToAsk, ...]:
    """Return the captured orders that the broker's open orders do not show, which have ended at the broker."""
    listed = {order.broker_order_id for order in open_orders}
    return tuple(target for target in captured if target.broker_order_id not in listed)


async def read_final_status(
    check: OrderCheck, captured: Sequence[OrderToAsk], open_orders: Sequence[BrokerOrder], *, at_recovery: bool
) -> list[Resolution]:
    """Read and write how each captured order ended that the broker's open orders no longer show.

    ``captured`` was taken before the open orders were read, and those of ``not_listed()`` were given to the check's
    ``add_working()``. The deals decide first, and the broker is asked about an order only when they do not make up its
    quantity. An order that the broker does not know becomes unresolved. A read that fails, or an order that the broker
    still reports as working, leaves the order for the next read, and ``at_recovery``, which has none, unresolved.
    """
    return [
        await check._final_status_of(target, at_recovery=at_recovery) for target in not_listed(captured, open_orders)
    ]


class FinalStatusNotReadError(RuntimeError):
    """Recovery could not settle how a working order ended: its row kept changing, or the result could not be saved."""


async def final_status_at_recovery(
    new_check: Callable[[UUID], OrderCheck],
    persister: LiveOrderPersister,
    session_ids: Sequence[UUID],
    read_open_orders: Callable[[], Awaitable[Sequence[BrokerOrder]]],
) -> tuple[list[Resolution], Sequence[BrokerOrder]]:
    """Make the final-status read of a deployment's sessions at recovery, which has no later read.

    Returns what it settled, and the open orders that it went by: every order of the sessions that still works is among
    them. When the row of an order changed meanwhile, the working orders are captured and the open orders read again.
    Reads that stay behind a row, and a result that cannot be saved, raise ``FinalStatusNotReadError``; the row is left as
    it is then.
    """
    settled: list[Resolution] = []
    changed: list[Resolution] = []
    for _ in range(_RECOVERY_READS):
        captured = {session_id: await capture_working(persister, session_id) for session_id in session_ids}
        open_orders = await read_open_orders()
        changed = []
        for session_id, rows in captured.items():
            gone = not_listed(rows, open_orders)
            if not gone:
                continue
            async with new_check(session_id) as check:
                # The deals of an order that stays in doubt are held back too, and kept for the session's next poll: a
                # part fill would show it as working, although recovery has not found it at the broker.
                check.add_working(gone)
                resolutions = await read_final_status(check, gone, open_orders, at_recovery=True)
            for resolution in resolutions:
                if resolution.write_failed:
                    raise FinalStatusNotReadError(
                        f"how order {resolution.target.client_order_id} ended could not be saved: {resolution.cause}"
                    )
                (changed if resolution.stale else settled).append(resolution)
        if not changed:
            return settled, open_orders
    orders = ", ".join(resolution.target.client_order_id for resolution in changed)
    raise FinalStatusNotReadError(f"the saved rows of orders {orders} changed during each of {_RECOVERY_READS} reads")


def order_events(resolution: Resolution, *, report_unresolved: bool) -> list[dict[str, Any]]:
    """Return the runtime alerts of a check's committed move, as flat events; an order that made no move has none.

    ``report_unresolved`` is false for a caller that reports each unresolved order itself.
    """
    if resolution.previous == resolution.committed:
        return []
    event = {
        "session_id": str(resolution.target.session_id),
        "client_order_id": resolution.target.client_order_id,
    }
    if resolution.committed == OrderStatus.REJECTED and resolution.previous in IN_DOUBT_STATES:
        metadata = (resolution.order.broker_metadata if resolution.order is not None else None) or {}
        return [{"event": "order_rejected", **event, "reason": metadata.get("rejection")}]
    if resolution.committed == OrderStatus.UNRESOLVED and report_unresolved:
        return [{"event": "order_unresolved", **event, "cause": resolution.cause}]
    return []
