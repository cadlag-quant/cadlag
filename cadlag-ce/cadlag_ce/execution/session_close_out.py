# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Close out one live or paper session: cancel its open orders, close its positions, record what the broker lacks."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, TypeVar

from cadlag_ce.core.domain import FillResult, OHLCVBar, OrderIntent
from cadlag_ce.core.exceptions import BrokerError, ConflictError
from cadlag_ce.core.order_comment import matches_client_order_id
from cadlag_ce.core.order_fsm import IN_DOUBT_STATES, WORKING_STATES, OrderStatus
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.adapters.broker_order_adapter import BrokerOrderAdapter, SendWatch
from cadlag_ce.execution.adapters.paper_order_adapter import PaperOrderAdapter
from cadlag_ce.execution.live_order_persister import (
    DroppedOrder,
    SaveNotConfirmedError,
    external_close_fill_id,
    internal_offset_fill_id,
    rejection_text,
    run_to_its_end,
)
from cadlag_ce.execution.order_resolution import (
    RETRIED_BY_THE_ASKS,
    Found,
    OrderCheck,
    capture_working,
    not_listed,
    one_attempt,
    order_events,
    read_final_status,
    unresolved_once,
)
from cadlag_ce.execution.session_ownership import owned_session

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterable, Iterator, Mapping, Sequence
    from uuid import UUID

    from cadlag_ce.core.broker_types import BrokerDeal, BrokerOrder
    from cadlag_ce.core.domain import FillRecord, OrderRecord
    from cadlag_ce.core.protocols import BarSource, OrderGateway
    from cadlag_ce.execution.adapters.base import OrderAdapter
    from cadlag_ce.execution.live_order_persister import LiveOrderPersister
    from cadlag_ce.execution.order_resolution import Resolution
    from cadlag_ce.execution.portfolio_book import PortfolioBook, Position

__all__ = [
    "CLOSE_OUT_FILL_SECONDS",
    "CloseOutContext",
    "CloseOutDeadline",
    "CloseOutProgress",
    "CloseOutResult",
    "CloseOutScope",
    "DroppedOrderNotSavedError",
    "ExternalClose",
    "SentOrder",
    "close_out_session",
    "confirm_close_outs",
    "prepare_close_out",
    "record_working_order",
    "save_dropped_orders",
    "save_not_confirmed",
    "send_saved_order",
]

_T = TypeVar("_T")

# The longest a live close-out waits for the fills of its closing orders.
CLOSE_OUT_FILL_SECONDS = 10.0

_BROKER_ERRORS = (BrokerError, OSError, TimeoutError)
# How a broker reports an order that has ended; every other status can still fill.
_ENDED_AT_THE_BROKER = frozenset({"filled", "cancelled", "expired", "rejected"})
# The broker's clock and the database's differ, so a deal can be stamped before its order's row was created.
_HISTORY_LOOKBACK = timedelta(days=1)
_QUANTITY_TOLERANCE = 1e-9
# The pause between two fill checks when the session has no bar to read.
_POLL_SECONDS = 0.1

_sleep = asyncio.sleep


def _now() -> float:
    return asyncio.get_running_loop().time()


class CloseOutDeadline:
    """The one time limit of a session's waits for fills, started by the first wait that has to wait.

    A stop's prepare step and its close-out of the same session share one, so the session waits at most
    ``CLOSE_OUT_FILL_SECONDS`` in total. The clock is stopped between the two, so the time a stop spends on the
    other sessions in between is not the session's.
    """

    def __init__(self) -> None:
        self._at: float | None = None
        # The time left once the clock was stopped; None until it was.
        self._left: float | None = None

    def remaining(self) -> float:
        """Return the seconds left, starting the clock if no wait has started it since it was last stopped."""
        now = _now()
        if self._at is None:
            self._at = now + (CLOSE_OUT_FILL_SECONDS if self._left is None else self._left)
        return self._at - now

    def stop_clock(self) -> None:
        """Keep the time left and stop counting; the next wait that has to wait counts it down again."""
        if self._at is not None:
            self._left = max(self._at - _now(), 0.0)
            self._at = None


@dataclass
class CloseOutProgress:
    """How far one attempt to close a session out has come, so that its next step does not repeat the work.

    A caller that takes the steps one by one passes the same one to each. A refusal or an interruption clears it, and
    the close-out uses its steps up. ``cancelled`` are the broker order IDs whose cancel the broker accepted, ``refused``
    those whose cancel it refused and that then left its list of open orders.
    """

    resolved: bool = False
    prepared: bool = False
    cancelled: set[str] = field(default_factory=set)
    refused: set[str] = field(default_factory=set)

    def clear(self) -> None:
        """Forget what was done; the next attempt does all of it."""
        self.resolved = self.prepared = False
        self.cancelled.clear()
        self.refused.clear()



@dataclass
class CloseOutScope:
    """The stop, the removal or the close-positions action that a close-out is a part of.

    ``closing`` are the sessions that it closes, besides the one that a close-out is for, and ``read_sessions`` reads
    the status of every session of the deployment, those with no chain and the removed ones included. The rest is what
    the attempt has done and seen so far: a stop's sessions share it, so an order of one of them is dealt with
    whichever session is being closed when the broker lists it.
    """

    closing: frozenset[UUID] = frozenset()
    read_sessions: Callable[[], Awaitable[Mapping[UUID, str]]] | None = None
    contexts: dict[UUID, CloseOutContext] = field(default_factory=dict)
    # The sessions that are closed out already, and the closing orders of the attempt.
    closed: set[UUID] = field(default_factory=set)
    sent: set[UUID] = field(default_factory=set)
    # Orders of sessions that are not closed which a list showed open although their rows say they have ended.
    seen_open: set[UUID] = field(default_factory=set)
    # What the last check of coverage saw: every order row, the orders that were plainly waiting, and what the sessions
    # hold that the book leaves out.
    rows: list[OrderRecord] = field(default_factory=list)
    waiting: set[UUID] = field(default_factory=set)
    held_off_the_book: dict[str, float] = field(default_factory=dict)
    # True once a list read during a send showed an order that makes that coverage unusable.
    appeared: bool = False
    _statuses: Mapping[UUID, str] | None = None

    async def sessions(self, session_id: UUID) -> tuple[UUID, ...]:
        """Return every session of the deployment, the given one and those being closed included, in session-ID order.

        They are read once: no session joins the deployment while one of its close-outs runs.
        """
        if self._statuses is None:
            self._statuses = {} if self.read_sessions is None else await self.read_sessions()
        return tuple(sorted({*self._statuses, *self.closing, session_id}))

    def removed(self, session_id: UUID | None) -> bool:
        """Return whether a session's chain was removed, so that no close-out can be asked for it any more."""
        return session_id is not None and (self._statuses or {}).get(session_id) in ("STOPPED", "STOPPING")


@dataclass(frozen=True)
class SentOrder:
    """What sending a saved order gave: its ``answer``, or ``None`` when there is no usable one, and why.

    ``row_unread`` is true when the answer could not be written and the row could not be read either.
    """

    answer: OrderResult | None
    cause: str = ""
    row_unread: bool = False


@dataclass(frozen=True)
class ExternalClose:
    """One position part recorded as closed outside the platform."""

    symbol: str
    direction: str
    quantity: float
    price: float
    order_id: UUID


@dataclass(frozen=True)
class CloseOutResult:
    """What a close-out recorded without a broker deal behind it."""

    external_closes: tuple[ExternalClose, ...] = ()


async def _nothing_to_read() -> None:
    return None


class _BookDealsOf(Protocol):
    def __call__(self, session_id: UUID, /, *, read: bool) -> Awaitable[bool]: ...


async def _no_book(_session_id: UUID, *, read: bool) -> bool:
    _ = read
    return False


def _nothing_owed() -> None:
    return None


def _nobody_told(_external: ExternalClose) -> None:
    return None


@dataclass
class CloseOutContext:
    """What a close-out needs to know about one session and how to reach its broker and its records.

    ``positions`` is the session's own open positions and ``other_net`` the signed net quantity the deployment's other
    sessions hold on a symbol (long positive). ``others_trading`` tells whether another session of the deployment
    trades a symbol. ``refresh_fills`` records the broker's new deals and applies every recorded fill the book lacks.
    ``fill_applied`` is told the ID of each external close and internal offset that a live close-out is about to apply
    to the book itself, and returns whether the book lacks it. ``deadline`` is the session's one limit for its waits
    for fills: a caller that prepares a session and then closes it out passes the same one to both, and the same
    ``progress``.

    ``repair_book`` brings the book up to date with the records and asks the broker for nothing; it raises
    ``SaveNotConfirmedError`` while it is not known whether a change of the session was saved. ``order_events``
    takes the alert of an order that the broker rejected or whose outcome is not known. ``refresh_others`` reads again
    what ``others_trading`` answers from. ``broker_timeout`` is the broker's request timeout, or ``None``.
    ``owe_repair`` notes that the book may lack what the records hold, for others that decide on the same book.
    ``run_owed_repairs`` runs the repairs that the book owes any session. ``book_deals_of`` brings what ``other_net`` counts
    up to date with another session, with ``read`` after recording that session's new deals, and returns whether
    ``other_net`` counts the session at all.
    ``external_closes`` are those recorded so far, also when the close-out ends early. ``late_external_close`` is told
    one that turns out to be recorded only after the close-out has ended. ``scope`` is what the close-out is a part of.
    """

    session_id: UUID
    chain_id: str
    strategy_version: str
    symbol: str
    interval: str
    mode: str
    book: Callable[[], PortfolioBook]
    positions: Callable[[], Sequence[Position]]
    other_net: Callable[[str], float]
    others_trading: Callable[[str], bool]
    order_adapter: OrderAdapter
    order_gateway: OrderGateway | None
    bar_source: BarSource | None
    persister: LiveOrderPersister
    next_client_order_id: Callable[[], str]
    order_counter: Callable[[], int]
    refresh_fills: Callable[[], Awaitable[None]]
    fill_applied: Callable[[str], bool]
    broker_timeout: float | None
    order_events: Callable[[dict[str, Any]], None]
    repair_book: Callable[[], Awaitable[None]]
    refresh_others: Callable[[], Awaitable[None]] = _nothing_to_read
    run_owed_repairs: Callable[[], Awaitable[None]] = _nothing_to_read
    book_deals_of: _BookDealsOf = _no_book
    owe_repair: Callable[[], None] = _nothing_owed
    late_external_close: Callable[[ExternalClose], None] = _nobody_told
    external_closes: list[ExternalClose] = field(default_factory=list)
    scope: CloseOutScope = field(default_factory=CloseOutScope)
    progress: CloseOutProgress = field(default_factory=CloseOutProgress)
    deadline: CloseOutDeadline = field(default_factory=CloseOutDeadline)
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)
    # True once the attempt has ended early.
    ended: bool = False

    def closes(self, session_id: UUID | None) -> bool:
        """Return whether the attempt closes a session, this one or another."""
        return session_id == self.session_id or session_id in self.scope.closing


async def _resolve_close_out(ctx: CloseOutContext) -> None:
    """Ask about the session's orders in doubt and do nothing else: the first step of a stop, for every session.

    A paper session has none. An order that stays in doubt raises ``ConflictError``.
    """
    if ctx.mode != "live":
        return
    with _one_attempt_of(ctx):
        await _resolve_orders_in_doubt(ctx)
    ctx.deadline.stop_clock()


async def prepare_close_out(ctx: CloseOutContext) -> None:
    """Resolve the session's orders in doubt, record its fills, cancel its open orders and record the fills again.

    Orders in doubt that this attempt has resolved already are not asked about again. A paper session has nothing to
    cancel. A refusal raises ``ConflictError`` and changes nothing else.
    """
    if ctx.mode != "live":
        return
    with _one_attempt_of(ctx):
        if not ctx.progress.resolved:
            await _resolve_orders_in_doubt(ctx)
        await _prepare_live(ctx)
    ctx.progress.prepared = True
    # The close-out that follows takes the time left, whatever the stop does for other sessions in between.
    ctx.deadline.stop_clock()


async def close_out_session(ctx: CloseOutContext) -> CloseOutResult:
    """Close the session's positions as far as the broker covers them and record the rest.

    Position parts that offset each other are recorded as internal offsets, and what the broker lacks as an
    external close. Raises ``ConflictError`` on any refusal; nothing is recorded as closed outside the platform then.
    What this attempt has resolved and prepared already is not done again.
    """
    if ctx.mode != "live":
        await _close_out_paper(ctx)
        return CloseOutResult()
    with _one_attempt_of(ctx):
        result = await _close_out_live(ctx)
    # What was cancelled stays known until the whole stop ends: another session's list can still show it.
    ctx.progress.resolved = ctx.progress.prepared = False
    ctx.scope.closed.add(ctx.session_id)
    ctx.deadline.stop_clock()
    return result


async def confirm_close_outs(scope: CloseOutScope) -> None:
    """Check, once a stop has closed out every session, that it still holds: the last step before it goes through.

    The open orders are read once more. An order of a closed session that shows only now is dealt with, and a session
    that holds a position again raises ``ConflictError``.
    """
    ctx = next((context for session_id, context in scope.contexts.items() if session_id in scope.closed), None)
    if ctx is None:
        return
    with _one_attempt_of(ctx):
        while True:
            await _finish_owed(ctx)
            if not await _clear_open_orders(ctx, await _read_open_orders(ctx)):
                break
        for owner in scope.contexts.values():
            await owner.repair_book()
            await _refuse_a_reopened_session(owner)


@contextmanager
def _one_attempt_of(ctx: CloseOutContext) -> Iterator[None]:
    """Turn a broker error into a refusal, and forget the attempt's progress on any failure or interruption.

    A write can have been saved when the attempt ends early, so a repair of the book is owed then.
    """
    ctx.scope.contexts[ctx.session_id] = ctx
    try:
        yield
    except BaseException as exc:
        ctx.ended = True
        ctx.progress.clear()
        ctx.owe_repair()
        if isinstance(exc, SaveNotConfirmedError):
            raise _not_confirmed(ctx, exc.session_ids[0]) from exc
        if isinstance(exc, _BROKER_ERRORS):
            raise _refusal(ctx, ctx.symbol, f"broker error: {exc}") from exc
        raise


@asynccontextmanager
async def _turn_of(owner: CloseOutContext, ctx: CloseOutContext) -> AsyncIterator[None]:
    """Serve another session of the same stop on its own time, with the clock of the present one stopped."""
    if owner is ctx:
        yield
        return
    ctx.deadline.stop_clock()
    try:
        yield
    except BaseException:
        owner.owe_repair()
        raise
    finally:
        owner.deadline.stop_clock()


async def send_saved_order(
    adapter: OrderAdapter,
    persister: LiveOrderPersister,
    intent: OrderIntent,
    quantity: float,
    *,
    order_id: UUID,
    client_order_id: str,
    session_id: UUID,
    answered: Callable[[OrderResult], None],
    answered_late: Callable[[OrderResult], None] | None = None,
    before_send: Callable[[Sequence[BrokerOrder]], str | None] | None = None,
    listed: Callable[[Sequence[BrokerOrder]], None] | None = None,
) -> SentOrder:
    """Send a live order that is saved as ``PENDING``, once, and write its answer to its row.

    ``answered`` is told the answer once it is known to be saved, also when the caller is cancelled meanwhile: what
    follows from it belongs there. An answer that proves saved only after this has returned goes to ``answered_late``
    instead. Any failure but a cancellation, and an answer that is no rejection and names no order, leave the order's
    outcome unknown: the broker has to be asked before anything else is sent.

    ``before_send`` and ``listed`` take the open orders that the send reads, as ``SendWatch`` says.
    """
    order_type = intent.order_type.upper()
    price = intent.limit_price if order_type == "LIMIT" else None
    report = partial(persister._memory.report, client_order_id)
    try:
        if isinstance(adapter, BrokerOrderAdapter):
            watch = SendWatch(reported=report)
            if before_send is not None and listed is not None:
                watch = SendWatch(report, before_send, listed)
            result = await adapter._submit_watched(
                intent.symbol, intent.direction, quantity, order_type, price, client_order_id, watch
            )
        else:
            result = await adapter.submit_order(
                symbol=intent.symbol,
                direction=intent.direction,
                quantity=quantity,
                order_type=order_type,
                price=price,
                client_order_id=client_order_id,
            )
            report(result.filled_quantity)
    except Exception as exc:
        return SentOrder(None, _cause(exc))
    if result.status.upper() != OrderStatus.REJECTED and not result.broker_order_id:
        return SentOrder(None, "the broker's answer names no order")
    # The answer belongs to the row that was saved, whatever ID it carries.
    result = replace(result, client_order_id=client_order_id)
    return await run_to_its_end(
        _save_answer(persister, intent, result, order_id, session_id, answered, answered_late or _nothing_more)
    )


def _nothing_more(_result: OrderResult) -> None:
    return None


async def _save_answer(
    persister: LiveOrderPersister,
    intent: OrderIntent,
    result: OrderResult,
    order_id: UUID,
    session_id: UUID,
    answered: Callable[[OrderResult], None],
    answered_late: Callable[[OrderResult], None],
) -> SentOrder:
    try:
        await persister.persist_order(intent, result, session_id)
    except SaveNotConfirmedError as exc:
        tell, told = [answered], list[bool]()

        def learned() -> None:
            told.append(True)
            tell[0](result)

        exc.when_saved(learned)
        # Asked once more before the outcome counts as unknown.
        unknown = await persister._confirm_saves({session_id})
        if told:
            return SentOrder(result)
        tell[0] = answered_late
        return SentOrder(None, _cause(exc), row_unread=unknown is not None)
    except Exception as exc:
        # A write that raises may have been committed all the same, so the row says what is known.
        try:
            saved = next(row for row in await persister.get_orders_by_session(session_id) if row.order_id == order_id)
        except Exception as read_error:
            return SentOrder(None, _cause(read_error), row_unread=True)
        if saved.status.upper() in IN_DOUBT_STATES or (saved.broker_order_id or "") != (result.broker_order_id or ""):
            # Nothing was saved, or another answer than this one.
            return SentOrder(None, _cause(exc))
    answered(result)
    return SentOrder(result)


def record_working_order(book: PortfolioBook, order: OrderRecord, filled: float) -> None:
    """Put a saved order that works at the broker in the book's working orders, or bring its entry up to date.

    ``filled`` is the quantity known to be filled: of its recorded deals, or of a report of the broker that is ahead of
    them. The entry never goes back behind what it shows already.
    """


    key = str(order.order_id)
    shown = book.snapshot(chain_id=order.chain_id, consume_intent_buffer=False).working_orders
    filled = max([filled, *(entry.filled_quantity for entry in shown if entry.order_id == key)])
    book.record_submission(
        OrderIntent(
            timestamp=order.timestamp,
            symbol=order.symbol,
            direction=order.direction,
            quantity=order.quantity,
            order_type=order.order_type,
            limit_price=order.limit_price,
            reason="saved_order",
            strategy_version=str(order.strategy_version_id),
            tag=order.tag,
            chain_id=order.chain_id,
        ),
        OrderResult(
            order_id=key,
            client_order_id=order.client_order_id,
            symbol=order.symbol,
            direction=order.direction,
            quantity=order.quantity,
            filled_quantity=filled,
            status=order.status.upper(),
            timestamp=order.timestamp,
            broker_order_id=order.broker_order_id,
        ),
    )


def _cause(error: Exception) -> str:
    return str(error) or type(error).__name__


def _refusal(ctx: CloseOutContext, symbol: str, answer: str) -> ConflictError:
    return _refused(ctx.session_id, symbol, answer)


def _refused(session_id: UUID, symbol: str, answer: str) -> ConflictError:
    return ConflictError(f"cannot close out session {session_id} on {symbol}: {answer}")


def _not_confirmed(ctx: CloseOutContext, session_id: UUID) -> ConflictError:
    return save_not_confirmed(ctx.session_id, ctx.symbol, session_id)


def save_not_confirmed(closing: UUID, symbol: str, session_id: UUID) -> ConflictError:
    """Return the refusal to close out a session while it is not known whether a change of ``session_id`` was saved."""
    return _refused(
        closing,
        symbol,
        f"the database did not confirm a saved change of session {session_id}, so nothing more was sent. Try again.",
    )


def _gateway(ctx: CloseOutContext) -> OrderGateway:
    if ctx.order_gateway is None:
        raise RuntimeError("a live close-out requires an order gateway")
    return ctx.order_gateway


def _signed(position: Position) -> float:
    return position.size if position.direction == "LONG" else -position.size


def _closing_direction(position: Position) -> str:
    return "SELL" if position.direction == "LONG" else "BUY"


# --- live ---


async def _cancel_after_refusal(ctx: CloseOutContext, closing_order_ids: list[UUID]) -> None:
    """Cancel the closing orders that a refused close-out left working, keeping the refusal that is being raised.

    Only this attempt's own closing orders are cancelled, and one whose outcome is not known is not: the retry asks
    about it first. A cancelled one is marked only when the broker no longer lists it, and the retry has to prove the
    deals complete of each one that the broker cancelled or no longer lists.
    """
    memory = ctx.persister._memory
    with suppress(Exception):
        if await ctx.persister._confirm_saves(await ctx.scope.sessions(ctx.session_id)) is None:
            accepted: list[OrderRecord] = []
            refused: list[OrderRecord] = []
            for record in await ctx.persister.get_orders_by_session(ctx.session_id):
                if record.order_id not in closing_order_ids or not _works_at_the_broker(record):
                    continue
                with suppress(*_BROKER_ERRORS):
                    if await _gateway(ctx).cancel_order(str(record.broker_order_id)):
                        memory.await_proof(record, str(record.broker_order_id))
                        accepted.append(record)
                    else:
                        refused.append(record)
            if accepted or refused:
                listed = {record.order_id for _, record in await _read_open_orders(ctx)}
                for record in refused:
                    if record.order_id not in listed:
                        memory.await_proof(record, str(record.broker_order_id))
                for record in accepted:
                    if record.order_id not in listed:
                        await _mark_cancelled(ctx, record)
    with suppress(Exception):
        await ctx.repair_book()



async def _finish_owed(ctx: CloseOutContext) -> None:
    """Finish what an earlier step of any session of the deployment left open, or refuse.

    That is a change whose save is not confirmed, the rejection of a closing order that was not sent, and the broker
    order ID of a late order.
    """
    sessions = await ctx.scope.sessions(ctx.session_id)
    unknown = await ctx.persister._confirm_saves(sessions)
    if unknown is not None:
        raise _not_confirmed(ctx, unknown)
    try:
        await save_dropped_orders(ctx.persister, sessions, ctx.order_events)
    except DroppedOrderNotSavedError as exc:
        raise _refusal(ctx, exc.symbol, f"{exc}. Try again.") from exc
    await _save_tickets(ctx)


class DroppedOrderNotSavedError(RuntimeError):
    """The rejection of a closing order that was not sent could not be saved; the order may not be asked about."""

    def __init__(self, dropped: DroppedOrder, cause: str) -> None:
        self.symbol = dropped.intent.symbol
        super().__init__(
            f"closing order {dropped.result.client_order_id} was not sent, and that could not be saved: {cause}"
        )


async def save_dropped_orders(
    persister: LiveOrderPersister, session_ids: Collection[UUID], order_events: Callable[[dict[str, Any]], None]
) -> None:
    """Save the rejection of each of the sessions' closing orders that was not sent, and raise its one alert.

    It comes before any order is asked about: the broker never got these. One that cannot be saved stays known and
    raises ``DroppedOrderNotSavedError``.
    """
    memory = persister._memory
    for order_id, dropped in list(memory.dropped.items()):
        if dropped.session_id not in session_ids:
            continue

        def saved(order_id: UUID = order_id, dropped: DroppedOrder = dropped) -> None:
            memory.dropped.pop(order_id, None)
            order_events(
                {
                    "event": "order_rejected",
                    "session_id": str(dropped.session_id),
                    "client_order_id": str(dropped.result.client_order_id),
                    "reason": str(dropped.result.error_message),
                }
            )

        try:
            await persister.persist_order(dropped.intent, dropped.result, dropped.session_id)
        except SaveNotConfirmedError as exc:
            exc.when_saved(saved)
            raise
        except Exception as exc:
            raise DroppedOrderNotSavedError(dropped, _cause(exc)) from exc
        saved()


def _forget(kept: dict[UUID, _T], order_id: UUID) -> None:
    kept.pop(order_id, None)


async def _save_tickets(ctx: CloseOutContext) -> None:
    """Save the broker order ID of each late order that was seen open.

    One of a session that is being closed has to be saved before anything else is done with the order. One of another
    session that cannot be saved stays known.
    """
    sessions = await ctx.scope.sessions(ctx.session_id)
    tickets = ctx.persister._memory.unsaved_tickets
    for order_id, (record, ticket) in list(tickets.items()):
        session_id = record.session_id
        if session_id is None or session_id not in sessions:
            continue
        try:
            async with owned_session(session_id):
                await ctx.persister._record_observed_ticket(order_id, ticket)
        except SaveNotConfirmedError as exc:
            exc.when_saved(partial(_forget, tickets, order_id))
            raise
        except Exception:
            rows = await ctx.persister.get_orders_by_session(session_id)
            if not any(row.order_id == order_id and row.broker_order_id == ticket for row in rows):
                if ctx.closes(session_id):
                    raise
                continue
        _forget(tickets, order_id)


async def _resolve_orders_in_doubt(ctx: CloseOutContext) -> None:
    """Ask the broker once about each of the session's orders in doubt, before anything is cancelled.

    The asks share the session's limit. The book is brought up to date whatever they find, so an order found working
    is in it again. An order that stays in doubt raises ``ConflictError``, which names it.
    """
    await _finish_owed(ctx)
    try:
        doubtful = await _ask_about_orders_in_doubt(ctx)
    except BaseException:
        with suppress(Exception):
            await ctx.repair_book()
        raise
    if doubtful is not None:
        with suppress(Exception):
            await ctx.repair_book()
        raise await _still_in_doubt(ctx, doubtful)
    await ctx.repair_book()
    ctx.progress.resolved = True


async def _ask_about_orders_in_doubt(ctx: CloseOutContext) -> Resolution | None:
    """Return the first order that stays in doubt after one ask about each, or ``None``."""
    doubtful: Resolution | None = None
    async with _order_check(ctx) as check:
        if check.targets:
            with suppress(*RETRIED_BY_THE_ASKS):
                await check.read_session()
        for target in check.targets:
            ask = one_attempt if target.status == OrderStatus.PENDING else unresolved_once
            resolution = await ask(check, target)
            if resolution.in_doubt and doubtful is None:
                doubtful = resolution
    return doubtful


def _order_check(ctx: CloseOutContext) -> OrderCheck:
    # The limit's clock starts with the first call to the broker, and a check of no order makes none.
    return OrderCheck(
        _gateway(ctx),
        ctx.persister,
        ctx.session_id,
        ctx.broker_timeout,
        time_left=ctx.deadline.remaining,
        settled=partial(_take_resolution, ctx),
    )


def _take_resolution(ctx: CloseOutContext, resolution: Resolution) -> None:
    """Raise the alert of an order's saved move, and put an order found working in the book as the broker reports it."""
    for event in order_events(resolution, report_unresolved=True):
        ctx.order_events(event)
    if resolution.order is not None and resolution.order.status.upper() in WORKING_STATES:
        found = resolution.observation
        reported = found.order.filled_quantity if isinstance(found, Found) else 0.0
        record_working_order(ctx.book(), resolution.order, reported)


async def _still_in_doubt(ctx: CloseOutContext, resolution: Resolution) -> ConflictError:
    """Return the refusal for an order that stays in doubt: what was learned may only not be known to be saved."""
    unknown = await ctx.persister._confirm_saves({ctx.session_id}) if resolution.write_failed else None
    return _unresolved(ctx, resolution) if unknown is None else _not_confirmed(ctx, unknown)


def _unresolved(ctx: CloseOutContext, resolution: Resolution) -> ConflictError:
    cause = resolution.cause or "the broker does not have it, and it may still arrive"
    client_order_id = resolution.target.client_order_id
    return _refusal(ctx, ctx.symbol, f"order {client_order_id} is unresolved: {cause}; retry the close-out")


async def _prepare_live(ctx: CloseOutContext) -> None:
    await ctx.refresh_fills()
    await _cancel_every_open_order(ctx)
    # A fill that landed while the orders were cancelled is counted before positions are read.
    await ctx.refresh_fills()
    await _wait_for_confirmed_fills(ctx)


async def _wait_for_confirmed_fills(ctx: CloseOutContext) -> None:
    """Wait for the deals of every filled quantity that the broker reported, so that its position is in the book.

    A stop prepares every session before it works out any session's coverage, which counts what the others hold. An
    order that has ended waits too. Only the deals of the orders waited for are read, and no bar.
    """
    while awaited := await _orders_awaiting_recorded_fills(ctx):
        await _record_deals_of_orders(ctx, {str(order.broker_order_id): order for order in awaited})
        if not await _orders_awaiting_recorded_fills(ctx):
            return
        remaining = ctx.deadline.remaining()
        if remaining <= 0.0:
            raise _deal_not_recorded(ctx)
        await _sleep(min(_POLL_SECONDS, remaining))


async def _close_out_live(ctx: CloseOutContext) -> CloseOutResult:
    # Every wait for fills of this session, its prepare step's included, shares one limit.
    deadline = ctx.deadline
    if not ctx.progress.resolved:
        await _resolve_orders_in_doubt(ctx)
    if ctx.progress.prepared:
        # A fill that landed while the stop served the other sessions is counted.
        await ctx.refresh_fills()
    else:
        await _prepare_live(ctx)
    # An order that the broker lists only by now is dealt with before anything is closed.
    await _cancel_every_open_order(ctx)
    await _wait_for_confirmed_fills(ctx)
    closes, uncovered = await _coverage(ctx)
    await ctx.refresh_others()
    _refuse_shortfall_on_traded_symbol(ctx, uncovered)

    closing_order_ids: list[UUID] = []
    try:
        for position, quantity in closes:
            if ctx.scope.appeared:
                # The coverage counts no longer, so the rest is worked out again below.
                break
            await _submit_closing_order(ctx, position, quantity, closing_order_ids)
        await ctx.refresh_fills()
        if closing_order_ids:
            await _wait_for_fills(ctx, closing_order_ids, deadline)

        # The broker is read once more: only what it still does not cover is closed outside the platform.
        await ctx.refresh_fills()
        await _cancel_every_open_order(ctx)
        await _wait_for_confirmed_fills(ctx)
        closes, uncovered = await _coverage(ctx)
        if closes:
            symbols = ", ".join(sorted({position.symbol for position, _ in closes}))
            raise _refusal(ctx, symbols, "the broker covers a quantity it did not cover before; retry the close-out")
        await ctx.refresh_others()
        _refuse_shortfall_on_traded_symbol(ctx, uncovered)
        _ensure_no_working_orders(ctx)
    except (ConflictError, SaveNotConfirmedError, *_BROKER_ERRORS):
        if closing_order_ids:
            await _cancel_after_refusal(ctx, closing_order_ids)
        raise
    offsets, shortfalls = _split_offsets(uncovered)
    # What an earlier attempt recorded is in the book before anything is added to it.
    await ctx.repair_book()
    await _record_internal_offsets(ctx, offsets)
    for position, quantity in shortfalls:
        # A cancellation waits for the whole step, so an external close is never recorded without its alert.
        await run_to_its_end(_record_external_close(ctx, position, quantity))
    _ensure_flat(ctx)
    return CloseOutResult(external_closes=tuple(ctx.external_closes))


def _works_at_the_broker(record: OrderRecord) -> bool:
    return record.broker_order_id is not None and record.status.upper() in WORKING_STATES


# --- the open orders that the broker lists ---


def _rows_of(
    rows: Sequence[OrderRecord], open_orders: Sequence[BrokerOrder]
) -> tuple[list[tuple[BrokerOrder, OrderRecord]], OrderRecord | None]:
    """Return each open order that has exactly one of the rows, with that row, and a row that cannot be told apart.

    Two open orders under one row, or one under two rows, are in no pair: which is which cannot be told.
    """
    found = [(order, [row for row in rows if _is_order_of(row, order)]) for order in open_orders]
    times: dict[UUID, int] = {}
    for _, matches in found:
        for row in matches:
            times[row.order_id] = times.get(row.order_id, 0) + 1
    unclear = next(
        (row for _, matches in found for row in matches if len(matches) > 1 or times[row.order_id] > 1), None
    )
    pairs = [(order, matches[0]) for order, matches in found if len(matches) == 1 and times[matches[0].order_id] == 1]
    return pairs, unclear


def _is_order_of(record: OrderRecord, order: BrokerOrder) -> bool:
    if record.broker_order_id is not None and record.broker_order_id == order.broker_order_id:
        return True
    return record.client_order_id is not None and matches_client_order_id(order.client_order_id, record.client_order_id)



def _remember(ctx: CloseOutContext, order: BrokerOrder, record: OrderRecord) -> None:
    """Keep what a list shows of one order, before anything is done about it."""
    memory, status = ctx.persister._memory, record.status.upper()
    memory.report(record.client_order_id, order.filled_quantity)
    memory.proven.discard(record.order_id)
    if status == OrderStatus.REJECTED and record.broker_order_id is None:
        memory.unsaved_tickets.setdefault(record.order_id, (record, order.broker_order_id))
    if not ctx.closes(record.session_id) and status not in WORKING_STATES | IN_DOUBT_STATES:
        ctx.scope.seen_open.add(record.order_id)


async def _read_open_orders(ctx: CloseOutContext) -> list[tuple[BrokerOrder, OrderRecord]]:
    """Return the open orders at the broker of every session of the deployment, each with its row.

    What the list shows is kept first, for each order in it, and the broker order ID of a late order is saved.
    """
    open_orders = await _gateway(ctx).get_open_orders()
    pairs, unclear = _rows_of(await _rows_of_the_deployment(ctx), open_orders)
    for order, record in pairs:
        _remember(ctx, order, record)
    if unclear is not None:
        raise _refusal(
            ctx,
            unclear.symbol,
            f"the broker lists more than one order under order {unclear.client_order_id}; "
            "cancel them at the broker and retry the close-out",
        )
    await _save_tickets(ctx)
    return pairs


async def _rows_of_the_deployment(ctx: CloseOutContext) -> list[OrderRecord]:
    rows: list[OrderRecord] = []
    for session_id in await ctx.scope.sessions(ctx.session_id):
        rows += await ctx.persister.get_orders_by_session(session_id)
    return rows


async def _late_orders_of(ctx: CloseOutContext, session_id: UUID) -> dict[str, OrderRecord]:
    """Return a session's late orders by broker order ID: those saved, and those seen whose ID could not be saved."""
    late = {str(record.broker_order_id): record for record in await ctx.persister._late_order_rows(session_id)}
    for record, ticket in ctx.persister._memory.unsaved_tickets.values():
        if record.session_id == session_id:
            late[ticket] = record
    return late


async def _orders_to_prove(ctx: CloseOutContext, session_id: UUID) -> dict[str, OrderRecord]:
    """Return a session's orders whose deals have to be proven complete and are not, by broker order ID.

    Those are its late orders and the orders that a close-out cancelled or tried to cancel, whatever their rows say. The
    attempt's closing orders are left out.
    """
    memory = ctx.persister._memory
    orders = await _late_orders_of(ctx, session_id)
    if any(owner == session_id for owner, _ in memory.awaiting_proof.values()):
        for record in await ctx.persister.get_orders_by_session(session_id):
            if memory.lacks_proof(record.order_id):
                _, ticket = memory.awaiting_proof[record.order_id]
                orders.setdefault(ticket, record)
    return {
        ticket: record
        for ticket, record in orders.items()
        if record.order_id not in memory.proven and record.order_id not in ctx.scope.sent
    }


async def _cancel_every_open_order(ctx: CloseOutContext) -> None:
    """Cancel the session's open orders at the broker until the broker lists no other one, and record the fills.

    An order can show at the broker while the one before it is dealt with. The attempt's closing orders are left alone.
    """
    while await _cancel_open_orders(ctx):
        # A fill that landed while the orders were cancelled is counted.
        await ctx.refresh_fills()


async def _cancel_open_orders(ctx: CloseOutContext) -> bool:
    """Take the next step with the session's open orders, and return whether there was one to take.

    First every order that works or is listed is cancelled, once in the attempt. An order whose cancel was accepted is
    marked cancelled only when a later list no longer shows it, and while it is listed the time left is waited. Then the
    deals of each late order, and of each order that this or an earlier attempt cancelled or tried to cancel, are proven
    complete once it is gone, with no other cancel. A row of these that still works is then settled.
    """
    progress, memory = ctx.progress, ctx.persister._memory
    pairs = await _read_open_orders(ctx)
    listed = {
        order.broker_order_id: record
        for order, record in pairs
        if record.session_id == ctx.session_id and record.order_id not in ctx.scope.sent
    }
    late = await _late_orders_of(ctx, ctx.session_id)
    targets = dict(listed)
    for record in await ctx.persister.get_orders_by_session(ctx.session_id):
        ticket = str(record.broker_order_id)
        if not _works_at_the_broker(record) or record.order_id in ctx.scope.sent or ticket in listed:
            continue
        if ticket in progress.cancelled:
            await _mark_cancelled(ctx, record)
        elif record.order_id not in memory.awaiting_proof:
            targets[ticket] = record
    targets = {ticket: record for ticket, record in targets.items() if ticket not in progress.cancelled}
    for ticket, record in targets.items():
        await _cancel_order(ctx, record, ticket, late=ticket in late)
    if targets:
        return True
    if listed:
        ticket, record = next(iter(listed.items()))
        remaining = ctx.deadline.remaining()
        if remaining <= 0.0:
            raise _refusal(
                ctx, record.symbol, f"the broker accepted the cancel of order {ticket} but still lists it. Try again."
            )
        await _sleep(min(_POLL_SECONDS, remaining))
        return True
    # The broker lists none of them any more, those that an earlier attempt saw open included.
    unproven = await _orders_to_prove(ctx, ctx.session_id)
    for ticket, record in unproven.items():
        await _prove_deals_complete(ctx, record, ticket, cancel_refused=ticket in progress.refused)
        memory.proven.add(record.order_id)
    unsettled = [
        record
        for record in await ctx.persister.get_orders_by_session(ctx.session_id)
        if record.order_id in memory.awaiting_proof
        and record.order_id not in ctx.scope.sent
        and _works_at_the_broker(record)
    ]
    for record in unsettled:
        await _settle_proven_row(ctx, record)
    return bool(unproven or unsettled)



async def _settle_proven_row(ctx: CloseOutContext, record: OrderRecord) -> None:
    """Record how an order ended whose deals are proven complete and whose row still says that it works.

    The row is read after the proof saved its last deal, and the open orders after the row. A row that the read leaves
    working, or whose outcome is not known then, raises ``ConflictError``, and the retry settles it. An order that the
    broker lists again is left to the next step.
    """
    captured = [row for row in await capture_working(ctx.persister, ctx.session_id) if row.order_id == record.order_id]
    # Read before the check owns the session: a late order's ID can have to be saved.
    open_orders = [order for order, _ in await _read_open_orders(ctx)]
    gone = not_listed(captured, open_orders)
    if not gone:
        return
    async with _order_check(ctx) as check:
        check.add_working(gone)
        [resolution] = await read_final_status(check, gone, open_orders, at_recovery=False)
    await ctx.repair_book()
    if resolution.in_doubt:
        raise await _still_in_doubt(ctx, resolution)
    if resolution.status in WORKING_STATES:
        raise _refusal(
            ctx,
            record.symbol,
            f"the book still holds a working order: the broker no longer lists order {record.broker_order_id} "
            f"({record.client_order_id}), and how it ended could not be recorded: "
            f"{resolution.cause or 'its row changed meanwhile'}; retry the close-out",
        )


async def _cancel_order(ctx: CloseOutContext, record: OrderRecord, ticket: str, *, late: bool) -> None:
    """Cancel one order; wait for its deal instead when the broker refuses and no longer lists it."""
    if record.status.upper() in IN_DOUBT_STATES:
        raise _refusal(
            ctx, record.symbol, f"order {record.client_order_id} is unresolved and the broker lists it; retry"
        )
    recorded = (await _recorded_quantities(ctx)).get(record.order_id, 0.0)
    if await _gateway(ctx).cancel_order(ticket):
        ctx.progress.cancelled.add(ticket)
        if not late:
            ctx.persister._memory.await_proof(record, ticket)
        return
    # The broker did not cancel it: it may have filled meanwhile, which is no refusal.
    await ctx.refresh_fills()
    if ticket in {order.broker_order_id for order, _ in await _read_open_orders(ctx)}:
        raise _refusal(ctx, record.symbol, f"the broker refused to cancel its open order {ticket}")
    ctx.progress.refused.add(ticket)
    if not late:
        ctx.persister._memory.await_proof(record, ticket)
        await _wait_for_the_deal(ctx, record, ticket, recorded)



async def _clear_open_orders(ctx: CloseOutContext, pairs: Sequence[tuple[BrokerOrder, OrderRecord]]) -> bool:
    """Deal with the orders of the sessions being closed that are not accounted for, and return whether there was one.

    That is one that ``pairs`` lists open, a late or cancelled order whose deals are not proven complete and an order
    with a reported fill whose deals are not recorded: a read during a send can have shown an order that no later list
    shows. Each session's are dealt with on its own time. The attempt's closing orders are left alone. A session that was
    closed out before and holds a position now raises ``ConflictError``.
    """
    sessions: dict[UUID, OrderRecord] = {}
    for _, record in pairs:
        if record.session_id is not None and ctx.closes(record.session_id) and record.order_id not in ctx.scope.sent:
            sessions.setdefault(record.session_id, record)
    for session_id, owner in ctx.scope.contexts.items():
        if session_id not in sessions and (missing := await _not_accounted_for(owner)) is not None:
            sessions[session_id] = missing
    for session_id, record in sorted(sessions.items()):
        served = ctx if session_id == ctx.session_id else ctx.scope.contexts.get(session_id)
        if served is None:
            raise _another_sessions_order(ctx, record, "in doubt")
        async with _turn_of(served, ctx):
            await _cancel_every_open_order(served)
            await _wait_for_confirmed_fills(served)
            await served.refresh_fills()
            await _refuse_a_reopened_session(served)
    return bool(sessions)


async def _not_accounted_for(ctx: CloseOutContext) -> OrderRecord | None:
    """Return an order of the session whose deals are not proven complete, or whose reported fill is not recorded."""
    for record in (await _orders_to_prove(ctx, ctx.session_id)).values():
        return record
    orders = await ctx.persister.get_orders_by_session(ctx.session_id)
    fills = await ctx.persister.get_fills_by_session(ctx.session_id)
    open_reports = ctx.persister._memory.filled_with_no_deal(orders, fills)
    return next((order for order in open_reports if order.order_id not in ctx.scope.sent), None)


async def _refuse_a_reopened_session(owner: CloseOutContext) -> None:
    held = list(owner.positions())
    if owner.session_id not in owner.scope.closed or not held:
        return
    orders = {order.order_id: order for order in await owner.persister.get_orders_by_session(owner.session_id)}
    fills = await owner.persister.get_fills_by_session(owner.session_id)
    tickets = [orders[fill.order_id].broker_order_id for fill in fills if fill.order_id in orders]
    ticket = next((ticket for ticket in reversed(tickets) if ticket is not None), "unknown")
    raise _refusal(
        owner,
        held[0].symbol,
        f"a later check found a fill of order {ticket}, so this session holds a position again. Try again.",
    )



async def _prove_deals_complete(
    ctx: CloseOutContext, record: OrderRecord, ticket: str, *, cancel_refused: bool
) -> None:
    """Wait until the recorded deals of an order that the broker no longer lists are proven to be all of them.

    They are when they reach the order's quantity, or what the broker reports as filled once the order has ended. One
    deal of several proves nothing, nor does a broker that cannot be asked, has no such order or reports it as still
    working. Without the proof within the session's limit the close-out is refused, and so it is after a refused cancel
    with no deal recorded, whatever the broker reports: the order can have filled a moment ago.
    """
    reported: float | None = None
    while True:
        recorded = (await _recorded_quantities(ctx)).get(record.order_id, 0.0)
        if recorded + _QUANTITY_TOLERANCE >= record.quantity:
            return
        with suppress(*_BROKER_ERRORS):
            await _record_deals_of_orders(ctx, {ticket: record}, within_the_limit=True)
            recorded = (await _recorded_quantities(ctx)).get(record.order_id, 0.0)
            if recorded + _QUANTITY_TOLERANCE >= record.quantity:
                return
        if reported is None:
            with suppress(*_BROKER_ERRORS):
                reported = await _reported_filled(ctx, record, ticket)
        owed = cancel_refused and recorded <= _QUANTITY_TOLERANCE
        if reported is not None and recorded + _QUANTITY_TOLERANCE >= reported and not owed:
            return
        remaining = ctx.deadline.remaining()
        if remaining <= 0.0:
            break
        await _sleep(min(_POLL_SECONDS, remaining))
    ended = "the broker has not reported how the order ended" if reported is None else f"it reports {reported:g} filled"
    raise _refusal(
        ctx,
        record.symbol,
        f"the broker no longer lists order {ticket} ({record.client_order_id}); {ended} and deals for {recorded:g} "
        f"are recorded after {CLOSE_OUT_FILL_SECONDS:g} seconds; retry the close-out",
    )




async def _record_deals_of_orders(
    ctx: CloseOutContext, orders: Mapping[str, OrderRecord], *, within_the_limit: bool = False
) -> None:
    """Record the new deals of some of the session's orders, by broker order ID, and apply them to the book.

    They are read from before the first of the orders, so one that the session's own reads start after is found too. A
    deal can be saved when this is cut short, so the repair is owed on every early exit, once the session is free.
    """
    if not orders:
        return
    try:
        await _save_deals_of_orders(ctx, ctx.session_id, orders, within_the_limit=within_the_limit)
        await ctx.repair_book()
    except BaseException:
        ctx.owe_repair()
        raise


async def _save_deals_of_orders(
    ctx: CloseOutContext, session_id: UUID, orders: Mapping[str, OrderRecord], *, within_the_limit: bool
) -> None:
    """Save the new deals of a session's orders; the session is owned from the read to the last write."""
    since = min(record.created_at for record in orders.values()) - _HISTORY_LOOKBACK

    async def read() -> list[BrokerDeal]:
        return await _gateway(ctx).get_deals(from_date=since, broker_order_ids=set(orders))

    async with owned_session(session_id):
        unknown = await ctx.persister._confirm_saves({session_id})
        if unknown is not None:
            raise SaveNotConfirmedError({unknown})
        deals = await (_within_the_limit(ctx, read) if within_the_limit else read())
        await ctx.persister._save_deals(session_id, deals)


async def _reported_filled(ctx: CloseOutContext, record: OrderRecord, ticket: str) -> float | None:
    """Return what the broker reports as filled of an order that has ended, or ``None`` when it reports no end."""
    since = record.created_at - _HISTORY_LOOKBACK
    order = await _within_the_limit(ctx, lambda: _gateway(ctx).resolve_order(str(record.client_order_id), since))
    if order is None or order.broker_order_id != ticket:
        return None
    filled = order.quantity if order.status == "filled" else order.filled_quantity
    ctx.persister._memory.report(record.client_order_id, filled)
    return filled if order.status in _ENDED_AT_THE_BROKER else None


async def _within_the_limit(ctx: CloseOutContext, call: Callable[[], Awaitable[_T]]) -> _T:
    """Make one call to the broker in the time left; none is started when there is none."""
    left = ctx.deadline.remaining()
    if left <= 0.0:
        raise TimeoutError("no time left to ask the broker")
    async with asyncio.timeout(left):
        return await call()


async def _wait_for_the_deal(ctx: CloseOutContext, record: OrderRecord, ticket: str, before: float) -> None:
    """Wait for the deal of an order whose cancel the broker refused and that it no longer lists.

    The order may have just filled, with its deal not listed yet; one that expired or was rejected never gets a deal.
    Only a deal that is not among the quantity ``before`` the cancel ends the wait, whatever the order's row says. With
    none within the session's limit the row is marked cancelled, so that the retry no longer targets it, and the
    close-out is refused: the retry goes on only once the order's deals are proven complete. Only the deals of this
    order are read, and no bar.
    """
    while True:
        recorded = (await _recorded_quantities(ctx)).get(record.order_id, 0.0)
        if recorded > before + _QUANTITY_TOLERANCE or recorded + _QUANTITY_TOLERANCE >= record.quantity:
            return
        remaining = ctx.deadline.remaining()
        if remaining <= 0.0:
            break
        await _sleep(min(_POLL_SECONDS, remaining))
        await _record_deals_of_orders(ctx, {ticket: record})
    for current in await ctx.persister.get_orders_by_session(ctx.session_id):
        if current.order_id == record.order_id and _works_at_the_broker(current):
            await _mark_cancelled(ctx, current)
    raise _refusal(
        ctx,
        record.symbol,
        f"the broker no longer lists order {ticket}, which it refused to cancel, "
        f"and its deal is not recorded within {CLOSE_OUT_FILL_SECONDS:g} seconds; retry the close-out",
    )


async def _mark_cancelled(ctx: CloseOutContext, record: OrderRecord) -> None:
    await ctx.persister.mark_order_cancelled(record.order_id)
    ctx.book().remove_working_order(str(record.order_id))


async def _broker_net_quantities(ctx: CloseOutContext) -> dict[str, float]:
    nets: dict[str, float] = {}
    for position in await _gateway(ctx).get_positions():
        sign = 1.0 if position.side.lower() in {"buy", "long"} else -1.0
        nets[position.symbol] = nets.get(position.symbol, 0.0) + sign * position.quantity
    return nets


# --- coverage ---



async def _coverage(ctx: CloseOutContext) -> tuple[list[tuple[Position, float]], list[tuple[Position, float]]]:
    """Work out what the broker covers, and return it only when the open orders read afterwards bear it out.

    An open order of a session being closed, or a deal recorded meanwhile, has the coverage worked out again. An order
    of another session that could have changed the account's position raises ``ConflictError``.
    """
    scope = ctx.scope
    while True:
        scope.appeared = False
        await _finish_owed(ctx)
        await ctx.run_owed_repairs()
        before = await _bring_others_up_to_date(ctx)
        nets = await _broker_net_quantities(ctx)
        pairs = await _read_open_orders(ctx)
        if await _clear_open_orders(ctx, pairs):
            continue
        after = await _records_of_the_deployment(ctx)
        if after.recorded != before.recorded:
            await ctx.refresh_fills()
            continue
        await _refuse_for_other_sessions(ctx, after, pairs)
        _refuse_unrecorded_fills(ctx, after)
        scope.rows = after.orders
        return _plan(ctx, nets)


@dataclass
class _DeploymentRecords:
    """The saved orders and fills of every session of the deployment, read one after the other."""

    orders: list[OrderRecord]
    fills: list[FillRecord]

    @property
    def recorded(self) -> set[UUID]:
        """The IDs of the recorded fills."""
        return {fill.fill_id for fill in self.fills}


async def _records_of_the_deployment(ctx: CloseOutContext) -> _DeploymentRecords:
    records = _DeploymentRecords([], [])
    for session_id in await ctx.scope.sessions(ctx.session_id):
        records.orders += await ctx.persister.get_orders_by_session(session_id)
        records.fills += await ctx.persister.get_fills_by_session(session_id)
    return records


async def _bring_others_up_to_date(ctx: CloseOutContext) -> _DeploymentRecords:
    """Record and book the new deals of the sessions that are not closed, once, before the positions are read.

    Their orders whose deals have to be proven complete are asked about once. A filled quantity of theirs that the
    broker reported and whose deals are not all recorded raises ``ConflictError``, since what they hold is not known then.
    """
    persister, held = ctx.persister, dict[str, float]()
    symbols = _symbols_with_a_net(ctx)
    for session_id in await ctx.scope.sessions(ctx.session_id):
        if ctx.closes(session_id):
            continue
        orders, fills = (
            await persister.get_orders_by_session(session_id),
            await persister.get_fills_by_session(session_id),
        )
        read = _can_get_a_deal(orders, _quantities_of(fills))
        counted = await ctx.book_deals_of(session_id, read=read)
        to_prove = {
            ticket: record
            for ticket, record in (await _orders_to_prove(ctx, session_id)).items()
            if record.symbol in symbols
        }
        if read:
            if await _record_their_own_deals(ctx, session_id, to_prove):
                await ctx.book_deals_of(session_id, read=False)
            fills = await persister.get_fills_by_session(session_id)
        if not counted:
            _add_net(held, orders, fills)
        await _ask_once_for_the_proof(ctx, to_prove, _quantities_of(fills))
    ctx.scope.held_off_the_book = held
    records = await _records_of_the_deployment(ctx)
    _refuse_unrecorded_fills(ctx, records)
    return records


def _can_get_a_deal(orders: Iterable[OrderRecord], filled: dict[UUID, float]) -> bool:
    """Return whether the broker can hold a deal of the orders that is not recorded: not once each is filled whole."""
    return any(
        order.broker_order_id is not None and filled.get(order.order_id, 0.0) + _QUANTITY_TOLERANCE < order.quantity
        for order in orders
    )


def _add_net(held: dict[str, float], orders: Iterable[OrderRecord], fills: Iterable[FillRecord]) -> None:
    by_id = {order.order_id: order for order in orders}
    for fill in fills:
        order = by_id[fill.order_id]
        sign = 1.0 if order.direction.upper() == "BUY" else -1.0
        held[order.symbol] = held.get(order.symbol, 0.0) + sign * abs(fill.quantity)


async def _record_their_own_deals(ctx: CloseOutContext, session_id: UUID, to_prove: Mapping[str, OrderRecord]) -> bool:
    """Save the orders' own deals, which the read of their session can start after, and return whether any can be.

    A broker that cannot be asked proves nothing, and the orders are asked about all the same.
    """
    # A deal can only be saved under a broker order ID that is saved on its order.
    orders = {ticket: record for ticket, record in to_prove.items() if record.broker_order_id == ticket}
    if orders:
        with suppress(*_BROKER_ERRORS):
            await _save_deals_of_orders(ctx, session_id, orders, within_the_limit=True)
    return bool(orders)


async def _ask_once_for_the_proof(
    ctx: CloseOutContext, to_prove: Mapping[str, OrderRecord], filled: dict[UUID, float]
) -> None:
    """Ask once about each of the orders of a session that is not closed, and note whose deals are proven complete.

    One that the broker still lists is reported as working, which is no proof.
    """
    for ticket, record in to_prove.items():
        recorded = filled.get(record.order_id, 0.0) + _QUANTITY_TOLERANCE
        reported = None
        if recorded < record.quantity:
            with suppress(*_BROKER_ERRORS):
                reported = await _reported_filled(ctx, record, ticket)
        if recorded >= (record.quantity if reported is None else reported):
            ctx.persister._memory.proven.add(record.order_id)


def _symbols_with_a_net(ctx: CloseOutContext) -> set[str]:
    """Return the symbols on which the session's positions do not net to zero."""
    nets: dict[str, float] = {}
    for position in ctx.positions():
        nets[position.symbol] = nets.get(position.symbol, 0.0) + _signed(position)
    return {symbol for symbol, net in nets.items() if abs(net) > _QUANTITY_TOLERANCE}



def _refuse_unrecorded_fills(ctx: CloseOutContext, records: _DeploymentRecords) -> None:
    symbols = {position.symbol for position in ctx.positions()}
    theirs = [order for order in records.orders if order.symbol in symbols and not ctx.closes(order.session_id)]
    for order in ctx.persister._memory.filled_with_no_deal(theirs, records.fills):
        raise _refusal(
            ctx,
            order.symbol,
            f"the broker filled order {order.client_order_id} of another session of the deployment, and its deal "
            "is not recorded yet; retry the close-out",
        )


async def _refuse_for_other_sessions(
    ctx: CloseOutContext, records: _DeploymentRecords, pairs: Sequence[tuple[BrokerOrder, OrderRecord]]
) -> None:
    """Refuse for an order of a session that is not closed, unless it was plainly waiting at the broker throughout.

    Only the symbols count on which the session being closed still holds a net position. The orders that pass are kept,
    so that the last check before a closing order does not take them for new ones.
    """
    scope, symbols = ctx.scope, _symbols_with_a_net(ctx)
    scope.waiting = set()
    if not symbols:
        return
    listed = {record.order_id: order for order, record in pairs}
    filled = _quantities_of(records.fills)
    late: dict[UUID, str] = {}
    for session_id in await scope.sessions(ctx.session_id):
        if not ctx.closes(session_id):
            late |= {record.order_id: ticket for ticket, record in (await _late_orders_of(ctx, session_id)).items()}
    for record in records.orders:
        if ctx.closes(record.session_id) or record.symbol not in symbols:
            continue
        status, order = record.status.upper(), listed.get(record.order_id)
        if record.order_id in late:
            if record.order_id not in ctx.persister._memory.proven:
                raise _another_sessions_order(ctx, record, "late", late[record.order_id])
        elif status in IN_DOUBT_STATES or record.order_id in scope.seen_open:
            raise _another_sessions_order(ctx, record, "in doubt", None if order is None else order.broker_order_id)
        elif status not in WORKING_STATES and not ctx.persister._memory.lacks_proof(record.order_id):
            continue
        elif order is None:
            raise _another_sessions_order(ctx, record, "not listed")
        elif abs(order.filled_quantity - filled.get(record.order_id, 0.0)) > _QUANTITY_TOLERANCE:
            raise _another_sessions_order(ctx, record, "changed")
        else:
            scope.waiting.add(record.order_id)


def _another_sessions_order(
    ctx: CloseOutContext, record: OrderRecord, why: str, ticket: str | None = None
) -> ConflictError:
    """Return the refusal that names an order of a session that is not closed. The order is left alone."""
    ticket = record.broker_order_id or ticket
    order = f"order {record.client_order_id}" + (f" (broker order {ticket})" if ticket else "")
    # A session that was removed has no chain that a close-out could still close.
    instead = "" if ctx.scope.removed(record.session_id) else f", or close out session {record.session_id} first"
    says = {
        "changed": "changed while the account was read. It was left alone. Try again.",
        "not listed": "is no longer listed at the broker, and its result is not recorded yet. It was left alone. "
        f"Try again{instead}.",
        "in doubt": f"has no known result yet. It was left alone. Try again once it is resolved{instead}.",
        "late": "reached the broker late. It was left alone. Try again. If it still waits at the broker, cancel it "
        f"there first{instead}.",
    }
    return _refusal(ctx, record.symbol, f"{order} of session {record.session_id} {says[why]}")


def _plan(
    ctx: CloseOutContext, broker_nets: dict[str, float]
) -> tuple[list[tuple[Position, float]], list[tuple[Position, float]]]:
    """Share what the broker covers out over the session's positions, per symbol, on signed net quantities.

    Returns the position parts to close with a closing order and the parts the broker does not cover.
    """
    by_symbol: dict[str, list[Position]] = {}
    for position in ctx.positions():
        by_symbol.setdefault(position.symbol, []).append(position)

    closes: list[tuple[Position, float]] = []
    uncovered: list[tuple[Position, float]] = []
    for symbol, positions in sorted(by_symbol.items()):
        ordered = sorted(positions, key=lambda position: (position.tag, position.position_id))
        session_net = sum(_signed(position) for position in ordered)
        available = broker_nets.get(symbol, 0.0) - ctx.other_net(symbol)
        available -= ctx.scope.held_off_the_book.get(symbol, 0.0)
        covered = 0.0
        if session_net * available > 0.0:
            covered = min(abs(available), abs(session_net))
        if covered <= _QUANTITY_TOLERANCE:
            uncovered.extend((position, position.size) for position in ordered)
            continue
        # Closing orders go only in the net's direction and total at most the covered quantity, so a close-out
        # never opens a position. The positions against the net and what the covered quantity leaves of the others
        # net to what the broker lacks: they are the uncovered parts, of which the ones that offset each other are
        # recorded as internal offsets and the rest as an external close.
        net_sign = 1.0 if session_net > 0.0 else -1.0
        budget = covered
        for position in ordered:
            if _signed(position) * net_sign < 0.0:
                uncovered.append((position, position.size))
                continue
            quantity = min(position.size, budget)
            budget -= quantity
            if quantity > _QUANTITY_TOLERANCE:
                closes.append((position, quantity))
            if position.size - quantity > _QUANTITY_TOLERANCE:
                uncovered.append((position, position.size - quantity))
    return closes, uncovered


def _split_offsets(
    uncovered: list[tuple[Position, float]],
) -> tuple[list[tuple[Position, float]], list[tuple[Position, float]]]:
    """Split the uncovered position parts into those that offset each other and the shortfall that remains.

    Per symbol, the long parts and the short parts offset each other up to the smaller side's total, taken in
    order; what is left is the net the broker lacks.
    """
    by_symbol: dict[str, list[tuple[Position, float]]] = {}
    for part in uncovered:
        by_symbol.setdefault(part[0].symbol, []).append(part)
    offsets: list[tuple[Position, float]] = []
    shortfalls: list[tuple[Position, float]] = []
    for _symbol, parts in sorted(by_symbol.items()):
        sides = (
            [part for part in parts if part[0].direction == "LONG"],
            [part for part in parts if part[0].direction != "LONG"],
        )
        offset_total = min(sum(quantity for _, quantity in side) for side in sides)
        for side in sides:
            remaining = offset_total
            for position, quantity in side:
                offset = min(quantity, remaining)
                remaining -= offset
                if offset > _QUANTITY_TOLERANCE:
                    offsets.append((position, offset))
                if quantity - offset > _QUANTITY_TOLERANCE:
                    shortfalls.append((position, quantity - offset))
    return offsets, shortfalls


def _refuse_shortfall_on_traded_symbol(ctx: CloseOutContext, uncovered: list[tuple[Position, float]]) -> None:
    """Refuse when the broker lacks a net quantity on a symbol that another session of the deployment trades.

    The uncovered parts of a symbol that offset each other net to nothing, so they are no shortfall.
    """
    shortfall: dict[str, float] = {}
    for position, quantity in uncovered:
        sign = 1.0 if position.direction == "LONG" else -1.0
        shortfall[position.symbol] = shortfall.get(position.symbol, 0.0) + sign * quantity
    for symbol, net in sorted(shortfall.items()):
        if abs(net) > _QUANTITY_TOLERANCE and ctx.others_trading(symbol):
            raise _refusal(
                ctx,
                symbol,
                f"the broker does not cover a net {abs(net):g} and another session of the deployment trades the symbol",
            )


def _closing_intent(ctx: CloseOutContext, position: Position, direction: str, quantity: float) -> OrderIntent:
    return OrderIntent(
        timestamp=ctx.clock(),
        symbol=position.symbol,
        direction=direction,
        quantity=quantity,
        order_type="MARKET",
        reason="session_close_out",
        strategy_version=position.strategy_version,
        tag=position.tag,
        chain_id=position.chain_id,
    )


@dataclass
class _SendCheck:
    """What the open orders read during the send of one closing order show, and the decision to drop that order.

    A list is judged as soon as it is read, with nothing awaited in between, on the rows of the last coverage.
    """

    ctx: CloseOutContext
    intent: OrderIntent
    order_id: UUID
    client_order_id: str
    in_the_way: tuple[str, OrderRecord] | None = None


    def before_send(self, open_orders: Sequence[BrokerOrder]) -> str | None:
        """Return why the closing order must not be sent, or ``None``; the decision is kept until it is saved."""
        self.in_the_way = self._conflict(open_orders)
        if self.in_the_way is None:
            return None
        ticket, _ = self.in_the_way
        reason = (
            "Closing order was not sent because another order appeared: "
            f"closing order {self.client_order_id}, other order {ticket}"
        )
        result = OrderResult(
            order_id="",
            client_order_id=self.client_order_id,
            symbol=self.intent.symbol,
            direction=self.intent.direction,
            quantity=self.intent.quantity,
            status=OrderStatus.REJECTED,
            timestamp=self.ctx.clock(),
            error_message=reason,
        )
        dropped = DroppedOrder(self.ctx.session_id, self.intent, result)
        self.ctx.persister._memory.dropped[self.order_id] = dropped
        return reason

    def listed(self, open_orders: Sequence[BrokerOrder]) -> None:
        """Take a list that can drop nothing: what appears in it is dealt with before anything else is sent."""
        if self._conflict(open_orders) is not None:
            self.ctx.scope.appeared = True

    def _conflict(self, open_orders: Sequence[BrokerOrder]) -> tuple[str, OrderRecord] | None:
        scope = self.ctx.scope
        rows = [row for row in scope.rows if row.order_id not in scope.sent]
        pairs, unclear = _rows_of(rows, open_orders)
        for order, record in pairs:
            _remember(self.ctx, order, record)
        for order, record in pairs:
            if self.ctx.closes(record.session_id):
                return order.broker_order_id, record
            if record.symbol == self.intent.symbol and record.order_id not in scope.waiting:
                return order.broker_order_id, record
        if unclear is None or (unclear.symbol != self.intent.symbol and not self.ctx.closes(unclear.session_id)):
            return None
        return next(order.broker_order_id for order in open_orders if _is_order_of(unclear, order)), unclear


async def _submit_closing_order(
    ctx: CloseOutContext, position: Position, quantity: float, closing_order_ids: list[UUID]
) -> None:
    """Save a closing order, send it, and add it to this attempt's closing orders.

    One that the broker rejects, that is not sent because another order appeared, or whose outcome stays unknown after
    one ask, raises ``ConflictError``.
    """
    direction = _closing_direction(position)
    intent = _closing_intent(ctx, position, direction, quantity)
    client_order_id = ctx.next_client_order_id()
    try:
        order_id = await ctx.persister.persist_pending_order(intent, client_order_id, ctx.session_id)
    except SaveNotConfirmedError:
        raise
    except Exception as exc:
        raise _refusal(ctx, position.symbol, f"the closing order could not be saved: {_cause(exc)}") from exc
    closing_order_ids.append(order_id)
    ctx.scope.sent.add(order_id)
    check = _SendCheck(ctx, intent, order_id, client_order_id)

    def rejected(result: OrderResult) -> None:
        ctx.persister._memory.dropped.pop(order_id, None)
        _raise_order_rejected(ctx, client_order_id, rejection_text(result.error_message, client_order_id))

    def answered(result: OrderResult) -> None:
        if result.status.upper() == OrderStatus.REJECTED:
            rejected(result)
        else:
            ctx.book().record_submission(intent, replace(result, order_id=str(order_id)))

    def answered_late(result: OrderResult) -> None:
        # The repair that is owed brings the book up to date.
        if result.status.upper() == OrderStatus.REJECTED:
            rejected(result)

    sent = await send_saved_order(
        ctx.order_adapter,
        ctx.persister,
        intent,
        quantity,
        order_id=order_id,
        client_order_id=client_order_id,
        session_id=ctx.session_id,
        answered=answered,
        answered_late=answered_late,
        before_send=check.before_send,
        listed=check.listed,
    )
    if check.in_the_way is not None:
        raise await _not_sent(ctx, client_order_id, intent.symbol, *check.in_the_way)
    unknown = await ctx.persister._confirm_saves({ctx.session_id})
    if unknown is not None:
        raise _not_confirmed(ctx, unknown)
    if sent.answer is None:
        await _ask_about_closing_order(ctx, position.symbol, order_id, client_order_id, sent.cause)
    elif sent.answer.status.upper() == OrderStatus.REJECTED:
        raise _refusal(ctx, position.symbol, rejection_text(sent.answer.error_message, client_order_id))


async def _not_sent(
    ctx: CloseOutContext, client_order_id: str, symbol: str, ticket: str, other: OrderRecord
) -> ConflictError:
    """Deal with the order that kept a closing order from being sent, and return the refusal that names both.

    The other order is cancelled when its session is being closed, and left alone otherwise. Whatever comes of that, the
    close-out is refused.
    """
    with suppress(ConflictError, SaveNotConfirmedError, *_BROKER_ERRORS):
        await _finish_owed(ctx)
        if ctx.closes(other.session_id):
            await _clear_open_orders(ctx, await _read_open_orders(ctx))
    left_alone = "" if ctx.closes(other.session_id) else ", which was left alone"
    again = ". Try again." if not left_alone else ". Try again once its result is recorded."
    return _refusal(
        ctx,
        symbol,
        f"closing order {client_order_id} was not sent because another order appeared: order {ticket} of session "
        f"{other.session_id}{left_alone}{again}",
    )


async def _ask_about_closing_order(
    ctx: CloseOutContext, symbol: str, order_id: UUID, client_order_id: str, cause: str
) -> None:
    """Ask once about a closing order that got no usable answer; return when the broker holds it, or held it.

    An order whose row is no longer in doubt is not asked about: its answer was saved after all, and the row says it.
    """
    try:
        async with _order_check(ctx) as check:
            target = next((target for target in check.targets if target.order_id == order_id), None)
            check.ask_only([] if target is None else [target])
            resolution = None if target is None else await one_attempt(check, target)
        rows = [] if resolution is not None else await ctx.persister.get_orders_by_session(ctx.session_id)
        order = (
            next((row for row in rows if row.order_id == order_id), None) if resolution is None else resolution.order
        )
    except Exception as exc:
        with suppress(Exception):
            await ctx.repair_book()
        raise _refusal(ctx, symbol, f"order {client_order_id} is unresolved: {_cause(exc)}; retry") from exc
    if resolution is not None and resolution.in_doubt:
        with suppress(Exception):
            await ctx.repair_book()
        raise await _still_in_doubt(ctx, replace(resolution, cause=resolution.cause or cause))
    if order is None or order.status.upper() in IN_DOUBT_STATES:
        raise _refusal(ctx, symbol, f"order {client_order_id} is unresolved: {cause}; retry the close-out")
    rejected = order.status.upper() == OrderStatus.REJECTED
    reason = str((order.broker_metadata or {}).get("rejection") or cause)
    if rejected and resolution is None:
        _raise_order_rejected(ctx, client_order_id, reason)
    await ctx.repair_book()
    if rejected:
        raise _refusal(ctx, symbol, reason)


def _raise_order_rejected(ctx: CloseOutContext, client_order_id: str, reason: str) -> None:
    ctx.order_events(
        {
            "event": "order_rejected",
            "session_id": str(ctx.session_id),
            "client_order_id": client_order_id,
            "reason": reason,
        }
    )


async def _orders_awaiting_recorded_fills(ctx: CloseOutContext) -> list[OrderRecord]:
    """Return the session's orders whose recorded fills fall short of the filled quantity that the broker reported."""
    orders = await ctx.persister.get_orders_by_session(ctx.session_id)
    fills = await ctx.persister.get_fills_by_session(ctx.session_id)
    return ctx.persister._memory.filled_with_no_deal(orders, fills)


async def _recorded_quantities(ctx: CloseOutContext) -> dict[UUID, float]:
    return _quantities_of(await ctx.persister.get_fills_by_session(ctx.session_id))


def _quantities_of(fills: Iterable[FillRecord]) -> dict[UUID, float]:
    filled: dict[UUID, float] = {}
    for fill in fills:
        filled[fill.order_id] = filled.get(fill.order_id, 0.0) + abs(fill.quantity)
    return filled


async def _unfilled_of(ctx: CloseOutContext, order_ids: list[UUID]) -> list[OrderRecord]:
    """Return the listed orders whose recorded fills do not reach their quantity."""
    orders = {record.order_id: record for record in await ctx.persister.get_orders_by_session(ctx.session_id)}
    filled = await _recorded_quantities(ctx)
    return [
        orders[order_id]
        for order_id in order_ids
        if order_id in orders and filled.get(order_id, 0.0) + _QUANTITY_TOLERANCE < orders[order_id].quantity
    ]


async def _read_unfilled(ctx: CloseOutContext, order_ids: list[UUID]) -> tuple[bool, bool]:
    """Read the new deals of the listed orders that are not filled yet.

    Returns whether every one now has recorded fills that reach its quantity, and whether one is still open. An order
    whose row says it is filled but whose deal the platform has not recorded yet is not open: only a later read of its
    deals completes it, so waiting for it needs no bar.
    """
    unfilled = await _unfilled_of(ctx, order_ids)
    await _record_deals_of_orders(
        ctx, {order.broker_order_id: order for order in unfilled if order.broker_order_id is not None}
    )
    unfilled = await _unfilled_of(ctx, order_ids)
    return not unfilled, any(record.status.upper() != "FILLED" for record in unfilled)


async def _close_stream(stream: object) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose is not None:
        await aclose()


async def _next_bar(stream: AsyncIterator[OHLCVBar]) -> OHLCVBar:
    return await anext(stream)


async def _wait_for_fills(ctx: CloseOutContext, order_ids: list[UUID], deadline: CloseOutDeadline) -> None:
    """Wait for the listed orders' fills to be recorded, reading one bar at a time only while one is still open.

    Only the deals of these orders are read. The bar read and the pause between two checks are bounded by the time left;
    a read of deals in flight is never cancelled, so a fill it persisted is always applied to the book. When the time is
    up during a bar read, the deals are read and checked once more before the wait gives up.
    """
    stream: AsyncIterator[OHLCVBar] | None = None
    exhausted = ctx.bar_source is None
    order_open = True
    try:
        while True:
            filled, order_open = await _read_unfilled(ctx, order_ids)
            if filled:
                return
            remaining = deadline.remaining()
            if remaining <= 0.0:
                break
            if exhausted or not order_open:
                await _sleep(min(_POLL_SECONDS, remaining))
                continue
            if stream is None:
                assert ctx.bar_source is not None
                stream = ctx.bar_source.subscribe(ctx.symbol, ctx.interval)
            try:
                await asyncio.wait_for(_next_bar(stream), remaining)
            except StopAsyncIteration:
                exhausted = True
            except TimeoutError:
                filled, order_open = await _read_unfilled(ctx, order_ids)
                if filled:
                    return
                break
    finally:
        if stream is not None:
            await _close_stream(stream)
    if order_open:
        raise _refusal(ctx, ctx.symbol, f"an order was not filled within {CLOSE_OUT_FILL_SECONDS:g} seconds")
    raise _deal_not_recorded(ctx)


def _deal_not_recorded(ctx: CloseOutContext) -> ConflictError:
    return _refusal(
        ctx,
        ctx.symbol,
        f"the broker filled an order whose deal was not recorded within {CLOSE_OUT_FILL_SECONDS:g} seconds",
    )


def _uncovered_part_order(
    ctx: CloseOutContext, position: Position, quantity: float
) -> tuple[OrderIntent, OrderResult, str]:
    """Return the intent and the filled result of the order that records a position part closed at its mark."""
    direction = _closing_direction(position)
    closed_at = ctx.clock()
    intent = _closing_intent(ctx, position, direction, quantity)
    result = OrderResult(
        order_id="",
        client_order_id=ctx.next_client_order_id(),
        symbol=position.symbol,
        direction=direction,
        quantity=quantity,
        filled_quantity=quantity,
        status="FILLED",
        fill_price=position.current_price,
        commission=0.0,
        timestamp=closed_at,
        broker_order_id=None,
    )
    return intent, result, direction


def _apply_uncovered_part(
    ctx: CloseOutContext, fill_id: str, order_id: UUID, intent: OrderIntent, result: OrderResult
) -> None:
    """Apply a recorded part to the book unless a repair has done so, with no await between the check and the book."""
    if not ctx.fill_applied(fill_id):
        return
    ctx.book().process_fill(
        FillResult(
            fill_price=result.fill_price if result.fill_price is not None else 0.0,
            quantity=result.quantity,
            direction=result.direction,
            commission=0.0,
            spread_cost_bps=0.0,
            slippage_cost_bps=0.0,
            timestamp=result.timestamp or ctx.clock(),
            order_id=str(order_id),
        ),
        intent,
    )


async def _record_internal_offsets(ctx: CloseOutContext, offsets: list[tuple[Position, float]]) -> None:
    """Record the parts that offset each other, a symbol's legs together in one write, nothing sent to the broker."""
    by_symbol: dict[str, list[tuple[Position, float]]] = {}
    for part in offsets:
        by_symbol.setdefault(part[0].symbol, []).append(part)
    for parts in by_symbol.values():
        legs = [_uncovered_part_order(ctx, position, quantity)[:2] for position, quantity in parts]
        order_ids = await ctx.persister.persist_internal_offsets(ctx.session_id, legs)
        # The legs are in the records: apply them to the book, with no await between the book and the set.
        for (intent, result), order_id in zip(legs, order_ids, strict=True):
            _apply_uncovered_part(ctx, internal_offset_fill_id(order_id), order_id, intent, result)


async def _record_external_close(ctx: CloseOutContext, position: Position, quantity: float) -> None:
    """Record a position part the broker does not hold as closed at its mark, sending nothing to the broker."""
    intent, result, direction = _uncovered_part_order(ctx, position, quantity)
    told: list[UUID] = []

    def saved(order_id: UUID) -> None:
        told.append(order_id)
        external = ExternalClose(
            symbol=position.symbol,
            direction=direction,
            quantity=quantity,
            price=position.current_price,
            order_id=order_id,
        )
        if ctx.ended:
            # Learned after the attempt: the repair that is owed brings the book up to date.
            ctx.late_external_close(external)
            return
        ctx.external_closes.append(external)
        _apply_uncovered_part(ctx, external_close_fill_id(order_id), order_id, intent, result)

    try:
        await ctx.persister._save_external_close(intent, result, ctx.session_id, saved)
    except SaveNotConfirmedError as exc:
        # Asked once more before the change counts as unknown.
        if await ctx.persister._confirm_saves({ctx.session_id}) is not None:
            raise
        if not told:
            raise _refusal(
                ctx, position.symbol, "the external close was not saved, and nothing of it is recorded. Try again."
            ) from exc
    except Exception:
        # A write that raises may have been committed all the same, so the records say what is known.
        order_id = await _recorded_external_close(ctx, str(result.client_order_id))
        if order_id is None:
            raise
        if not told:
            saved(order_id)


async def _recorded_external_close(ctx: CloseOutContext, client_order_id: str) -> UUID | None:
    """Return the ID of the order that records an external close with its fill, or ``None``."""
    fill_ids = {fill.broker_fill_id for fill in await ctx.persister.get_fills_by_session(ctx.session_id)}
    for order in await ctx.persister.get_orders_by_session(ctx.session_id):
        if order.client_order_id == client_order_id and external_close_fill_id(order.order_id) in fill_ids:
            return order.order_id
    return None


# --- paper ---


async def _close_out_paper(ctx: CloseOutContext) -> None:
    adapter = ctx.order_adapter
    if not isinstance(adapter, PaperOrderAdapter):
        raise TypeError("a paper close-out requires a PaperOrderAdapter")
    costs = adapter.fill_sim_config
    for position in list(ctx.positions()):
        direction = _closing_direction(position)
        mark = position.current_price
        closed_at = ctx.clock()
        bar = OHLCVBar(
            symbol=position.symbol,
            timestamp=closed_at,
            open=mark,
            high=mark,
            low=mark,
            close=mark,
            volume=0.0,
            interval=ctx.interval,
        )
        intent = _closing_intent(ctx, position, direction, position.size)
        result = await adapter.submit_order_on_bar(
            position.symbol, direction, position.size, bar, client_order_id=ctx.next_client_order_id()
        )
        if result.status.upper() != "FILLED" or result.fill_price is None:
            raise _refusal(ctx, position.symbol, "the paper closing order was not filled")
        order_id = await ctx.persister.persist_order(intent, result, ctx.session_id)
        persisted = replace(result, order_id=str(order_id))
        await ctx.persister.persist_paper_fill(order_id, persisted, intent, bar, slippage_bps=costs.slippage_bps)
        ctx.book().process_fill(
            FillResult(
                fill_price=result.fill_price,
                quantity=result.filled_quantity if result.filled_quantity > 0.0 else result.quantity,
                direction=result.direction,
                commission=result.commission,
                spread_cost_bps=costs.spread_bps,
                slippage_cost_bps=costs.slippage_bps,
                timestamp=result.timestamp or closed_at,
                order_id=str(order_id),
            ),
            intent,
        )
    _ensure_flat(ctx)


# --- end state ---


def _ensure_no_working_orders(ctx: CloseOutContext) -> None:
    snapshot = ctx.book().snapshot(
        strategy_version=ctx.strategy_version, chain_id=ctx.chain_id, consume_intent_buffer=False
    )
    if snapshot.working_orders:
        raise _refusal(ctx, ctx.symbol, "the book still holds a working order")


def _ensure_flat(ctx: CloseOutContext) -> None:
    held = list(ctx.positions())
    if held:
        raise _refusal(ctx, held[0].symbol, "the book still holds a position")
    _ensure_no_working_orders(ctx)
