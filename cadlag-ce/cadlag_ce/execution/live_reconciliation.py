# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""The regular comparison of the live sessions' positions with what their broker holds.

A round brings the sessions of one broker up to date and compares; it sends, cancels and closes nothing. A broker that is
on another account than a session recorded, and a difference that remains, pause the sessions concerned. A live resume makes the same comparison for its own symbol, and is refused by a
difference.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING, Any, Literal, Protocol, TypeVar

import structlog

from cadlag_ce.core.broker_types import account_id_of
from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.core.order_fsm import OrderStatus
from cadlag_ce.execution.live_order_persister import SaveNotConfirmedError
from cadlag_ce.execution.order_resolution import (
    CANNOT_ASK_ERRORS,
    OrderCheck,
    capture_working,
    not_listed,
    one_attempt,
    order_events,
    read_final_status,
)
from cadlag_ce.execution.session_close_out import DroppedOrderNotSavedError, save_dropped_orders

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator, Mapping, Sequence
    from uuid import UUID

    from cadlag_ce.core.broker_types import BrokerOrder, BrokerPosition
    from cadlag_ce.core.protocols import OrderGateway
    from cadlag_ce.execution.live_chain import BookRepairs, LiveChain
    from cadlag_ce.execution.live_order_persister import LiveOrderPersister
    from cadlag_ce.execution.order_resolution import OrderToAsk, Resolution

__all__ = [
    "DIFFERENCE_UNITS",
    "ROUND_INTERVAL_SECONDS",
    "ActivitySample",
    "DriftMemory",
    "PauseForRound",
    "PauseOutcome",
    "RoundSession",
    "SessionActivity",
    "check_positions_for_resume",
    "plain_amount",
    "refuse_resume_beside_trading",
    "run_round",
    "session_activity",
]

logger = structlog.get_logger(__name__)

_T = TypeVar("_T")

ROUND_INTERVAL_SECONDS = 60.0
# A net quantity that differs by more than this is a difference.
DIFFERENCE_UNITS = 1e-8

WorkKind = Literal["trading", "lifecycle"]
PauseOutcome = Literal["paused", "not needed", "failed"]


@dataclass(frozen=True)
class ActivitySample:
    """The work on the live sessions of this process at one moment: how often it had started, and where it was under way.

    Take it before the sessions are listed. A session that is added and trades while they are listed is in no list, and
    shows as work that has started since the sample.
    """

    session_generations: Mapping[UUID, int]
    symbol_generations: Mapping[tuple[str, str], int]
    busy_symbols: frozenset[tuple[str, str]]


@dataclass(frozen=True, eq=False)
class _Work:
    session_id: UUID
    broker: str
    symbol: str
    kind: WorkKind



class SessionActivity:
    """The work under way on the live sessions of this process that changes their orders, positions or state.

    *Trading* work is a send, a close-out or a close-positions run; *lifecycle* work is a resume, a pause, a stop or a
    removal. A generation, of a session and of a broker's symbol, moves each time work on it starts, so work that ran in
    between shows even when it has ended.
    """

    def __init__(self) -> None:
        self._under_way: list[_Work] = []
        self._session_generations: dict[UUID, int] = {}
        self._symbol_generations: dict[tuple[str, str], int] = {}
        # How often trading work has started, by broker and symbol and then by session.
        self._trading_starts: dict[tuple[str, str], dict[UUID, int]] = {}

    @contextmanager
    def working(self, session_id: UUID, broker: str, symbol: str, kind: WorkKind) -> Iterator[None]:
        """Mark work on a session for as long as the block runs."""
        work = _Work(session_id, broker, symbol, kind)
        self._session_generations[session_id] = self.generation(session_id) + 1
        self._symbol_generations[broker, symbol] = self.generation_on(broker, symbol) + 1
        if kind == "trading":
            starts = self._trading_starts.setdefault((broker, symbol), {})
            starts[session_id] = starts.get(session_id, 0) + 1
        self._under_way.append(work)
        try:
            yield
        finally:
            self._under_way.remove(work)

    def sample(self) -> ActivitySample:
        """Return what is under way now, and how often work has started until now."""
        return ActivitySample(
            session_generations=dict(self._session_generations),
            symbol_generations=dict(self._symbol_generations),
            busy_symbols=frozenset((work.broker, work.symbol) for work in self._under_way),
        )

    def busy(self, session_id: UUID) -> bool:
        """Return whether any work is under way on a session."""
        return any(work.session_id == session_id for work in self._under_way)

    def generation(self, session_id: UUID) -> int:
        """Return how often work has started on a session."""
        return self._session_generations.get(session_id, 0)

    def busy_on(self, broker: str, symbol: str) -> bool:
        """Return whether any work is under way on a session of a broker's symbol, one with no running chain included."""
        return any((work.broker, work.symbol) == (broker, symbol) for work in self._under_way)

    def generation_on(self, broker: str, symbol: str) -> int:
        """Return how often work has started on any session of a broker's symbol."""
        return self._symbol_generations.get((broker, symbol), 0)

    def trading_on(self, broker: str, symbol: str, *, besides: UUID) -> bool:
        """Return whether another session of a broker's symbol sends or closes out."""
        return any(
            work.kind == "trading" and (work.broker, work.symbol) == (broker, symbol) and work.session_id != besides
            for work in self._under_way
        )

    def trading_starts_on(self, broker: str, symbol: str, *, besides: UUID) -> int:
        """Return how often another session of a broker's symbol has started to send or to close out."""
        starts = self._trading_starts.get((broker, symbol), {})
        return sum(count for session_id, count in starts.items() if session_id != besides)


# Kept for the process and not in an object that uses it, as session ownership is: a chain that replaces another one, the
# chains of a multi-chain deployment and the runtime manager all mark and see the same work.
session_activity = SessionActivity()


@dataclass(frozen=True)
class RoundSession:
    """One live session that takes part in a round, with the broker account that it recorded."""

    session_id: UUID
    deployment_id: UUID
    broker: str
    symbol: str
    chain: LiveChain
    book_repairs: BookRepairs
    account_id: str | None = None


class DriftMemory:
    """The sessions that were paused for each difference that is still there, by broker and by what differs.

    What differs is a symbol, or the account that the sessions recorded when the broker is on another one (``None`` for
    sessions that recorded none); each of the two kinds has a memory of its own. It keeps a difference that stays from
    raising its alert again every round.
    """

    def __init__(self) -> None:
        self._paused: dict[tuple[str, str | None], set[UUID]] = {}

    def found(self, broker: str, subject: str | None) -> bool:
        """Note that a round found a difference, and return whether it is a new one."""
        new = (broker, subject) not in self._paused
        self._paused.setdefault((broker, subject), set())
        return new

    def pause_made(self, broker: str, subject: str | None, session_id: UUID) -> bool:
        """Note that a session is paused for the difference, and return whether it was not before.

        Call it while the session's lock is held, so that no resume, stop or removal comes between the pause and this.
        """
        paused = self._paused.setdefault((broker, subject), set())
        new = session_id not in paused
        paused.add(session_id)
        return new

    def gone(self, broker: str, subject: str | None) -> None:
        """Note that a round found the difference no more: one that comes back is a new one."""
        self._paused.pop((broker, subject), None)

    def drop(self, session_id: UUID) -> None:
        """Forget a session that was resumed, stopped or removed: another pause of it is a new one."""
        for paused in self._paused.values():
            paused.discard(session_id)


class PauseForRound(Protocol):
    """Pauses a session for a round, and tells whether the session is paused now.

    With ``order_id`` the pause is for an order that became unresolved, and is not needed once the order has left that
    state. With ``generation`` it is for a difference, and is not needed once other work on the session has started.
    ``made`` is called once the session is paused, before any other change of the session can start. ``cause`` is the
    event's name, and ``reason`` the words that are stored with the pause.
    """

    def __call__(
        self,
        session: RoundSession,
        cause: str,
        *,
        reason: str,
        generation: int | None = None,
        order_id: UUID | None = None,
        made: Callable[[], None] | None = None,
    ) -> Awaitable[PauseOutcome]: ...


def unresolved_reason(client_order_id: str, cause: str | None) -> str:
    """Return the words for an order whose outcome is not known, and why it is not."""
    return f"order {client_order_id} is unresolved: {cause or 'the broker does not have it, and it may still arrive'}"


async def run_round(
    sessions: Sequence[RoundSession],
    gateway: OrderGateway,
    persister: LiveOrderPersister,
    drift: DriftMemory,
    *,
    sampled: ActivitySample,
    pause: PauseForRound,
    pause_later: Callable[[RoundSession, UUID, str], None],
    alert: Callable[[dict[str, Any]], None],
    expected_account_id: str | None = None,
    account_changes: DriftMemory | None = None,
) -> None:
    """Bring one broker's live sessions up to date and compare their net positions with the broker's.

    ``sessions`` are all of the broker's live sessions that run or are paused, and ``sampled`` was taken before they
    were listed. The round first reads the broker's account. The sessions that recorded another one are paused and take
    no part in the rest, whether or not their pause is made. When the account is not ``expected_account_id``, the one
    that the broker's configuration declares, every session is paused and the round ends. ``account_changes`` remembers
    these pauses from round to round.

    With the other sessions, and in this order, the round reads their new deals, asks once about each order left ``PENDING``, reads how
    the orders ended that are gone from the open orders, and compares each symbol. A difference is looked at once more
    after another read of the deals. When it remains, every session on the symbol is paused, and ``alert`` is told once
    for each pause or group of pauses made together.

    The round waits for no lock and no close-out while it reads or compares. A session with work of its own under way is
    left to that work, and its symbol is not compared. A broker read that fails is raised and ends the round; it pauses
    nothing, and the pause for an order that has become unresolved is made all the same. ``pause`` is called only when the
    round holds nothing that a removal or a stop waits for. From the moment it is known to be saved that an order has
    become unresolved, its session starts no send. When that becomes known outside the round's own steps, also long after
    the round has ended, ``pause_later`` is told the session, the order and the reason, and makes the pause by itself.
    """
    if not sessions:
        return
    changes = DriftMemory() if account_changes is None else account_changes
    remaining = await _pause_on_another_account(
        sessions, gateway, changes, expected_account_id, sampled=sampled, pause=pause, alert=alert
    )
    if remaining:
        await _Round(remaining, gateway, persister, drift, sampled, pause, pause_later, alert).run()



async def _pause_on_another_account(
    sessions: Sequence[RoundSession],
    gateway: OrderGateway,
    changes: DriftMemory,
    expected_account_id: str | None,
    *,
    sampled: ActivitySample,
    pause: PauseForRound,
    alert: Callable[[dict[str, Any]], None],
) -> list[RoundSession]:
    """Pause the sessions that the broker's present account is not for, and return the ones that the round goes on with.

    A session with work of its own under way is left to that work, and a later round looks at it again. The pauses made
    for one recorded account have one alert. An account that cannot be read is raised, and pauses nothing.
    """
    broker = sessions[0].broker
    account_id = account_id_of(await gateway.get_account())
    for_nobody = expected_account_id is not None and account_id != expected_account_id
    if not for_nobody:
        # The broker is on this account, so a later change away from it is a new one.
        changes.gone(broker, account_id)
    elsewhere: dict[str | None, list[RoundSession]] = {}
    for session in sessions:
        if for_nobody or session.account_id != account_id:
            elsewhere.setdefault(session.account_id, []).append(session)

    async def pause_session(session: RoundSession, made: Callable[[], None]) -> PauseOutcome:
        # Nothing is awaited between this check and the wait for the session's lock. Work that starts after the sample
        # moves the generation, which is compared once the lock is held.
        if session_activity.busy(session.session_id):
            return "not needed"
        generation = sampled.session_generations.get(session.session_id, 0)
        if for_nobody:
            reason = f"the broker is on account {account_id!r}, not the declared account {expected_account_id!r}"
        else:
            recorded = "no account" if session.account_id is None else f"account {session.account_id!r}"
            reason = f"the broker is on account {account_id!r}, and the session recorded {recorded}"
        return await pause(session, "broker_account_changed", reason=reason, generation=generation, made=made)

    async def pause_recorded_on(recorded: str | None, group: list[RoundSession]) -> None:
        def tell(session_ids: list[str]) -> None:
            event = {
                "event": "broker_account_changed",
                "broker": broker,
                "recorded_account_id": recorded,
                "broker_account_id": account_id,
                "session_ids": session_ids,
            }
            if expected_account_id is not None:
                event["expected_account_id"] = expected_account_id
            alert(event)

        await _pause_group(changes, broker, recorded, group, pause_session, tell)

    # Side by side, so that one session whose lock is taken holds up no other account's sessions.
    outcomes = await asyncio.gather(
        *(pause_recorded_on(recorded, group) for recorded, group in elsewhere.items()), return_exceptions=True
    )
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
    return [] if for_nobody else [session for session in sessions if session.account_id == account_id]


async def _pause_group(
    memory: DriftMemory,
    broker: str,
    subject: str | None,
    sessions: Sequence[RoundSession],
    pause_session: Callable[[RoundSession, Callable[[], None]], Awaitable[PauseOutcome]],
    alert: Callable[[list[str]], None],
) -> None:
    """Pause the sessions of one difference together, and tell ``alert`` once which of them were newly paused.

    The alert is also told of a new difference for which a pause failed: that chain trades no more, and its status is
    not stored. ``pause_session`` is given a session and what to call once its pause is made, under the session's lock.
    """
    found = memory.found(broker, subject)
    new: list[UUID] = []

    async def pause(session: RoundSession) -> PauseOutcome:
        def made() -> None:
            if memory.pause_made(broker, subject, session.session_id):
                new.append(session.session_id)

        return await pause_session(session, made)

    outcomes: list[PauseOutcome | BaseException] = []
    try:
        # Together, so that one session whose lock is taken does not keep the others trading.
        outcomes = await asyncio.gather(*(pause(session) for session in sessions), return_exceptions=True)
    finally:
        # A pause that is noted as made has its alert, whatever became of the others.
        if new or (found and "failed" in outcomes):
            alert(sorted(str(session_id) for session_id in new))
        elif found:
            # No session was paused for it, so a later round that finds it finds a new one.
            memory.gone(broker, subject)
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome


class _Round:
    def __init__(
        self,
        sessions: Sequence[RoundSession],
        gateway: OrderGateway,
        persister: LiveOrderPersister,
        drift: DriftMemory,
        sampled: ActivitySample,
        pause: PauseForRound,
        pause_later: Callable[[RoundSession, UUID, str], None],
        alert: Callable[[dict[str, Any]], None],
    ) -> None:
        self._sessions = list(sessions)
        self._broker = sessions[0].broker
        self._gateway = gateway
        self._persister = persister
        self._drift = drift
        self._pause = pause
        self._pause_later = pause_later
        self._alert = alert
        self._left_out: set[UUID] = set()
        self._captured: dict[UUID, tuple[OrderToAsk, ...]] = {}
        self._open_orders: list[BrokerOrder] = []
        # The orders that became unresolved during the present step, each with the reason its session is paused for once
        # the step has ended.
        self._unresolved: list[tuple[RoundSession, UUID, str]] = []
        self._in_a_step = False
        # Work that starts after the sample moves these.
        symbols = {session.symbol for session in self._sessions}
        self._generations = {
            session.session_id: sampled.session_generations.get(session.session_id, 0) for session in self._sessions
        }
        self._symbol_generations = {
            symbol: sampled.symbol_generations.get((self._broker, symbol), 0) for symbol in sorted(symbols)
        }
        self._not_compared = {symbol for symbol in symbols if (self._broker, symbol) in sampled.busy_symbols}

    async def run(self) -> None:
        await self._each(self._sessions, self._read_new_deals)
        await self._each(self._sessions, self._ask_about_pending_rows)
        # The working orders are taken before the list, so one that changes later is not taken for gone from it.
        for session in self._sessions:
            if session.session_id not in self._left_out:
                self._captured[session.session_id] = await capture_working(self._persister, session.session_id)
        self._open_orders = await self._gateway.get_open_orders()
        await self._each(self._sessions, self._read_final_statuses)
        await self._compare(await self._gateway.get_positions())

    # --- one session at a time ---

    async def _each(self, sessions: Iterable[RoundSession], step: Callable[[RoundSession], Awaitable[None]]) -> None:
        """Take a step with each session that is in the round, and then pause it if an order of it became unresolved."""
        for session in sessions:
            if session.session_id in self._left_out:
                continue
            # Nothing is awaited between this check and the admission, so the round never waits for a close-out.
            if session_activity.busy(session.session_id) or session.book_repairs.holding_back:
                self._leave_out(session)
                continue
            try:
                async with session.book_repairs.admitted():
                    self._in_a_step = True
                    try:
                        await step(session)
                    finally:
                        self._in_a_step = False
            except (SaveNotConfirmedError, DroppedOrderNotSavedError) as exc:
                # What the session holds is not known until the change is, so it is not compared.
                logger.warning(
                    "live_reconciliation.session_left_out", session_id=str(session.session_id), cause=str(exc)
                )
                self._leave_out(session)
            except Exception:
                await self._pause_for_unresolved_orders()
                raise
            await self._pause_for_unresolved_orders()

    def _leave_out(self, session: RoundSession) -> None:
        self._left_out.add(session.session_id)
        self._not_compared.add(session.symbol)

    async def _read_new_deals(self, session: RoundSession) -> None:
        await session.chain._reconcile_broker_fills()


    async def _ask_about_pending_rows(self, session: RoundSession) -> None:
        await save_dropped_orders(self._persister, {session.session_id}, self._alert)
        asked = False
        async with self._check_of(session) as check:
            pending = [target for target in check.targets if target.status == OrderStatus.PENDING]
            # An unresolved order is not asked about here, so its deals are saved as any other order's.
            check.ask_only(pending)
            for target in pending:
                if self._is_owned_by_other_work(session, target):
                    continue
                asked = True
                self._note_unsaved(session, await one_attempt(check, target))
        if asked:
            await session.chain._repair_book()

    def _is_owned_by_other_work(self, session: RoundSession, target: OrderToAsk) -> bool:
        """Return whether a send that is under way will say what becomes of a pending order.

        A sender marks itself before it saves the row, so a row that was read is never one of an unseen send.
        """
        return (
            session.chain.sending_client_order_id == target.client_order_id
            or target.order_id in self._persister._memory.dropped
            or session_activity.busy(session.session_id)
        )


    async def _read_final_statuses(self, session: RoundSession) -> None:
        captured = self._captured[session.session_id]
        _note_listed_reports(self._persister, captured, self._open_orders)
        gone = not_listed(captured, self._open_orders)
        if gone:
            async with self._check_of(session) as check:
                check.ask_only([])
                check.add_working(gone)
                for resolution in await read_final_status(check, gone, self._open_orders, at_recovery=False):
                    self._note_unsaved(session, resolution)
        # A higher reported quantity of an order that is still listed changes what the strategy sees of it.
        if gone or session.session_id in session.book_repairs.sessions:
            await session.chain._repair_book()

    def _check_of(self, session: RoundSession) -> OrderCheck:
        def settled(resolution: Resolution) -> None:
            for event in order_events(resolution, report_unresolved=True):
                self._alert(event)
            if resolution.previous != resolution.committed and resolution.committed == OrderStatus.UNRESOLVED:
                reason = unresolved_reason(resolution.target.client_order_id, resolution.cause)
                self._stop_sending(session, resolution.target.order_id, reason)

        return OrderCheck(
            self._gateway, self._persister, session.session_id, session.chain._broker_timeout, settled=settled
        )



    def _stop_sending(self, session: RoundSession, order_id: UUID, reason: str) -> None:
        """Let the session of an order that has become unresolved start no send, and have it paused.

        The save can be confirmed by anybody who asks about it, while they hold what a removal or a stop waits for.
        """
        self._persister._memory.await_pause(session.session_id, order_id, reason)
        if self._in_a_step:
            self._unresolved.append((session, order_id, reason))
        else:
            self._pause_later(session, order_id, reason)

    def _note_unsaved(self, session: RoundSession, resolution: Resolution) -> None:
        if resolution.write_failed:
            self._leave_out(session)

    async def _pause_for_unresolved_orders(self) -> None:
        while self._unresolved:
            session, order_id, reason = self._unresolved.pop(0)
            await self._pause(session, "order_unresolved", reason=reason, order_id=order_id)

    # --- the comparison ---

    async def _compare(self, positions: Sequence[BrokerPosition]) -> None:
        """Compare each symbol, look once more at those that differ, and pause the sessions of a difference that stays."""
        held = _net_quantities(positions)
        different = [symbol for symbol in self._symbol_generations if self._differs(symbol, held)]
        if different:
            # A fill that landed between the reads of the deals and of the positions is no difference.
            await self._each(
                [session for session in self._sessions if session.symbol in different], self._read_new_deals
            )
        remaining = [
            (symbol, held.get(symbol, 0.0), self._sessions_net(symbol))
            for symbol in different
            if self._differs(symbol, held)
        ]
        for symbol, broker_net, sessions_net in remaining:
            await self._pause_for_difference(symbol, broker_net, sessions_net)

    def _differs(self, symbol: str, held: dict[str, float]) -> bool:
        """Return whether a symbol that can be compared differs; one that agrees ends its present difference."""
        if (
            symbol in self._not_compared
            # Work that is under way now has started since the sample, or was seen by it.
            or session_activity.generation_on(self._broker, symbol) != self._symbol_generations[symbol]
        ):
            return False
        if abs(held.get(symbol, 0.0) - self._sessions_net(symbol)) > DIFFERENCE_UNITS:
            return True
        self._drift.gone(self._broker, symbol)
        return False

    def _sessions_net(self, symbol: str) -> float:
        return _sessions_net_quantity(self._sessions, symbol)

    async def _pause_for_difference(self, symbol: str, broker_net: float, sessions_net: float) -> None:
        sessions = [session for session in self._sessions if session.symbol == symbol]
        account_id = next((session.account_id for session in sessions if session.account_id), None)
        reason = (
            f"the broker's net position on {symbol} is {plain_amount(broker_net)} on account {account_id!r}, "
            f"and the sessions' total is {plain_amount(sessions_net)}"
        )

        async def pause_session(session: RoundSession, made: Callable[[], None]) -> PauseOutcome:
            generation = self._generations[session.session_id]
            return await self._pause(session, "reconciliation_drift", reason=reason, generation=generation, made=made)

        def tell(session_ids: list[str]) -> None:
            self._alert(
                {
                    "event": "reconciliation_drift",
                    "broker": self._broker,
                    "broker_account_id": account_id,
                    "symbol": symbol,
                    "broker_net_quantity": broker_net,
                    "sessions_net_quantity": sessions_net,
                    "session_ids": session_ids,
                }
            )

        await _pause_group(self._drift, self._broker, symbol, sessions, pause_session, tell)






def refuse_resume_beside_trading(resumed: RoundSession, sessions: Iterable[RoundSession]) -> None:
    """Raise ``ConflictError`` while another session of the resumed session's symbol sends an order or is closed out.

    ``sessions`` are those whose deployments are looked at for a close-out that has not come to its orders yet.
    """
    closing = any(resumed.symbol in each.book_repairs.closing_symbols for each in (resumed, *sessions))
    if closing or session_activity.trading_on(resumed.broker, resumed.symbol, besides=resumed.session_id):
        raise _beside_trading(resumed)


async def check_positions_for_resume(
    resumed: RoundSession,
    list_sessions: Callable[[], Awaitable[Sequence[RoundSession]]],
    gateway: OrderGateway,
    persister: LiveOrderPersister,
    *,
    alert: Callable[[dict[str, Any]], None],
) -> None:
    """Refuse a live resume, with ``ConflictError``, while the broker's position is not what the sessions hold.

    ``list_sessions`` returns the live sessions of the broker on the resumed session's symbol and account, itself
    included. They are listed once the check has begun, so none that joined before it is missed, and one that joins
    later shows by its first send. Their new deals are read, then how the resumed session's own orders ended that are
    gone from the open orders, and then the broker's net position is compared with the sessions' total. A difference is
    looked at once more after another read of the deals. A broker read that fails, an order whose outcome is not known,
    a change that is not known to be saved, and a send or a close-out of the symbol that starts meanwhile refuse the
    resume too. No session is paused.

    Each session is read inside its own deployment's admission, one at a time, so the check waits for a close-out of
    another symbol there and holds nothing of another deployment while it does.
    """
    await _ResumeCheck(resumed, gateway, persister, alert).run(list_sessions)


class _ResumeCheck:
    def __init__(
        self,
        resumed: RoundSession,
        gateway: OrderGateway,
        persister: LiveOrderPersister,
        alert: Callable[[dict[str, Any]], None],
    ) -> None:
        self._resumed = resumed
        self._sessions: list[RoundSession] = [resumed]
        self._gateway = gateway
        self._persister = persister
        self._alert = alert
        self._starts = self._trading_starts()

    async def run(self, list_sessions: Callable[[], Awaitable[Sequence[RoundSession]]]) -> None:
        symbol, own_deployment = self._resumed.symbol, self._resumed.deployment_id
        # The resumed session's own deployment first, whose admission the resume has just had.
        self._sessions = sorted(await list_sessions(), key=lambda session: session.deployment_id != own_deployment)
        await self._read_new_deals()
        # Before the wait as well as after it: a close-out of the symbol is refused at once.
        self._require_quiet()
        async with self._resumed.book_repairs.admitted():
            self._require_quiet()
            await self._read_own_final_statuses()
        self._require_quiet()
        positions = await self._read_broker("positions", self._gateway.get_positions)
        held = _net_quantities(positions).get(symbol, 0.0)
        if not self._differs(held):
            self._require_quiet()
            return
        # A fill that landed between the reads of the deals and of the positions is no difference.
        await self._read_new_deals()
        self._require_quiet()
        if self._differs(held):
            raise _resume_refused(
                self._resumed,
                f"the broker account holds a net {plain_amount(held)} on symbol={symbol!r} and the sessions hold "
                f"{plain_amount(_sessions_net_quantity(self._sessions, symbol))}; retry once they agree",
            )

    def _trading_starts(self) -> int:
        return session_activity.trading_starts_on(
            self._resumed.broker, self._resumed.symbol, besides=self._resumed.session_id
        )

    def _require_quiet(self) -> None:
        """Refuse once another session of the symbol has traded since the check began, also when that has ended."""
        refuse_resume_beside_trading(self._resumed, self._sessions)
        if self._trading_starts() != self._starts:
            raise _beside_trading(self._resumed)

    def _differs(self, held: float) -> bool:
        return abs(held - _sessions_net_quantity(self._sessions, self._resumed.symbol)) > DIFFERENCE_UNITS

    async def _read_broker(self, what: str, read: Callable[[], Awaitable[_T]]) -> _T:
        try:
            return await read()
        except CANNOT_ASK_ERRORS as exc:
            raise _resume_refused(self._resumed, f"the broker's {what} could not be read: {_cause(exc)}") from exc

    async def _read_new_deals(self) -> None:
        for session in self._sessions:
            # A close-out of the symbol refuses the resume; one of another symbol is waited for.
            self._require_quiet()
            async with session.book_repairs.admitted():
                self._require_quiet()
                try:
                    await session.chain._reconcile_broker_fills()
                except CANNOT_ASK_ERRORS as exc:
                    raise _resume_refused(
                        self._resumed, f"the new deals of session {session.session_id} could not be read: {_cause(exc)}"
                    ) from exc


    async def _read_own_final_statuses(self) -> None:
        resumed, persister = self._resumed, self._persister

        def settled(resolution: Resolution) -> None:
            for event in order_events(resolution, report_unresolved=True):
                self._alert(event)

        resolutions: list[Resolution] = []
        async with OrderCheck(
            self._gateway, persister, resumed.session_id, resumed.chain._broker_timeout, settled=settled
        ) as check:
            check.ask_only([])
            captured = await capture_working(persister, resumed.session_id)
            open_orders = await self._read_broker("open orders", self._gateway.get_open_orders)
            _note_listed_reports(persister, captured, open_orders)
            gone = not_listed(captured, open_orders)
            check.add_working(gone)
            resolutions = await read_final_status(check, gone, open_orders, at_recovery=False)
        # What was saved is in the book before anything refuses, so the next attempt starts from it.
        await resumed.chain._repair_book()
        for resolution in resolutions:
            order = f"order {resolution.target.client_order_id}"
            if resolution.write_failed:
                raise _resume_refused(resumed, f"how {order} ended could not be saved: {resolution.cause}. Try again.")
            if resolution.failure is not None:
                raise _resume_refused(resumed, f"how {order} ended could not be read: {resolution.failure}")
            if resolution.stale:
                raise _resume_refused(resumed, f"{order} changed while it was read. Try again.")
            if resolution.committed == OrderStatus.UNRESOLVED:
                raise _resume_refused(resumed, f"{order} is unresolved: {resolution.cause}; retry the resume")


def _resume_refused(resumed: RoundSession, why: str) -> ConflictError:
    return ConflictError(f"cannot resume session {resumed.session_id}: {why}")


def _beside_trading(resumed: RoundSession) -> ConflictError:
    return _resume_refused(
        resumed, f"another session on symbol={resumed.symbol!r} is sending an order or being closed out. Try again."
    )


def _note_listed_reports(
    persister: LiveOrderPersister, captured: Iterable[OrderToAsk], open_orders: Iterable[BrokerOrder]
) -> None:
    """Keep the filled quantity that the broker's open orders report for the captured orders among them."""
    listed = {order.broker_order_id: order for order in open_orders}
    for target in captured:
        if target.broker_order_id in listed:
            persister._memory.report(target.client_order_id, listed[target.broker_order_id].filled_quantity)


def _net_quantities(positions: Iterable[BrokerPosition]) -> dict[str, float]:
    """Return the broker's signed net quantity of each symbol, buys less sells."""
    held: dict[str, float] = {}
    for position in positions:
        held[position.symbol] = held.get(position.symbol, 0.0) + _signed(position.side, position.quantity)
    return held


def _sessions_net_quantity(sessions: Iterable[RoundSession], symbol: str) -> float:
    """Return the signed net quantity that the sessions of a symbol hold on it, from their books."""
    return sum(
        position.size if position.direction == "LONG" else -position.size
        for session in sessions
        if session.symbol == symbol
        for position in session.chain._own_positions()
        if position.symbol == symbol
    )


def plain_amount(value: float) -> str:
    """Return an amount in full precision and plain notation, so two different amounts never print alike."""
    text = format(Decimal(repr(value + 0.0)), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _cause(error: Exception) -> str:
    return str(error) or type(error).__name__


def _signed(side: str, quantity: float) -> float:
    return quantity if side.lower() in {"buy", "long"} else -quantity
