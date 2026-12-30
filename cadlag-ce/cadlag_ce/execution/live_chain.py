# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Single-chain live and paper runtime execution."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

import structlog

from cadlag_ce.core.domain import (
    FillRecord,
    FillResult,
    IntentOutcome,
    OHLCVBar,
    OrderIntent,
    OrderRecord,
    PortfolioState,
    PredictionOutput,
    RiskDecision,
    deployment_mode,
    require_intents_fit_bar,
    stamp_execution_lineage,
)
from cadlag_ce.core.order_fsm import IN_DOUBT_STATES, WORKING_STATES, OrderStatus
from cadlag_ce.core.protocols import AdapterContext
from cadlag_ce.core.user_code import storable
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.adapters.paper_order_adapter import PaperOrderAdapter
from cadlag_ce.execution.dataset_bars import to_utc_datetime
from cadlag_ce.execution.live_deployment_repository import error_reason
from cadlag_ce.execution.live_order_persister import SaveNotConfirmedError, rejection_text
from cadlag_ce.execution.live_reconciliation import session_activity
from cadlag_ce.execution.order_identity import build_client_order_id, parse_client_order_id
from cadlag_ce.execution.order_resolution import (
    RETRIED_BY_THE_ASKS,
    Found,
    OrderCheck,
    after_send,
    one_attempt,
    order_events,
    unresolved_once,
)
from cadlag_ce.execution.risk_engine import with_reference_price
from cadlag_ce.execution.session_close_out import (
    CloseOutContext,
    CloseOutDeadline,
    CloseOutProgress,
    CloseOutResult,
    CloseOutScope,
    ExternalClose,
    _resolve_close_out,
    close_out_session,
    prepare_close_out,
    record_working_order,
    save_dropped_orders,
    send_saved_order,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterable, Mapping
    from concurrent.futures import Executor
    from contextlib import AbstractContextManager

    import asyncpg

    from cadlag_ce.core.domain import FillSimConfig
    from cadlag_ce.core.protocols import (
        BarSource,
        InputShaper,
        ModelRuntime,
        OrderGateway,
        RuleEngine,
        StrategyAdapter,
    )
    from cadlag_ce.data.feature_store import FeatureStore
    from cadlag_ce.execution.adapters.base import OrderAdapter
    from cadlag_ce.execution.adapters.paper_order_adapter import CurrentBarContext
    from cadlag_ce.execution.live_deployment_repository import LiveDeploymentRepository
    from cadlag_ce.execution.live_order_persister import LiveOrderPersister
    from cadlag_ce.execution.live_reconciliation import WorkKind
    from cadlag_ce.execution.order_resolution import Resolution
    from cadlag_ce.execution.portfolio_book import PortfolioBook, Position
    from cadlag_ce.execution.risk_engine import RiskEngine

__all__ = ["BookRepairs", "BrokerFillApplication", "LiveChain", "SessionBook", "fill_result_from_record"]

logger = structlog.get_logger(__name__)


# The time a shutdown gives one session to detach; a detach that runs past it leaves its rows as a crash would.
_DETACH_SECONDS = 5.0


def fill_result_from_record(fill_record: FillRecord, order_record: OrderRecord) -> FillResult:
    """Convert a persisted fill row to the fill that a portfolio book applies.

    A running session and its recovery both read their fills through it, so they reach the same cash.
    """
    return FillResult(
        fill_price=fill_record.fill_price,
        quantity=abs(fill_record.quantity),
        direction=order_record.direction,
        commission=fill_record.commission,
        spread_cost_bps=0.0,
        slippage_cost_bps=fill_record.slippage_bps,
        timestamp=fill_record.filled_at or fill_record.timestamp,
        order_id=str(fill_record.order_id),
        financing_fee=fill_record.financing_fee,
    )


@dataclass
class BrokerFillApplication:
    """Context required to apply one newly reconciled broker fill."""

    order_record: OrderRecord
    fill_record: FillRecord
    intent: OrderIntent
    fill_result: FillResult
    cumulative_filled_quantity: float


class _PaperExecutionError(RuntimeError):
    """An interrupted opening batch must stop the chain before another decision."""


class _OrderUnresolvedError(RuntimeError):
    """A sent order whose outcome is not known, which stops the chain before it asks the broker for anything else."""


@dataclass(frozen=True, eq=False)
class _OwedRepair:
    """One reason to repair a book; each is told apart from a later one of the same session."""

    run: Callable[[], Awaitable[None]]


class BookRepairs:
    """The repairs that are owed on one portfolio book, by session.

    A repair brings the book up to date with what one session's records hold. It is owed when it failed, or when a
    step that may have written records was cut short. The chains that share a book share its repairs, so none of them
    decides anything on a book that lacks another one's fill.

    It holds each session's part of the book as well, and the one control that lets a close-out hold back what the
    other sessions of the deployment do.
    """



    def __init__(self) -> None:
        self._owed: dict[UUID, _OwedRepair] = {}
        self._books: dict[UUID, SessionBook] = {}
        # The writes of the sessions' records that are under way, and whether there is none.
        self._writes = 0
        self._no_write = asyncio.Event()
        self._no_write.set()
        # The tasks whose work is let in, and the one that holds the others back, with the symbols it closes.
        self._working: set[asyncio.Task[Any]] = set()
        self._nobody_works = asyncio.Event()
        self._closer: asyncio.Task[Any] | None = None
        self._open = asyncio.Event()
        self._open.set()
        self.closing_symbols: frozenset[str] = frozenset()

    @property
    def holding_back(self) -> bool:
        """Return whether a close-out holds the deployment's other work back now, so that ``admitted()`` would wait."""
        return self._closer is not None

    @asynccontextmanager
    async def admitted(self) -> AsyncIterator[None]:
        """Do work that can change the sessions' orders or the book, once no close-out holds it back.

        Work inside work that is let in already, or inside the close-out itself, goes on at once.
        """
        task = _this_task()
        if task is self._closer or task in self._working:
            yield
            return
        while self._closer is not None:
            await self._open.wait()
        self._working.add(task)
        try:
            yield
        finally:
            self._working.discard(task)
            if not self._working:
                self._nobody_works.set()

    @asynccontextmanager
    async def others_held_back(self, symbols: Collection[str]) -> AsyncIterator[None]:
        """Let nothing new in while the block runs, after the work that has started is finished."""
        task = _this_task()
        if self._closer is not None or task in self._working:
            raise RuntimeError("the deployment's other work is held back already, or by the work that asks for it")
        self._closer, self.closing_symbols = task, frozenset(symbols)
        self._open.clear()
        try:
            while self._working:
                self._nobody_works.clear()
                await self._nobody_works.wait()
            yield
        finally:
            self._closer, self.closing_symbols = None, frozenset()
            self._open.set()

    def session_book(
        self, session_id: UUID, portfolio: PortfolioBook, persister: LiveOrderPersister, *, live: bool
    ) -> SessionBook:
        """Return a session's part of the book; every chain of the session shares it, a replaced one's successor too."""
        book = self._books.get(session_id)
        if book is None:
            book = self._books[session_id] = SessionBook(session_id, portfolio, persister, self)
            if live:
                persister._share_book(session_id, book)
        return book

    def book_of(self, session_id: UUID) -> SessionBook | None:
        """Return a session's part of the book, or ``None`` for a session that the book does not hold."""
        return self._books.get(session_id)

    def begin_write(self) -> None:
        """Note that a write of a session's records starts: no view of the book is taken until it ends."""
        self._writes += 1
        self._no_write.clear()

    def end_write(self) -> None:
        """Note that a write has ended, after the repair that it asks for is owed."""
        self._writes -= 1
        if not self._writes:
            self._no_write.set()

    @property
    def sessions(self) -> frozenset[UUID]:
        """Return the sessions that a repair is owed for."""
        return frozenset(self._owed)

    def owe(self, session_id: UUID, repair: Callable[[], Awaitable[None]]) -> None:
        """Note that a session's repair has to run before the next decision on the book."""
        self._owed[session_id] = _OwedRepair(repair)

    def owed(self, session_id: UUID) -> _OwedRepair | None:
        """Return what is owed for a session; a repair takes it before it reads the records."""
        return self._owed.get(session_id)

    def settle(self, session_id: UUID, owed: _OwedRepair | None) -> None:
        """Note that a repair is done; one that was owed since it began stays owed."""
        if owed is not None and self._owed.get(session_id) is owed:
            del self._owed[session_id]

    async def run(self, session_id: UUID | None = None) -> None:
        """Run the repairs owed, or the one session's, until none is; one that fails raises and stays owed.

        It waits for a write that is under way first, since that can owe one. Nothing is awaited after the last check.
        """
        while True:
            if self._writes:
                await self._no_write.wait()
                continue
            keys = [key for key in self._owed if session_id is None or key == session_id]
            if not keys:
                return
            owed = self._owed[keys[0]]
            await owed.run()
            self.settle(keys[0], owed)


class SessionBook:
    """One session's part of a portfolio book: the recorded fills that it holds, and its working orders.

    It belongs to the session on its book and not to a chain, so a chain that replaces another one goes on with it, and
    a removed session keeps it.
    """

    def __init__(
        self, session_id: UUID, portfolio: PortfolioBook, persister: LiveOrderPersister, repairs: BookRepairs
    ) -> None:
        self.session_id = session_id
        # The recorded fills of this session that the book holds, by ID: a repair applies the others.
        self.applied_fill_ids: set[str] = set()
        self._portfolio = portfolio
        self._persister = persister
        self._repairs = repairs
        # Held while the records are read and applied to the book: another chain of the book can run this repair, and
        # no fill may be applied twice nor an order come back that a later read found finished.
        self._lock = asyncio.Lock()
        # Counts what an answer or a lookup puts in the book by itself, past the lock.
        self._changes = 0

    def changed(self) -> None:
        """Note that an answer or a lookup changed the book: a repair that read the records before reads them again."""
        self._changes += 1

    def begin_write(self) -> None:
        """Note that a write of the session's records starts."""
        self._repairs.begin_write()

    def end_write(self, *, changed: bool) -> None:
        """Note that a write has ended, and owe the repair for what it changed."""
        if changed:
            self.owe_repair()
        self._repairs.end_write()

    def owe_repair(self) -> None:
        """Note that the book may lack what the records hold."""
        self._repairs.owe(self.session_id, self.repair)

    def take_fill(self, fill_id: str) -> bool:
        """Note that the book holds a recorded fill, and return whether it lacked it until now."""
        lacked = fill_id not in self.applied_fill_ids
        self.applied_fill_ids.add(fill_id)
        return lacked

    async def repair(self) -> None:
        """Bring the book up to date with the session's records, without asking the broker.

        The recorded fills that the book lacks are applied, and the book's working orders become those that the records
        show working at the broker. A repair that fails or is cut short is owed, and it fails while it is not known
        whether a change of the session was saved.
        """
        try:
            async with self._lock:
                owed = self._repairs.owed(self.session_id)
                unknown = await self._persister._confirm_saves({self.session_id})
                if unknown is not None:
                    raise SaveNotConfirmedError({unknown})
                while True:
                    changes = self._changes
                    orders = await self._persister.get_orders_by_session(self.session_id)
                    fills = await self._persister.get_fills_by_session(self.session_id)
                    if changes == self._changes:
                        break
                self._persister._memory.filled_with_no_deal(orders, fills)
                self._apply_recorded_fills(orders, fills)
                self._refresh_working_orders(orders, fills)
                self._repairs.settle(self.session_id, owed)
        except BaseException:
            self.owe_repair()
            raise

    def _apply_recorded_fills(self, orders: list[OrderRecord], fills: list[FillRecord]) -> None:
        for application in self._broker_fill_applications(orders, fills):
            self._apply_broker_fill_application(application)
            if application.fill_record.broker_fill_id is not None:
                self.applied_fill_ids.add(application.fill_record.broker_fill_id)

    def _refresh_working_orders(self, orders: list[OrderRecord], fills: list[FillRecord]) -> None:
        """Make the book's working orders of this session those that its records show working at the broker."""
        for order in orders:
            if order.status.upper() in WORKING_STATES:
                filled = sum(abs(fill.quantity) for fill in fills if fill.order_id == order.order_id)
                # What the broker reported counts for the entry as soon as it is known, ahead of the order's deals.
                record_working_order(self._portfolio, order, max(filled, self._persister._memory.reported(order)))
            else:
                self._portfolio.remove_working_order(str(order.order_id))

    def _broker_fill_applications(
        self, orders: list[OrderRecord], fills: list[FillRecord]
    ) -> list[BrokerFillApplication]:
        orders_by_id = {order.order_id: order for order in orders}
        cumulative_filled_quantities: dict[UUID, float] = {}
        for fill in fills:
            cumulative_filled_quantities[fill.order_id] = cumulative_filled_quantities.get(fill.order_id, 0.0) + abs(
                fill.quantity
            )
        applications: list[BrokerFillApplication] = []
        for fill in fills:
            broker_fill_id = fill.broker_fill_id
            if broker_fill_id is None or broker_fill_id in self.applied_fill_ids:
                continue
            order = orders_by_id.get(fill.order_id)
            if order is None:
                continue
            intent = self._reconstruct_intent_from_order_record(order)
            applications.append(
                BrokerFillApplication(
                    order_record=order,
                    fill_record=fill,
                    intent=intent,
                    fill_result=fill_result_from_record(fill, order),
                    cumulative_filled_quantity=cumulative_filled_quantities.get(fill.order_id, 0.0),
                )
            )
        return applications

    def _reconstruct_intent_from_order_record(self, record: OrderRecord) -> OrderIntent:
        """Rebuild the bucket-owning intent context for persisted order state."""


        return OrderIntent(
            timestamp=record.timestamp,
            symbol=record.symbol,
            direction=record.direction,
            quantity=record.quantity,
            order_type=record.order_type,
            limit_price=record.limit_price,
            reason="reconstructed_live_fill",
            strategy_version=str(record.strategy_version_id),
            tag=record.tag,
            chain_id=record.chain_id,
            metadata={
                "client_order_id": record.client_order_id,
                "broker_order_id": record.broker_order_id,
            },
        )

    def _apply_broker_fill_application(self, application: BrokerFillApplication) -> None:
        """Apply one broker fill to portfolio state and working-order state."""
        self._portfolio.process_fill(application.fill_result, application.intent)
        order_id = str(application.order_record.order_id)
        status = application.order_record.status.upper()
        # An order in doubt is not known to work at the broker, so it is no working order either.
        if status not in WORKING_STATES:
            self._portfolio.remove_working_order(order_id)
            return
        record_working_order(self._portfolio, application.order_record, application.cumulative_filled_quantity)


class LiveChain:
    """CE runtime for one live or paper trading chain."""

    def __init__(
        self,
        chain_id: str,
        chain_config: dict[str, Any],
        runtime: ModelRuntime | None,
        adapter: StrategyAdapter,
        bar_source: BarSource,
        feature_store: FeatureStore,
        input_shaper: InputShaper | None,
        rule_engine: RuleEngine | None,
        model_version_id: UUID | None,
        portfolio: PortfolioBook,
        risk_engine: RiskEngine,
        order_adapter: OrderAdapter,
        order_gateway: OrderGateway | None,
        session_repository: LiveDeploymentRepository,
        order_persister: LiveOrderPersister,
        inference_pool: Executor,
        current_bar_context: CurrentBarContext | None = None,
        runtime_alert_callback: Callable[[dict[str, Any]], None] | None = None,
        broker_timeout: float | None = None,
        order_event_callback: Callable[[dict[str, Any]], None] | None = None,
        book_repairs: BookRepairs | None = None,
    ) -> None:
        self.chain_id = chain_id
        self.config = dict(chain_config)
        self.runtime = runtime
        self.input_shaper = input_shaper
        self.rule_engine = rule_engine
        self.adapter = adapter
        self.model_version_id = model_version_id
        self._bar_source = bar_source
        self._feature_store = feature_store
        self._portfolio = portfolio
        self._risk_engine = risk_engine
        self._order_adapter = order_adapter
        self._order_gateway = order_gateway
        self._session_repository = session_repository
        self._order_persister = order_persister
        self._inference_pool = inference_pool
        self._current_bar_context = current_bar_context
        self._runtime_alert_callback = runtime_alert_callback
        self._broker_timeout = broker_timeout
        # Takes the alerts of the chain's orders; without one they go where its other alerts go.
        self.order_event_callback = order_event_callback
        # Shared by the chains of one book.
        self.book_repairs = BookRepairs() if book_repairs is None else book_repairs
        # The order that a send is under way for, from before its save until its answer, or what the broker said when
        # asked, is written.
        self.sending_client_order_id: str | None = None
        # True only while the chain asks the broker about a send that got no usable answer.
        self.asking_broker = False

        self.symbol = str(chain_config["symbol"])
        self.interval = str(chain_config["interval"])
        self.status = "STARTING"
        self.last_bar_timestamp = datetime.utcnow()
        self.consecutive_stale_checks = 0

        window_size = max(int(chain_config.get("window_size", _model_window_size(chain_config))), 1)
        self.feature_buffer: deque[dict[str, Any]] = deque(maxlen=window_size * 2)
        # The bar time of each row of the feature buffer.
        self._feature_bar_times: deque[datetime] = deque(maxlen=window_size * 2)
        self.history: list[OHLCVBar] = []
        self._max_history_bars = max(
            int(chain_config.get("max_history_bars", 500)), int(chain_config.get("feature_lookback", 0))
        )
        self._window_size = window_size
        self._model_config = _model_config(chain_config)
        self._feature_config = dict(chain_config.get("feature_config") or {})
        self._parameter_timeline = chain_config["parameter_timeline"]
        self._strategy_version = str(chain_config["strategy_version_id"])
        self._mode = deployment_mode(chain_config)
        self._max_consecutive_failures = int(chain_config.get("max_consecutive_failures", 5))

        self._session_id: UUID | None = None
        self._task: asyncio.Task[None] | None = None
        # Held by a pause, a pause after failures and a resume, so that no change of the chain's status overlaps
        # another. A pause stops the chain's trading before it stores the paused status; until that status is stored,
        # the next pause stores it.
        self._status_lock = asyncio.Lock()
        self._pause_unstored = False
        # The recorded fills that the book holds, until the chain has a session whose part of the book names them.
        self._fills_before_start: set[str] = set()
        # The limit that a stop's first step started for this session, until its close-out takes it, and how far that
        # attempt has come.
        self._close_out_deadline: CloseOutDeadline | None = None
        self._close_out_progress = CloseOutProgress()
        # Reads again what tells whether another session of the deployment trades a symbol. A Pro deployment sets it.
        self.refresh_others: Callable[[], Awaitable[None]] | None = None
        # The stop or removal that this session's close-out is a part of. The manager sets it, for every step of it.
        self.close_out_scope: CloseOutScope | None = None
        self._bars_processed = 0
        self._heartbeat_interval = max(int(chain_config.get("heartbeat_every_n_bars", 50)), 1)
        self._order_sequence = 0
        self._paper_pending: tuple[datetime, list[OrderIntent]] | None = None
        self._paper_feedback: list[IntentOutcome] = []

    @property
    def session_id(self) -> UUID:
        """Return the active session identifier."""
        if self._session_id is None:
            raise RuntimeError("LiveChain has not been started")
        return self._session_id

    @property
    def send_in_progress(self) -> bool:
        """Return whether a live order of the chain is being saved, sent or asked about."""
        return self.sending_client_order_id is not None

    def _marked_as(self, kind: WorkKind) -> AbstractContextManager[None]:
        """Mark work of a live session for as long as it runs, for those that compare its symbol.

        A send and a close-out are ``trading`` work, a pause that the chain makes by itself is ``lifecycle`` work.
        """
        if self._mode != "live" or self._session_id is None:
            return nullcontext()
        return session_activity.working(self._session_id, str(self.config["broker"]), self.symbol, kind)

    @property
    def _session_book(self) -> SessionBook:
        """Return the session's part of the book, which outlives the chain."""
        book = self.book_repairs.session_book(
            self.session_id, self._portfolio, self._order_persister, live=self._mode == "live"
        )
        if self._fills_before_start:
            book.applied_fill_ids.update(self._fills_before_start)
            self._fills_before_start = set()
        return book

    async def start(
        self,
        *,
        start_paused: bool = False,
        defer_activation: bool = False,
        connect_order_adapter: bool = True,
        reserved_session_id: UUID | None = None,
        pause_reason: str | None = None,
    ) -> UUID:
        """Create or reuse a session row, initialize adapters, and start the bar loop.

        ``pause_reason`` says why the platform starts the chain paused, and is stored with that status.
        """
        self._session_id = await self._resolve_session_id_for_start(reserved_session_id)
        # From here on every write to the session's records is told to its book.
        _ = self._session_book
        await self._initialize_order_sequence_from_persistence()
        if connect_order_adapter:
            await self._order_adapter.connect(self.config)
        self.adapter.on_init(
            AdapterContext(
                symbol=self.symbol,
                timeframes=[self.interval],
                parameter_timeline=self._parameter_timeline,
                initial_cash=float(self.config.get("initial_cash", 100_000.0)),
                session_id=str(self._session_id),
                strategy_config=dict(self.config.get("strategy_config") or {}),
            )
        )
        self.status = "PAUSED" if start_paused else "RUNNING"
        await self._session_repository.update_session_status(self._session_id, self.status, reason=pause_reason)
        if not start_paused and not defer_activation:
            self.activate()
        return self._session_id

    def activate(self) -> None:
        """Release a successfully admitted chain without an intervening await."""
        if self.status == "RUNNING" and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._bar_loop())

    async def abort_initialization(self, reason: str, *, preserve_order_adapter: bool = False) -> None:
        """Release a failed inactive attempt and mark its session in error, with the reason that stopped it."""
        self._discard_paper_work("abort")
        await self._cancel_task()
        if not preserve_order_adapter:
            with suppress(Exception):
                await self._order_adapter.disconnect()
        self.status = "ERROR"
        if self._session_id is not None:
            await self._session_repository.update_session_status(self._session_id, "ERROR", reason=reason)

    async def cancel(self, *, disconnect_order_adapter: bool = True) -> None:
        """Stop bar processing and persist final session metadata.

        Pass ``disconnect_order_adapter=False`` when the order adapter is shared with other chains.
        """
        if self._session_id is None:
            return
        self.status = "STOPPING"
        if self._mode == "paper":
            self._discard_paper_work("stop")
            await self._cancel_task()
        await self._session_repository.update_session_status(self._session_id, "STOPPING")
        if self._mode == "live":
            await self._cancel_task()
        await self._record_final_state()
        if disconnect_order_adapter:
            await self._order_adapter.disconnect()
        self.status = "STOPPED"
        await self._session_repository.update_session_status(self._session_id, "STOPPED")

    async def detach(self, *, disconnect_order_adapter: bool = True) -> None:
        """Stop bar processing for a shutdown and leave the session as it is, to be recovered at the next start.

        The final snapshot and heartbeat are persisted as a stop persists them, but the session keeps its status
        and nothing is cancelled at the broker. Pass ``disconnect_order_adapter=False`` when the order adapter is
        shared with other chains. A detach that runs past its budget raises ``TimeoutError`` and leaves the rows
        as a crash would.
        """
        if self._session_id is None:
            return
        self._discard_paper_work("detach")
        async with asyncio.timeout(_DETACH_SECONDS):
            task = self._task
            if task is not None and not task.done():
                task.cancel()
                # A wait, not an await of the task, so that the budget's own cancellation is never swallowed.
                await asyncio.wait({task})
            await self._record_final_state()
            if disconnect_order_adapter:
                await self._order_adapter.disconnect()

    async def _record_final_state(self) -> None:
        """Persist the final portfolio snapshot and the last heartbeat of a stop or a detach."""
        if self._session_id is None:
            return
        snapshot = self._portfolio.snapshot(
            strategy_version=self._strategy_version,
            chain_id=self.chain_id,
            consume_intent_buffer=False,
        )
        await self._session_repository.update_session_metadata(
            self._session_id,
            {
                # It holds broker texts, such as a rejection's, which can have characters the database refuses.
                "final_snapshot": storable(snapshot.model_dump(mode="json")),
                "bars_processed": self._bars_processed,
                "last_bar_timestamp": self.last_bar_timestamp.isoformat(),
            },
        )
        await self._emit_heartbeat()

    async def pause(self, reason: str | None = None) -> None:
        """Pause processing without closing positions or broker orders.

        ``reason`` says why the platform pauses the chain itself, and is stored with the status; a user's pause gives
        none. The chain stops trading at once, and then its session's ``PAUSED`` status is stored. A pause with a reason
        is stored for a chain that is paused already too, so its session has a reason. A pause that arrives while
        another status change of the chain is under way waits for it. When the status cannot be stored, the error
        propagates and the chain stays paused; the next pause of the chain stores the status.
        """
        async with self._status_lock:
            if self._session_id is None:
                return
            if self.status == "RUNNING":
                self.status, self._pause_unstored = "PAUSED", True
            elif self.status != "PAUSED":
                return
            self._discard_paper_work("pause")
            await self._cancel_task()
            if self._pause_unstored or reason is not None:
                await self._session_repository.update_session_status(self._session_id, "PAUSED", reason=reason)
                self._pause_unstored = False

    async def _resolve_close_out(self) -> None:
        """Pause the chain and ask the broker about its session's orders in doubt: a stop's first step.

        It starts a new attempt, with the session's one limit for asks and waits on fills, which runs through the
        close-out. An order that stays in doubt raises ``ConflictError`` and leaves the chain and its session paused.
        """
        if self.status not in {"RUNNING", "PAUSED"} or self._session_id is None:
            return
        with self._marked_as("trading"):
            await self.pause()
            await _resolve_close_out(self._close_out_context(lambda _symbol: False, self._new_close_out_attempt()))

    def _new_close_out_attempt(self) -> CloseOutDeadline:
        self._close_out_progress.clear()
        self._close_out_deadline = CloseOutDeadline()
        return self._close_out_deadline

    async def prepare_close_out(self) -> None:
        """Pause the chain, cancel its session's open orders at the broker and record the session's fills.

        The session's orders in doubt are resolved first, unless this attempt has done so. A refusal raises
        ``ConflictError`` and leaves the chain and its session paused.
        """
        if self.status not in {"RUNNING", "PAUSED"} or self._session_id is None:
            return
        with self._marked_as("trading"):
            await self.pause()
            progress, deadline = self._close_out_progress, self._close_out_deadline
            if deadline is None or not progress.resolved or progress.prepared:
                # Nothing was resolved for it, or an earlier attempt was prepared and went no further.
                deadline = self._new_close_out_attempt()
            await prepare_close_out(self._close_out_context(lambda _symbol: False, deadline))

    async def close_out(self, *, others_trading: Callable[[str], bool]) -> CloseOutResult:
        """Pause the chain, then close its session out and return the external closes it recorded.

        ``others_trading`` tells whether another session of the deployment trades a symbol. A refusal raises
        ``ConflictError`` and leaves the chain and its session paused; no other status is written. The external closes
        that a close-out recorded before it ended early are raised as runtime alerts here.
        """
        if self.status not in {"RUNNING", "PAUSED"} or self._session_id is None:
            return CloseOutResult()
        with self._marked_as("trading"):
            return await self._close_out(others_trading)

    async def _close_out(self, others_trading: Callable[[str], bool]) -> CloseOutResult:
        await self.pause()
        # A close-out that follows a stop's earlier steps takes their limit; every other one starts a new one.
        if self._close_out_deadline is None:
            self._close_out_progress.clear()
        deadline, self._close_out_deadline = self._close_out_deadline or CloseOutDeadline(), None
        context = self._close_out_context(others_trading, deadline)
        try:
            return await close_out_session(context)
        except BaseException:
            # The caller raises the alerts of the external closes in the result, and this close-out gives none.
            for external in context.external_closes:
                self._alert_external_close(external)
            raise

    def _alert_external_close(self, external: ExternalClose) -> None:
        self._forward_order_event(
            {
                "event": "session_close_out_external",
                "session_id": str(self.session_id),
                "deployment_id": str(self.config["deployment_id"]),
                "symbol": external.symbol,
                "direction": external.direction,
                "quantity": external.quantity,
                "price": external.price,
            }
        )

    def _close_out_context(self, others_trading: Callable[[str], bool], deadline: CloseOutDeadline) -> CloseOutContext:
        return CloseOutContext(
            session_id=self.session_id,
            chain_id=self.chain_id,
            strategy_version=self._strategy_version,
            symbol=self.symbol,
            interval=self.interval,
            mode=self._mode,
            book=lambda: self._portfolio,
            positions=self._own_positions,
            other_net=self._other_sessions_net,
            others_trading=others_trading,
            order_adapter=self._order_adapter,
            order_gateway=self._order_gateway,
            bar_source=self._bar_source,
            persister=self._order_persister,
            next_client_order_id=self._next_client_order_id,
            order_counter=lambda: self._order_sequence,
            refresh_fills=self._reconcile_broker_fills,
            fill_applied=self._session_book.take_fill,
            broker_timeout=self._broker_timeout,
            order_events=self._forward_order_event,
            repair_book=self._repair_book,
            refresh_others=self._refresh_others,
            run_owed_repairs=self.book_repairs.run,
            book_deals_of=self._book_deals_of,
            owe_repair=self._session_book.owe_repair,
            late_external_close=self._alert_external_close,
            scope=self.close_out_scope or CloseOutScope(),
            progress=self._close_out_progress,
            deadline=deadline,
        )

    async def _refresh_others(self) -> None:
        if self.refresh_others is not None:
            await self.refresh_others()

    async def _book_deals_of(self, session_id: UUID, *, read: bool) -> bool:
        """Bring the shared book up to date with another session, for the close-out of this one.

        With ``read`` the broker's new deals of that session are recorded first, once. The other session goes on as it
        is. Returns whether the book holds the session at all.
        """
        book = self.book_repairs.book_of(session_id)
        if read:
            await self._order_persister.reconcile_fills(session_id, cast("OrderGateway", self._order_gateway))
        if book is not None:
            await book.repair()
        return book is not None

    def _own_positions(self) -> list[Position]:
        return self._portfolio.get_positions(strategy_version=self._strategy_version, chain_id=self.chain_id)

    def _other_sessions_net(self, symbol: str) -> float:
        """Return the signed net quantity that the other chains of a shared book hold on a symbol."""
        net = 0.0
        for position in self._portfolio.get_positions():
            if position.symbol != symbol:
                continue
            if position.chain_id == self.chain_id and position.strategy_version == self._strategy_version:
                continue
            net += position.size if position.direction == "LONG" else -position.size
        return net


    async def _ask_about_rows_in_doubt(self) -> list[Resolution]:
        """Ask the broker once about each of the session's orders whose outcome is not known, before a resume.

        A closing order that was never sent is finished first and not asked about. Returns the orders that stay in
        doubt. The book is brought up to date on every way out, so an order found working is in it again. A repair that
        fails is owed, and raises when nothing else refuses the resume. A change whose save is not confirmed always
        raises ``SaveNotConfirmedError``, and nothing is asked after it.
        """

        def settled(resolution: Resolution) -> None:
            for event in order_events(resolution, report_unresolved=True):
                self._forward_order_event(event)

        in_doubt: list[Resolution] = []
        try:
            unknown = await self._order_persister._confirm_saves({self.session_id})
            if unknown is not None:
                raise SaveNotConfirmedError({unknown})
            await save_dropped_orders(self._order_persister, {self.session_id}, self._forward_order_event)
            gateway = cast("OrderGateway", self._order_gateway)
            async with OrderCheck(
                gateway, self._order_persister, self.session_id, self._broker_timeout, settled=settled
            ) as check:
                if check.targets:
                    with suppress(*RETRIED_BY_THE_ASKS):
                        await check.read_session()
                for target in check.targets:
                    ask = one_attempt if target.status == OrderStatus.PENDING else unresolved_once
                    resolution = await ask(check, target)
                    if resolution.in_doubt:
                        in_doubt.append(resolution)
        except BaseException:
            with suppress(Exception):
                await self._repair_book()
            raise
        try:
            await self._repair_book()
        except SaveNotConfirmedError:
            raise
        except Exception:
            # An order in doubt refuses the resume already.
            if not in_doubt:
                raise
        return in_doubt

    async def resume(self, *, defer_activation: bool = False, conn: asyncpg.Connection | None = None) -> None:
        """Resume bar processing after a pause.

        Pass ``conn`` to write the ``RUNNING`` status on a connection that is inside a transaction, so the status
        commits or rolls back with it. Without one the status is written on a connection of its own. A resume that
        arrives while a pause of the chain is under way waits for it.
        """
        async with self._status_lock:
            if self.status != "PAUSED" or self._session_id is None:
                return
            # A bar loop that is still ending is ended before the resumed chain starts a new one.
            await self._cancel_task()
            if conn is None:
                await self._session_repository.update_session_status(self._session_id, "RUNNING")
            else:
                await self._session_repository.update_session_status(self._session_id, "RUNNING", conn=conn)
            self.status, self._pause_unstored = "RUNNING", False
            # What an attempt to close the session out found before it was refused says nothing about a later one.
            self._close_out_progress.clear()
        if not defer_activation:
            self.activate()

    async def _bar_loop(self) -> None:
        consecutive_failures = 0
        mark_read, last_processed = False, None
        stream = self._bar_source.subscribe(self.symbol, self.interval)
        async for bar in stream:
            if self.status != "RUNNING":
                break
            if self._paper_pending is not None and bar.timestamp <= self._paper_pending[0]:
                continue
            self.last_bar_timestamp = bar.timestamp
            if self._current_bar_context is not None:
                self._current_bar_context.set_bar(bar)
            try:
                if not mark_read:
                    last_processed, mark_read = await self._stored_last_processed_bar(), True
                # A bar waits here while the close-out of another session of the deployment holds it back, and it is
                # decided afterwards on a fresh view.
                async with self.book_repairs.admitted():
                    if last_processed is not None and to_utc_datetime(bar.timestamp) <= last_processed:
                        # The strategy had this bar before the pause or the restart. A rebuilt book still needs its
                        # price, and a rebuilt history the bar itself.
                        self._portfolio.update_price(bar.symbol, bar.close)
                        if not self.history or self.history[-1].timestamp < bar.timestamp:
                            self._append_history(bar)
                        continue
                    await self._process_bar(bar)
            except _OrderUnresolvedError as exc:
                await self._pause_for_unresolved_order(str(exc))
                break
            except _PaperExecutionError as exc:
                await self._pause_after_failures(consecutive_failures + 1, exc)
                break
            except Exception as exc:
                consecutive_failures += 1
                if consecutive_failures >= self._max_consecutive_failures:
                    await self._pause_after_failures(consecutive_failures, exc)
                    break
                continue

            consecutive_failures = 0
            self._append_history(bar)
            self._portfolio.record_bar(bar)
            self._bars_processed += 1
            if self._bars_processed % self._heartbeat_interval == 0:
                await self._heartbeat_step()



    async def _heartbeat_step(self) -> None:
        """Store the heartbeat and, for a live chain, read the broker's new fills; the bar loop outlives a failure.

        A part that fails is logged, does not count as a failed bar, and does not keep the other part from running. The
        repair that a failed fill read owes runs before the next decision, and fails that bar while it is not known
        whether a fill was saved.
        """
        try:
            await self._emit_heartbeat()
        except Exception as exc:
            self._log_failed_heartbeat_step("heartbeat", exc)
        if self._mode != "live":
            return
        try:
            async with self.book_repairs.admitted():
                await self._reconcile_broker_fills()
        except Exception as exc:
            self._log_failed_heartbeat_step("fill_read", exc)

    def _log_failed_heartbeat_step(self, step: str, error: Exception) -> None:
        logger.warning(
            "live_chain.heartbeat_step_failed",
            session_id=str(self._session_id),
            chain_id=self.chain_id,
            step=step,
            error_type=type(error).__name__,
            error_message=str(error),
        )

    def _append_history(self, bar: OHLCVBar) -> None:
        self.history.append(bar)
        if len(self.history) > self._max_history_bars:
            del self.history[: len(self.history) - self._max_history_bars]

    async def _stored_last_processed_bar(self) -> datetime | None:
        """Return the time of the last bar this session handed to its strategy, or ``None`` when none is stored."""
        row = await self._session_repository.get_session(self.session_id)
        config = row["config_json"] if row is not None else {}
        stored = (config.get("runtime_metadata") or {}).get("last_processed_bar")
        return None if stored is None else to_utc_datetime(stored)

    async def _resolve_session_id_for_start(self, reserved_session_id: UUID | None) -> UUID:
        if reserved_session_id is not None:
            await self._session_repository.adopt_reserved_session(
                reserved_session_id,
                UUID(str(self.config["deployment_id"])),
                self.chain_id,
                UUID(self._strategy_version),
                self.symbol,
                self._persistable_config(),
            )
            return reserved_session_id
        existing_session_id = self.config.get("session_id")
        if existing_session_id is not None:
            session_id = UUID(str(existing_session_id))
            await self._session_repository.update_session_metadata(
                session_id,
                {"resumed": True, "chain_id": self.chain_id},
            )
            return session_id
        return await self._session_repository.create_session(
            deployment_id=UUID(str(self.config["deployment_id"])),
            chain_id=self.chain_id,
            strategy_version_id=UUID(self._strategy_version),
            broker=str(self.config["broker"]),
            symbol=self.symbol,
            status="STARTING",
            config_json=self._persistable_config(),
        )

    def _persistable_config(self) -> dict[str, Any]:
        return {key: value for key, value in self.config.items() if key != "parameter_timeline"}

    def _next_client_order_id(self) -> str:
        """Return the next deterministic client-order id for this session."""
        self._order_sequence += 1
        return build_client_order_id(self.session_id, self.chain_id, self._order_sequence)

    async def _initialize_order_sequence_from_persistence(self) -> None:
        max_sequence = 0
        for order in await self._order_persister.get_orders_by_session(self.session_id):
            if order.client_order_id is None:
                continue
            identity = parse_client_order_id(order.client_order_id)
            if identity is None:
                continue
            if identity.session_id == self.session_id and identity.chain_id == self.chain_id:
                max_sequence = max(max_sequence, identity.sequence)
        self._order_sequence = max_sequence

    @property
    def applied_fill_ids(self) -> frozenset[str]:
        """Return the IDs of the recorded fills that this chain's book holds."""
        held = set() if self._session_id is None else self._session_book.applied_fill_ids
        return frozenset(held | self._fills_before_start)

    def mark_fills_applied(self, fill_ids: Iterable[str]) -> None:
        """Record that the book holds these fills, as a book rebuilt from them or an earlier chain's set says.

        Call it where the book is built, before the chain starts; a refresh applies every recorded fill not marked.
        """
        held = self._fills_before_start if self._session_id is None else self._session_book.applied_fill_ids
        held.update(fill_ids)

    async def _reconcile_broker_fills(self) -> None:
        """Record the broker's new fills, then bring the book up to date with the records.

        A cancel may cut this step short after a deal was recorded and before it was applied, and a step may fail
        there; the repair that is owed then applies what the records hold and the book lacks, and no fill is applied
        twice.
        """
        if self._order_gateway is None or self._session_id is None:
            return
        try:
            await self._order_persister.reconcile_fills(self._session_id, self._order_gateway)
        except BaseException:
            self._session_book.owe_repair()
            raise
        await self._repair_book()

    async def _repair_book(self) -> None:
        """Bring the book up to date with the session's records, without asking the broker."""
        await self._session_book.repair()

    async def _apply_paper_fill(
        self,
        order_id: UUID,
        result: OrderResult,
        intent: OrderIntent,
        bar: OHLCVBar,
        costs: FillSimConfig,
    ) -> None:
        await self._order_persister.persist_paper_fill(order_id, result, intent, bar, slippage_bps=costs.slippage_bps)
        if result.fill_price is None:
            return
        quantity = result.filled_quantity if result.filled_quantity > 0.0 else result.quantity
        self._portfolio.process_fill(
            FillResult(
                fill_price=result.fill_price,
                quantity=quantity,
                direction=result.direction,
                commission=result.commission,
                spread_cost_bps=costs.spread_bps,
                slippage_cost_bps=costs.slippage_bps,
                timestamp=result.timestamp or bar.timestamp,
                order_id=str(order_id),
            ),
            intent,
        )

    def _with_persisted_order_id(self, result: OrderResult, order_id: UUID) -> OrderResult:
        """Return an adapter result keyed by the persisted order UUID."""
        return replace(result, order_id=str(order_id))

    def _warn_paper_drop(self, reason: str, count: int, client_order_id: str | None = None) -> None:
        details = {
            "session_id": str(self.session_id),
            "chain_id": self.chain_id,
            "count": count,
            "reason": reason,
            "client_order_id": client_order_id,
        }
        logger.warning("paper_intents_discarded", **details)
        self._emit_runtime_alert({"event": "paper_intents_discarded", **details})

    def _discard_paper_work(self, reason: str) -> None:
        pending, self._paper_pending = self._paper_pending, None
        self._paper_feedback.clear()
        if pending is not None:
            self._warn_paper_drop(reason, len(pending[1]))

    async def _fill_paper_markets(self, bar: OHLCVBar) -> None:
        pending, self._paper_pending = self._paper_pending, None
        assert pending is not None
        _, intents = pending
        for index, intent in enumerate(intents):
            previous_sequence = self._order_sequence
            try:
                self._portfolio.update_price(bar.symbol, bar.open)
                snapshot = self._portfolio.snapshot(
                    strategy_version=self._strategy_version, chain_id=self.chain_id, consume_intent_buffer=False
                )
                self._portfolio.update_price(bar.symbol, bar.close)
                await self._check_and_submit(intent, snapshot, bar, bar.open)
            except (Exception, asyncio.CancelledError) as exc:
                client_id = None
                if self._order_sequence != previous_sequence:
                    client_id = build_client_order_id(self.session_id, self.chain_id, self._order_sequence)
                self._warn_paper_drop(type(exc).__name__, len(intents) - index, client_id)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                raise _PaperExecutionError(str(exc)) from exc

    async def _process_bar(self, bar: OHLCVBar) -> None:
        try:
            if self._paper_pending is not None:
                await self._fill_paper_markets(bar)
        finally:
            self._portfolio.update_price(bar.symbol, bar.close)
        snapshot = self._chain_view() if self._mode == "paper" else None

        features = self._feature_store.compute_for_bar(bar, self.history, self._feature_config)
        prediction = None
        if features and not self._is_rule_based:
            # A resume may offer a bar again that failed before its mark was stored: its row replaces the one that
            # the failed attempt left, so that no model window holds a bar twice.
            while self._feature_bar_times and self._feature_bar_times[-1] >= bar.timestamp:
                self._feature_bar_times.pop()
                self.feature_buffer.pop()
            self._feature_bar_times.append(bar.timestamp)
            self.feature_buffer.append(dict(features))
            if len(self.feature_buffer) >= self._window_size:
                prediction = await self._predict(bar)

        # Stored before the strategy is called, so that no bar reaches it twice across a pause, a restart or a crash.
        await self._session_repository.update_session_metadata(
            self.session_id, {"last_processed_bar": to_utc_datetime(bar.timestamp).isoformat()}
        )
        if snapshot is None:
            # Another chain of the book can have changed it while the mark was stored. From here to the strategy's call
            # nothing waits, so the strategy sees the book as it is, at this bar's close.
            snapshot = await self._live_view(bar)
        signal = None
        if features and self._is_rule_based:
            if self.rule_engine is None:
                raise RuntimeError("rule-based LiveChain requires a RuleEngine")
            # A crossover rule remembers the bar it evaluated, so it evaluates only a bar whose mark is stored: a failed
            # store then leaves the crossover for the next bar.
            signal = self.rule_engine.evaluate(cast("Mapping[str, float]", features), bar)
        # Take the outcomes only once the hook can run, so that a failure before it keeps them for the next bar. The
        # book and recent fills are shared.
        if self._mode == "paper":
            outcomes, self._paper_feedback = self._paper_feedback, []
        else:
            outcomes = self._portfolio.snapshot(consume_intent_buffer=True).last_intents_outcome
        snapshot = snapshot.model_copy(update={"last_intents_outcome": outcomes})
        if signal is not None:
            intents = self.adapter.on_rule_signal(signal, bar, snapshot.positions, snapshot)
        elif prediction is not None:
            intents = self.adapter.on_prediction(prediction, bar, snapshot.positions, snapshot)
        else:
            intents = self.adapter.on_bar_without_prediction(bar, snapshot.positions, snapshot)
        await self._process_intents(intents, snapshot, bar)

    def _chain_view(self) -> PortfolioState:
        """Return the book as this chain sees it, and take no outcome from it."""
        return self._portfolio.snapshot(
            strategy_version=self._strategy_version, chain_id=self.chain_id, consume_intent_buffer=False
        )

    async def _live_view(self, bar: OHLCVBar) -> PortfolioState:
        """Return the view that a live decision is made on: no repair is owed, and the symbol is at the bar's close."""
        await self.book_repairs.run()
        # A repair opens a position at its fill's price.
        self._portfolio.update_price(bar.symbol, bar.close)
        return self._chain_view()

    async def _predict(self, bar: OHLCVBar) -> PredictionOutput:
        if self.runtime is None or self.input_shaper is None or self.model_version_id is None:
            raise RuntimeError("ML LiveChain requires runtime, input_shaper, and model_version_id")
        shaped_features = self.input_shaper.shape_inference_input(list(self.feature_buffer), self._model_config)
        loop = asyncio.get_running_loop()
        raw_prediction = await loop.run_in_executor(self._inference_pool, self.runtime.predict, shaped_features)
        if not isinstance(raw_prediction, PredictionOutput):
            raise TypeError("ModelRuntime.predict() must return PredictionOutput")
        return raw_prediction.with_execution_lineage(
            self.model_version_id,
            model_version=str(self.model_version_id),
            timestamp=bar.timestamp,
        )

    def _record_outcome(self, outcome: IntentOutcome) -> None:
        if self._mode == "paper":
            self._paper_feedback.append(outcome)
        else:
            self._portfolio.record_intent_outcome(outcome)

    async def _process_intents(self, intents: list[OrderIntent], snapshot: PortfolioState, bar: OHLCVBar) -> None:

        intents = require_intents_fit_bar(intents, bar)
        pending: list[OrderIntent] = []
        try:
            for index, intent in enumerate(intents):
                stamped = stamp_execution_lineage(
                    intent, strategy_version=self._strategy_version, chain_id=self.chain_id
                )
                if self._mode == "live" and index > 0:
                    snapshot = await self._live_view(bar)
                if self._mode == "paper" and stamped.order_type == "MARKET":
                    pending.append(stamped)
                else:
                    await self._check_and_submit(stamped, snapshot, bar, bar.close)
        except (Exception, asyncio.CancelledError) as exc:
            if pending:
                self._warn_paper_drop(type(exc).__name__, len(pending))
            raise
        if pending:
            self._paper_pending = (bar.timestamp, pending)

    async def _check_and_submit(
        self, intent: OrderIntent, snapshot: PortfolioState, bar: OHLCVBar, reference: float
    ) -> None:
        check = self._risk_engine.check_order(with_reference_price(intent, reference), snapshot)
        if check.decision == RiskDecision.REJECTED or check.adjusted_quantity <= 0.0:
            self._record_outcome(
                IntentOutcome(
                    intent_id=intent.intent_id,
                    symbol=intent.symbol,
                    direction=intent.direction,
                    quantity=intent.quantity,
                    disposition="RISK_REJECTED",
                    reason=check.reason,
                )
            )
            return
        await self._submit_approved_intent(intent, check.adjusted_quantity, check.decision, check.reason, bar)

    async def _submit_approved_intent(
        self,
        intent: OrderIntent,
        quantity: float,
        risk_decision: RiskDecision,
        risk_reason: str,
        bar: OHLCVBar,
    ) -> None:
        if self._mode == "live":
            # Marked until the order's first fills are read: a fill that is not in the book yet is no difference.
            with self._marked_as("trading"):
                await self._submit_live_intent(intent, quantity, risk_decision, risk_reason)
            return
        client_order_id = self._next_client_order_id()
        order_type = intent.order_type.upper()
        if order_type == "MARKET":
            if not isinstance(self._order_adapter, PaperOrderAdapter):
                raise TypeError("Paper execution requires a PaperOrderAdapter")
            result = await self._order_adapter.submit_order_on_bar(
                intent.symbol, intent.direction, quantity, bar, client_order_id=client_order_id
            )
            if result.status != "FILLED" or result.fill_price is None or result.filled_quantity != quantity:
                raise RuntimeError("Incomplete paper market fill")
        else:
            if self._current_bar_context is not None:
                self._current_bar_context.set_bar(bar)
            result = await self._order_adapter.submit_order(
                symbol=intent.symbol,
                direction=intent.direction,
                quantity=quantity,
                order_type=order_type,
                price=intent.limit_price if order_type == "LIMIT" else None,
                client_order_id=client_order_id,
            )
        if result.status.upper() == OrderStatus.REJECTED:
            self._record_outcome(self._rejected_outcome(intent, quantity, result.error_message or ""))
            return

        order_id = await self._order_persister.persist_order(intent, result, self.session_id)
        persisted_result = self._with_persisted_order_id(result, order_id)
        if persisted_result.status.upper() == "FILLED":
            # A shared adapter can apply other costs than this chain's validated run binds, so the adapter names them.
            costs = cast("PaperOrderAdapter", self._order_adapter).fill_sim_config
            await self._apply_paper_fill(order_id, persisted_result, intent, bar, costs)
        self._portfolio.record_submission(intent, persisted_result)
        self._record_outcome(self._intent_outcome(intent, persisted_result, risk_decision, risk_reason))



    async def _submit_live_intent(
        self, intent: OrderIntent, quantity: float, risk_decision: RiskDecision, risk_reason: str
    ) -> None:
        """Save a live order, send it, and write what became of it before the chain does anything else.

        A save that fails sends nothing and fails the bar. A send with no usable answer is resolved by asking the broker.
        An order whose outcome stays unknown raises ``_OrderUnresolvedError``, which pauses the chain, and so does an
        earlier order that another reader has found unresolved, before anything is sent.
        """
        await self._require_no_unresolved_order()
        client_order_id = self._next_client_order_id()

        def answered(result: OrderResult) -> None:
            self._take_answer(intent, quantity, order_id, client_order_id, result, risk_decision, risk_reason)

        def answered_late(result: OrderResult) -> None:
            # The bar is over, so the strategy gets no outcome; the repair that is owed brings the book up to date.
            if result.status.upper() == OrderStatus.REJECTED:
                reason = rejection_text(result.error_message, client_order_id)
                self._emit_order_event("order_rejected", client_order_id, reason=reason)

        self.sending_client_order_id = client_order_id
        try:
            order_id = await self._order_persister.persist_pending_order(
                intent.model_copy(update={"quantity": quantity}), client_order_id, self.session_id
            )
            # One that became unresolved while the row was saved stops the send too. The row stays ``PENDING``, as a pause
            # at this moment leaves it, and whoever asks about it next finds that the broker never got the order.
            await self._require_no_unresolved_order()
            try:
                sent = await send_saved_order(
                    self._order_adapter,
                    self._order_persister,
                    intent,
                    quantity,
                    order_id=order_id,
                    client_order_id=client_order_id,
                    session_id=self.session_id,
                    answered=answered,
                    answered_late=answered_late,
                )
                if sent.row_unread:
                    raise await self._in_doubt(client_order_id, sent.cause)
                if sent.answer is None:
                    await self._resolve_unanswered_send(
                        intent, order_id, client_order_id, sent.cause, risk_decision, risk_reason
                    )
            except BaseException:
                # The answer, or deals of the session's other orders, can be saved and not be in the book.
                self._session_book.owe_repair()
                raise
        finally:
            self.sending_client_order_id = None

        if sent.answer is None:
            await self._repair_book()
        elif sent.answer.status.upper() != OrderStatus.REJECTED:
            await self._reconcile_broker_fills()


    async def _require_no_unresolved_order(self) -> None:
        """Raise ``_OrderUnresolvedError`` while the session waits for its pause because of an unresolved order.

        The orders are read again: one that has left doubt since stops nothing. Nothing is awaited after the last look.
        The error gives the reason that was noted with the order, so the pause stores it whoever makes it first.
        """
        memory = self._order_persister._memory
        while awaited := memory.awaiting_pause(self.session_id):
            try:
                rows = await self._order_persister.get_orders_by_session(self.session_id)
            except Exception as exc:
                noted = next(filter(None, map(memory.pause_reason, awaited)), None)
                raise _OrderUnresolvedError(noted or "an unresolved order of the session cannot be read") from exc
            for order in rows:
                if order.order_id in awaited and order.status.upper() == OrderStatus.UNRESOLVED:
                    noted = memory.pause_reason(order.order_id)
                    raise _OrderUnresolvedError(noted or f"order {order.client_order_id} is unresolved")
            for order_id in awaited:
                memory.pause_settled(order_id)

    def _take_answer(
        self,
        intent: OrderIntent,
        quantity: float,
        order_id: UUID,
        client_order_id: str,
        answer: OrderResult,
        risk_decision: RiskDecision,
        risk_reason: str,
    ) -> None:
        """Take what follows from an answer that is saved: the alert, the working order and the one outcome.

        Nothing in it waits, so a pause cannot come between the saved answer and the book.
        """
        self._session_book.changed()
        if answer.status.upper() == OrderStatus.REJECTED:
            reason = rejection_text(answer.error_message, client_order_id)
            self._emit_order_event("order_rejected", client_order_id, reason=reason)
            self._record_outcome(self._rejected_outcome(intent, quantity, reason))
            return
        result = self._with_persisted_order_id(answer, order_id)
        self._portfolio.record_submission(intent, result)
        self._record_outcome(self._intent_outcome(intent, result, risk_decision, risk_reason))

    async def _resolve_unanswered_send(
        self,
        intent: OrderIntent,
        order_id: UUID,
        client_order_id: str,
        cause: str,
        risk_decision: RiskDecision,
        risk_reason: str,
    ) -> None:
        """Ask the broker what became of a send, and take what follows from the answer as soon as it is saved.

        An order that stays in doubt raises ``_OrderUnresolvedError``. A failure to take what follows from a saved
        answer is raised as it is: the order's outcome is known then.
        """
        logger.warning(
            "live_order_unanswered", session_id=str(self.session_id), client_order_id=client_order_id, cause=cause
        )

        failures: list[Exception] = []
        in_time = True

        def settled(resolution: Resolution) -> None:
            for event in order_events(resolution, report_unresolved=True):
                self._forward_order_event(event)
            # What is learned once the bar is over gives the strategy no outcome.
            if resolution.order is None or resolution.in_doubt or not in_time:
                return
            found = resolution.observation if isinstance(resolution.observation, Found) else None
            try:
                self._take_resolved_order(intent, resolution.order, found, risk_decision, risk_reason)
            except Exception as exc:
                failures.append(exc)

        self.asking_broker = True
        try:
            gateway = cast("OrderGateway", self._order_gateway)
            async with OrderCheck(
                gateway, self._order_persister, self.session_id, self._broker_timeout, settled=settled
            ) as check:
                target = next((target for target in check.targets if target.order_id == order_id), None)
                check.ask_only([] if target is None else [target])
                resolution = None if target is None else await after_send(check, target)
            order = await self._saved_order(order_id) if resolution is None else resolution.order
        except Exception as exc:
            raise await self._in_doubt(client_order_id, _cause(exc)) from exc
        finally:
            self.asking_broker = False
            in_time = False

        if failures:
            raise failures[0]
        if resolution is None and order is not None and order.status.upper() not in IN_DOUBT_STATES:
            # Its answer was saved after all, and only the row says so.
            if order.status.upper() == OrderStatus.REJECTED:
                self._emit_order_event("order_rejected", client_order_id, reason=_rejection_of(order))
            self._take_resolved_order(intent, order, None, risk_decision, risk_reason)
            return
        if resolution is None or resolution.in_doubt:
            moved = resolution is not None and resolution.previous != resolution.committed
            why = (resolution.cause if resolution is not None else None) or cause
            raise await self._in_doubt(client_order_id, why, alerted=moved)

    def _take_resolved_order(
        self,
        intent: OrderIntent,
        order: OrderRecord,
        found: Found | None,
        risk_decision: RiskDecision,
        risk_reason: str,
    ) -> None:
        """Record the one outcome of an order that the broker was asked about, and its working order as reported.

        Its deals are applied by the repair that follows, which keeps the reported quantity until they catch up.
        """
        self._session_book.changed()
        if order.status.upper() == OrderStatus.REJECTED:
            self._record_outcome(self._rejected_outcome(intent, order.quantity, _rejection_of(order)))
            return
        deals = () if found is None else found.deals
        filled = sum(abs(deal.quantity) for deal in deals)
        price = sum(deal.price * abs(deal.quantity) for deal in deals) / filled if filled > 0.0 else None
        reported = max(filled, 0.0 if found is None else found.order.filled_quantity)
        if order.status.upper() in WORKING_STATES:
            record_working_order(self._portfolio, order, reported)
        result = OrderResult(
            order_id=str(order.order_id),
            quantity=order.quantity,
            filled_quantity=reported,
            status=order.status.upper(),
            fill_price=price,
        )
        self._record_outcome(self._intent_outcome(intent, result, risk_decision, risk_reason))

    async def _in_doubt(self, client_order_id: str, cause: str, *, alerted: bool = False) -> _OrderUnresolvedError:
        """Raise the alert of an order whose outcome is not known, and return the error that pauses the chain.

        The alert comes first, so that a pause or a stop that cuts the rest short does not lose it. A move to
        ``UNRESOLVED`` that was saved is ``alerted`` already.
        """
        if not alerted:
            self._emit_order_event("order_unresolved", client_order_id, cause=cause)
        # The check can have saved deals of the session's other orders. A repair that fails is owed.
        with suppress(Exception):
            await self._repair_book()
        return _OrderUnresolvedError(f"order {client_order_id} is unresolved: {cause}")

    async def _saved_order(self, order_id: UUID) -> OrderRecord:
        for order in await self._order_persister.get_orders_by_session(self.session_id):
            if order.order_id == order_id:
                return order
        raise LookupError(f"order not found: {order_id}")

    def _rejected_outcome(self, intent: OrderIntent, quantity: float, reason: str) -> IntentOutcome:
        return IntentOutcome(
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            direction=intent.direction,
            quantity=quantity,
            disposition="BROKER_REJECTED",
            reason=reason,
        )

    def _intent_outcome(
        self,
        intent: OrderIntent,
        result: OrderResult,
        risk_decision: RiskDecision,
        risk_reason: str,
    ) -> IntentOutcome:
        status = result.status.upper()
        if risk_decision == RiskDecision.REDUCED:
            disposition = "RISK_REDUCED"
        elif status == "FILLED":
            disposition = "FILLED"
        elif status in {"CANCELLED", "EXPIRED"} and result.filled_quantity <= 0.0:
            # Only a result that filled nothing is no fill; one that filled in part before its remainder was
            # cancelled is reported as submitted, like a part fill whose remainder still works.
            disposition = "NO_FILL"
        else:
            disposition = "SUBMITTED"
        return IntentOutcome(
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            direction=intent.direction,
            quantity=result.quantity,
            disposition=cast("Any", disposition),
            adjusted_quantity=result.quantity if risk_decision == RiskDecision.REDUCED else None,
            reason=risk_reason,
            fill_price=result.fill_price,
            order_id=result.order_id,
        )

    async def _emit_heartbeat(self) -> None:
        if self._session_id is None:
            return
        snapshot = self._portfolio.snapshot(
            strategy_version=self._strategy_version,
            chain_id=self.chain_id,
            consume_intent_buffer=False,
        )
        await self._session_repository.record_heartbeat(
            self._session_id,
            equity=snapshot.equity,
            open_positions=len(snapshot.positions),
            metadata={
                "bars_processed": self._bars_processed,
                "last_bar_timestamp": self.last_bar_timestamp.isoformat(),
            },
        )

    async def _pause_after_failures(self, consecutive_failures: int, error: Exception) -> None:
        """Pause the chain from its own bar loop, which ends when this returns."""
        with self._marked_as("lifecycle"):
            await self._store_pause_after_failures(consecutive_failures, error)

    async def _store_pause_after_failures(self, consecutive_failures: int, error: Exception) -> None:
        async with self._status_lock:
            if self.status != "RUNNING" or self._session_id is None:
                return
            self.status, self._pause_unstored = "PAUSED", True
            if isinstance(error, _PaperExecutionError):
                reason = "paper_execution_failed"
                stored = f"the paper market orders failed: {error_reason(error.__cause__ or error)}"
            else:
                reason = "max_consecutive_failures"
                stored = f"{consecutive_failures} bars in a row failed; the last error was {error_reason(error)}"
            self._discard_paper_work(reason)
            try:
                await self._session_repository.update_session_status(self._session_id, "PAUSED", reason=stored)
            except Exception as write_error:
                self._alert_unstored_pause(reason, write_error)
                return
            self._pause_unstored = False
        self._emit_runtime_alert(
            {
                "event": "chain_paused",
                "reason": reason,
                "chain_id": self.chain_id,
                "session_id": str(self._session_id),
                "symbol": self.symbol,
                "mode": self._mode,
                "consecutive_failures": consecutive_failures,
                "max_consecutive_failures": self._max_consecutive_failures,
                "last_bar_timestamp": self.last_bar_timestamp.isoformat(),
                "error_type": type(error).__name__,
                "error_message": str(error),
            }
        )

    async def _pause_for_unresolved_order(self, reason: str) -> None:
        """Pause the chain from its own bar loop, which ends when this returns; the order's alert is raised already."""
        with self._marked_as("lifecycle"):
            await self._store_pause_for_unresolved_order(reason)

    async def _store_pause_for_unresolved_order(self, reason: str) -> None:
        async with self._status_lock:
            if self.status != "RUNNING" or self._session_id is None:
                return
            self.status, self._pause_unstored = "PAUSED", True
            try:
                await self._session_repository.update_session_status(self._session_id, "PAUSED", reason=reason)
            except Exception as write_error:
                self._alert_unstored_pause("order_unresolved", write_error)
                return
            self._pause_unstored = False

    def _alert_unstored_pause(self, reason: str, error: Exception) -> None:
        """Tell that the chain is paused and its status is not stored.

        The chain stays paused, and the next pause, stop or resume of the session stores its status. The warning is
        logged as well, since a runtime alert callback may drop the alert.
        """
        failure = {
            "reason": reason,
            "chain_id": self.chain_id,
            "session_id": str(self._session_id),
            "symbol": self.symbol,
            "mode": self._mode,
            "error_type": type(error).__name__,
            "error_message": str(error),
        }
        logger.warning("live_chain_pause_failed", **failure)
        self._emit_runtime_alert({"event": "chain_pause_failed", **failure})

    def _emit_order_event(self, event: str, client_order_id: str, **details: str) -> None:
        self._forward_order_event(
            {"event": event, "session_id": str(self.session_id), "client_order_id": client_order_id, **details}
        )

    def _forward_order_event(self, event: dict[str, Any]) -> None:
        """Log what became of one order and raise it as a runtime alert."""
        logger.warning(event["event"], **{key: value for key, value in event.items() if key != "event"})
        callback = self.order_event_callback or self._runtime_alert_callback
        if callback is not None:
            with suppress(Exception):
                callback(dict(event))

    def _emit_runtime_alert(self, alert: dict[str, Any]) -> None:
        callback = self._runtime_alert_callback
        if callback is None:
            return
        with suppress(Exception):
            callback(dict(alert))

    async def _cancel_task(self) -> None:
        task = self._task
        if task is None or task.done():
            return
        task.cancel()
        # A wait, not an await of the task, so that a cancellation of the caller is never swallowed.
        await asyncio.wait({task})
        if not task.cancelled():
            task.result()

    @property
    def _is_rule_based(self) -> bool:
        return self.rule_engine is not None and self.runtime is None


def _this_task() -> asyncio.Task[Any]:
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("the live work of a deployment belongs to a running task")
    return task


def _rejection_of(order: OrderRecord) -> str:
    return str((order.broker_metadata or {}).get("rejection") or "")


def _cause(error: Exception) -> str:
    return str(error) or type(error).__name__


def _model_config(chain_config: dict[str, Any]) -> dict[str, Any]:
    value = chain_config.get("model_config")
    if isinstance(value, dict):
        return dict(value)
    return dict(chain_config)


def _model_window_size(chain_config: dict[str, Any]) -> int:
    value = _model_config(chain_config).get("window_size", 1)
    return int(value)
