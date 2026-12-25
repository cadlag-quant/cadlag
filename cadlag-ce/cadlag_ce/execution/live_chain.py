# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Single-chain live and paper runtime execution."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import suppress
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
    stamp_execution_lineage,
)
from cadlag_ce.core.protocols import AdapterContext
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.adapters.paper_order_adapter import PaperOrderAdapter
from cadlag_ce.execution.dataset_bars import to_utc_datetime
from cadlag_ce.execution.order_identity import build_client_order_id, parse_client_order_id
from cadlag_ce.execution.risk_engine import with_reference_price
from cadlag_ce.execution.session_close_out import (
    CloseOutContext,
    CloseOutDeadline,
    CloseOutResult,
    close_out_session,
    prepare_close_out,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping
    from concurrent.futures import Executor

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
    from cadlag_ce.execution.portfolio_book import PortfolioBook, Position
    from cadlag_ce.execution.risk_engine import RiskEngine

__all__ = ["BrokerFillApplication", "LiveChain"]

logger = structlog.get_logger(__name__)


_TERMINAL_ORDER_STATUSES = frozenset({"FILLED", "CANCELLED", "EXPIRED", "REJECTED"})
# The time a shutdown gives one session to detach; a detach that runs past it leaves its rows as a crash would.
_DETACH_SECONDS = 5.0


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
        # The recorded fills of this session that the book holds, by ID: a refresh applies the others.
        self._applied_fill_ids: set[str] = set()
        # The limit that a stop's prepare step started for this session, until its close-out takes it.
        self._close_out_deadline: CloseOutDeadline | None = None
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

    async def start(
        self,
        *,
        start_paused: bool = False,
        defer_activation: bool = False,
        connect_order_adapter: bool = True,
        reserved_session_id: UUID | None = None,
    ) -> UUID:
        """Create or reuse a session row, initialize adapters, and start the bar loop."""
        self._session_id = await self._resolve_session_id_for_start(reserved_session_id)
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
        await self._session_repository.update_session_status(self._session_id, self.status)
        if not start_paused and not defer_activation:
            self.activate()
        return self._session_id

    def activate(self) -> None:
        """Release a successfully admitted chain without an intervening await."""
        if self.status == "RUNNING" and (self._task is None or self._task.done()):
            self._task = asyncio.create_task(self._bar_loop())

    async def abort_initialization(self, *, preserve_order_adapter: bool = False) -> None:
        """Release a failed inactive attempt and mark its session in error."""
        self._discard_paper_work("abort")
        await self._cancel_task()
        if not preserve_order_adapter:
            with suppress(Exception):
                await self._order_adapter.disconnect()
        self.status = "ERROR"
        if self._session_id is not None:
            await self._session_repository.update_session_status(self._session_id, "ERROR")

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
                "final_snapshot": snapshot.model_dump(mode="json"),
                "bars_processed": self._bars_processed,
                "last_bar_timestamp": self.last_bar_timestamp.isoformat(),
            },
        )
        await self._emit_heartbeat()

    async def pause(self) -> None:
        """Pause processing without closing positions or broker orders.

        The chain stops trading at once, and then its session's ``PAUSED`` status is stored. A pause that arrives while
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
            if self._pause_unstored:
                await self._session_repository.update_session_status(self._session_id, "PAUSED")
                self._pause_unstored = False

    async def prepare_close_out(self) -> None:
        """Pause the chain, cancel its session's open orders at the broker and record the session's fills.

        A refusal raises ``ConflictError`` and leaves the chain and its session paused.
        """
        if self.status not in {"RUNNING", "PAUSED"} or self._session_id is None:
            return
        await self.pause()
        # The session's one limit for waits on fills starts here and runs through its close-out.
        self._close_out_deadline = CloseOutDeadline()
        await prepare_close_out(self._close_out_context(lambda _symbol: False, self._close_out_deadline))

    async def close_out(self, *, others_trading: Callable[[str], bool]) -> CloseOutResult:
        """Pause the chain, then close its session out and return the external closes it recorded.

        ``others_trading`` tells whether another session of the deployment trades a symbol. A refusal raises
        ``ConflictError`` and leaves the chain and its session paused; no other status is written.
        """
        if self.status not in {"RUNNING", "PAUSED"} or self._session_id is None:
            return CloseOutResult()
        await self.pause()
        # A close-out that follows a prepare step takes its limit; every other one starts a new one.
        deadline, self._close_out_deadline = self._close_out_deadline or CloseOutDeadline(), None
        return await close_out_session(self._close_out_context(others_trading, deadline))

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
            fill_applied=self._applied_fill_ids.add,
            deadline=deadline,
        )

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
                if last_processed is not None and to_utc_datetime(bar.timestamp) <= last_processed:
                    # The strategy had this bar before the pause or the restart. A rebuilt book still needs its price,
                    # and a rebuilt history the bar itself.
                    self._portfolio.update_price(bar.symbol, bar.close)
                    if not self.history or self.history[-1].timestamp < bar.timestamp:
                        self._append_history(bar)
                    continue
                await self._process_bar(bar)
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
                await self._emit_heartbeat()
                await self._reconcile_broker_fills()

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
        return frozenset(self._applied_fill_ids)

    def mark_fills_applied(self, fill_ids: Iterable[str]) -> None:
        """Record that the book holds these fills, as a book rebuilt from them or an earlier chain's set says.

        Call it where the book is built, before the chain starts; a refresh applies every recorded fill not marked.
        """
        self._applied_fill_ids.update(fill_ids)

    async def _reconcile_broker_fills(self) -> None:
        """Record the broker's new fills, then apply to the book every recorded fill it has not applied yet.

        A cancel may cut this step short after a deal was recorded and before it was applied, and a step may fail
        there; the next refresh applies what the records hold and the book lacks, and no fill is applied twice.
        """
        if self._order_gateway is None or self._session_id is None:
            return
        await self._order_persister.reconcile_fills(self._session_id, self._order_gateway)
        for application in await self._load_broker_fill_applications():
            self._apply_broker_fill_application(application)
            if application.fill_record.broker_fill_id is not None:
                self._applied_fill_ids.add(application.fill_record.broker_fill_id)

    async def _load_broker_fill_applications(self) -> list[BrokerFillApplication]:
        orders = await self._order_persister.get_orders_by_session(self.session_id)
        fills = await self._order_persister.get_fills_by_session(self.session_id)
        orders_by_id = {order.order_id: order for order in orders}
        cumulative_filled_quantities: dict[UUID, float] = {}
        for fill in fills:
            cumulative_filled_quantities[fill.order_id] = cumulative_filled_quantities.get(fill.order_id, 0.0) + abs(
                fill.quantity
            )
        applications: list[BrokerFillApplication] = []
        for fill in fills:
            broker_fill_id = fill.broker_fill_id
            if broker_fill_id is None or broker_fill_id in self._applied_fill_ids:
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
                    fill_result=self._fill_result_from_record(fill, order),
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
            stop_loss=record.stop_loss,
            strategy_version=str(record.strategy_version_id),
            tag=record.tag,
            chain_id=record.chain_id,
            metadata={
                "client_order_id": record.client_order_id,
                "broker_order_id": record.broker_order_id,
            },
        )

    def _fill_result_from_record(self, fill_record: FillRecord, order_record: OrderRecord) -> FillResult:
        """Convert a persisted fill row to the portfolio fill DTO."""
        return FillResult(
            fill_price=fill_record.fill_price,
            quantity=abs(fill_record.quantity),
            direction=order_record.direction,
            commission=fill_record.commission,
            spread_cost_bps=0.0,
            slippage_cost_bps=fill_record.slippage_bps,
            timestamp=fill_record.filled_at or fill_record.timestamp,
            order_id=str(fill_record.order_id),
        )

    def _apply_broker_fill_application(self, application: BrokerFillApplication) -> None:
        """Apply one broker fill to portfolio state and working-order state."""
        self._portfolio.process_fill(application.fill_result, application.intent)
        order_id = str(application.order_record.order_id)
        status = application.order_record.status.upper()
        if status in _TERMINAL_ORDER_STATUSES:
            self._portfolio.remove_working_order(order_id)
            return
        self._portfolio.record_submission(
            application.intent,
            OrderResult(
                order_id=order_id,
                client_order_id=application.order_record.client_order_id,
                symbol=application.order_record.symbol,
                direction=application.order_record.direction,
                quantity=application.order_record.quantity,
                filled_quantity=application.cumulative_filled_quantity,
                status=status,
                fill_price=application.fill_record.fill_price,
                commission=application.fill_record.commission,
                timestamp=application.fill_record.filled_at or application.fill_record.timestamp,
                broker_order_id=application.order_record.broker_order_id,
            ),
        )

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
        snapshot = self._portfolio.snapshot(
            strategy_version=self._strategy_version,
            chain_id=self.chain_id,
            consume_intent_buffer=False,
        )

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
        pending: list[OrderIntent] = []
        try:
            for intent in intents:
                stamped = stamp_execution_lineage(
                    intent, strategy_version=self._strategy_version, chain_id=self.chain_id
                )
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
        client_order_id = self._next_client_order_id()
        order_type = intent.order_type.upper()
        if self._mode == "paper" and order_type == "MARKET":
            if not isinstance(self._order_adapter, PaperOrderAdapter):
                raise TypeError("Paper execution requires a PaperOrderAdapter")
            result = await self._order_adapter.submit_order_on_bar(
                intent.symbol, intent.direction, quantity, bar, client_order_id=client_order_id
            )
            if result.status != "FILLED" or result.fill_price is None or result.filled_quantity != quantity:
                raise RuntimeError("Incomplete paper market fill")
        else:
            if self._mode == "paper" and self._current_bar_context is not None:
                self._current_bar_context.set_bar(bar)
            result = await self._order_adapter.submit_order(
                symbol=intent.symbol,
                direction=intent.direction,
                quantity=quantity,
                order_type=order_type,
                price=intent.limit_price if order_type == "LIMIT" else None,
                client_order_id=client_order_id,
            )
        if result.status.upper() == "REJECTED":
            self._record_outcome(
                IntentOutcome(
                    intent_id=intent.intent_id,
                    symbol=intent.symbol,
                    direction=intent.direction,
                    quantity=quantity,
                    disposition="BROKER_REJECTED",
                    reason=result.error_message or "",
                )
            )
            return

        order_id = await self._order_persister.persist_order(intent, result, self.session_id)
        persisted_result = self._with_persisted_order_id(result, order_id)
        if self._mode == "paper" and persisted_result.status.upper() == "FILLED":
            # A shared adapter can apply other costs than this chain's validated run binds, so the adapter names them.
            costs = cast("PaperOrderAdapter", self._order_adapter).fill_sim_config
            await self._apply_paper_fill(order_id, persisted_result, intent, bar, costs)
        self._portfolio.record_submission(intent, persisted_result)
        self._record_outcome(self._intent_outcome(intent, persisted_result, risk_decision, risk_reason))
        if self._mode == "live":
            await self._reconcile_broker_fills()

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
        async with self._status_lock:
            if self.status != "RUNNING" or self._session_id is None:
                return
            self.status, self._pause_unstored = "PAUSED", True
            reason = "paper_execution_failed" if isinstance(error, _PaperExecutionError) else "max_consecutive_failures"
            self._discard_paper_work(reason)
            try:
                await self._session_repository.update_session_status(self._session_id, "PAUSED")
            except Exception as write_error:
                # The chain stays paused, and the next pause, stop or resume of the session stores its status. The
                # warning is logged here as well, since a runtime alert callback may drop the alert.
                failure = {
                    "event": "chain_pause_failed",
                    "reason": reason,
                    "chain_id": self.chain_id,
                    "session_id": str(self._session_id),
                    "symbol": self.symbol,
                    "mode": self._mode,
                    "error_type": type(write_error).__name__,
                    "error_message": str(write_error),
                }
                logger.warning(
                    "live_chain_pause_failed", **{key: value for key, value in failure.items() if key != "event"}
                )
                self._emit_runtime_alert(failure)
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


def _model_config(chain_config: dict[str, Any]) -> dict[str, Any]:
    value = chain_config.get("model_config")
    if isinstance(value, dict):
        return dict(value)
    return dict(chain_config)


def _model_window_size(chain_config: dict[str, Any]) -> int:
    value = _model_config(chain_config).get("window_size", 1)
    return int(value)
