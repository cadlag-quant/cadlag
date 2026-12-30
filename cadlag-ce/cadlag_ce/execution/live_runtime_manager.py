# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Application-state manager for CE live and paper runtime sessions."""

from __future__ import annotations

import asyncio
import json
import re
from collections import defaultdict, deque
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from math import fsum, isclose
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

import structlog

from cadlag_ce.core.broker_types import (
    account_id_of,
    account_kind_text,
    account_refusal,
    declaration_refusal,
    instrument_refusal,
    lists_symbol,
    reported_kind,
    undeclared_real_money,
)
from cadlag_ce.core.domain import (
    FillRecord,
    OrderIntent,
    OrderRecord,
    deployment_mode,
    interval_to_timeframe_minutes,
)
from cadlag_ce.core.exceptions import (
    BrokerError,
    ConflictError,
    InvalidBindingError,
    InvalidRequestError,
    InvalidStateError,
    ProFeatureRequiredError,
)
from cadlag_ce.core.order_comment import matches_client_order_id
from cadlag_ce.core.order_fsm import IN_DOUBT_STATES, WORKING_STATES, OrderStatus
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.adapters.broker_order_adapter import (
    AccountDeclarationError,
    BrokerOrderAdapter,
    order_status_from_broker,
)
from cadlag_ce.execution.adapters.paper_order_adapter import CurrentBarContext
from cadlag_ce.execution.deployment_binding import (
    adopt_session_parameters,
    moved_parameter_record,
    params_update_pending,
    resume_move_warning,
    session_parameter_warnings,
    stored_parameter_record,
)
from cadlag_ce.execution.live_chain import BookRepairs, LiveChain, fill_result_from_record
from cadlag_ce.execution.live_deployment_repository import error_reason
from cadlag_ce.execution.live_order_persister import SaveNotConfirmedError
from cadlag_ce.execution.live_reconciliation import (
    ROUND_INTERVAL_SECONDS,
    DriftMemory,
    RoundSession,
    check_positions_for_resume,
    plain_amount,
    refuse_resume_beside_trading,
    run_round,
    session_activity,
    unresolved_reason,
)
from cadlag_ce.execution.order_identity import build_client_order_id, parse_client_order_id
from cadlag_ce.execution.order_resolution import (
    CANNOT_ASK_ERRORS,
    OrderCheck,
    final_status_at_recovery,
    order_events,
    unresolved_once,
    until_wait,
)
from cadlag_ce.execution.portfolio_book import PortfolioBook
from cadlag_ce.execution.recovery_account import RecoveryAccount
from cadlag_ce.execution.risk_engine import RiskEngine
from cadlag_ce.execution.session_close_out import (
    CloseOutContext,
    CloseOutResult,
    CloseOutScope,
    DroppedOrderNotSavedError,
    close_out_session,
    confirm_close_outs,
    save_not_confirmed,
)
from cadlag_ce.execution.strategy_config import adapter_strategy_config
from cadlag_ce.registry.validation_registry import RegisterTradingReportRequest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterable, Iterator, Mapping, Sequence
    from concurrent.futures import Executor

    from cadlag_ce.core.broker_types import BrokerOrder, BrokerPosition
    from cadlag_ce.core.domain import PositionSnapshot
    from cadlag_ce.core.extensions import ExtensionRegistry
    from cadlag_ce.core.protocols import OrderGateway
    from cadlag_ce.data.data_service import DataService
    from cadlag_ce.data.gateway_registry import GatewayRegistry
    from cadlag_ce.execution.deployment_binding import (
        DeploymentBindingResolver,
        ResolvedChainBootstrap,
        ResolvedChainContext,
    )
    from cadlag_ce.execution.deployment_entitlement import DeploymentEntitlementService
    from cadlag_ce.execution.live_deployment_repository import LiveDeploymentRepository
    from cadlag_ce.execution.live_order_persister import LiveOrderPersister
    from cadlag_ce.execution.live_reconciliation import ActivitySample, PauseOutcome, WorkKind
    from cadlag_ce.execution.order_resolution import Resolution
    from cadlag_ce.registry.registry import Registry

__all__ = [
    "LiveRuntimeManager",
    "apply_persisted_orders",
    "broker_account_record",
    "chains_without",
    "check_book_exposure",
    "deployment_chain_ids",
    "deployment_symbols",
    "map_broker_open_orders",
    "next_chain_id",
    "open_order_symbols",
    "read_final_status_at_recovery",
    "report_open_orders",
    "resolve_rows_in_doubt",
    "symbols_in_doubt",
    "unresolved_at_restart",
]

logger = structlog.get_logger(__name__)

_DEFAULT_STALENESS_MULTIPLIER = 3.0
_SESSION_PAGE = 100
_CHAIN_NUMBER = re.compile(r"chain-(\d+)")
_REHYDRATION_QUANTITY_TOLERANCE = 1e-8
_ACCOUNT_KEYS = ("broker_account_id", "broker_account_currency", "broker_account_environment")

NO_SESSION_TO_RECOVER = "no session to recover: none is STARTING, RUNNING or PAUSED"
NO_RECORDED_SESSION = "no session to recover: none has a parameter record"
NO_PARAMETER_RECORD = "no_parameter_record: the session's start never published"


@dataclass
class _ChainResources:
    portfolio: PortfolioBook
    risk_engine: RiskEngine
    context: ResolvedChainContext
    current_bar_context: CurrentBarContext | None


class LiveRuntimeManager:
    """Coordinate CE single-chain live and paper deployments."""

    def __init__(
        self,
        registry: Registry,
        data_service: DataService,
        gateway_registry: GatewayRegistry,
        repository: LiveDeploymentRepository,
        binding_resolver: DeploymentBindingResolver,
        order_persister: LiveOrderPersister,
        inference_pool: Executor,
        default_broker: str | None = None,
        deployment_entitlement: DeploymentEntitlementService | None = None,
        extension_registry: ExtensionRegistry | None = None,
    ) -> None:
        self._registry = registry
        self._data_service = data_service
        self._gateway_registry = gateway_registry
        self._repository = repository
        self._binding_resolver = binding_resolver
        self._order_persister = order_persister
        self._inference_pool = inference_pool
        self._default_broker = default_broker
        self._deployment_entitlement = deployment_entitlement
        self._extension_registry = extension_registry

        self._chains: dict[UUID, LiveChain] = {}
        self._deployment_sessions: dict[UUID, set[UUID]] = {}
        self._pro_deployments: dict[UUID, Any] = {}
        self._pro_session_deployments: dict[UUID, UUID] = {}
        self._resources_by_session: dict[UUID, _ChainResources] = {}
        self._resources_by_chain_object: dict[int, _ChainResources] = {}
        self._order_cache_by_session: dict[UUID, list[OrderRecord]] = {}
        self._fill_cache_by_session: dict[UUID, list[FillRecord]] = {}
        self._runtime_alerts: deque[dict[str, Any]] = deque(maxlen=256)
        # One lock per session serializes every change to its chain; locks live until the runtime state is cleared.
        self._session_locks: dict[UUID, asyncio.Lock] = {}
        # One lock per deployment serializes its chain list changes. It is always taken after the session locks.
        self._deployment_locks: dict[UUID, asyncio.Lock] = {}
        # True from the start of a shutdown, whose detach takes no lock, until it ends.
        self._shutdown_started = False

        self._watchdog_task: asyncio.Task[None] | None = None
        self._watchdog_running = False
        self._watchdog_interval_seconds = 1.0
        self._max_stale_checks = 3
        self._reconciliation_task: asyncio.Task[None] | None = None
        self._round_interval_seconds = ROUND_INTERVAL_SECONDS
        self._drift = DriftMemory()
        self._account_changes = DriftMemory()
        # The pauses for orders that were found to be unresolved outside a round's own steps.
        self._late_pauses: set[asyncio.Task[None]] = set()
        self._rehydration_quantity_tolerance = _REHYDRATION_QUANTITY_TOLERANCE

    @property
    def runtime_alerts(self) -> list[dict[str, Any]]:
        """Return recorded local runtime alerts."""
        return list(self._runtime_alerts)

    async def create_deployment(self, schema: Any) -> UUID:
        """Reserve the deployment and all its sessions before starting the chains."""
        deployment_config = _deployment_config(schema, default_broker=self._default_broker)
        chain_configs = _chain_configs(deployment_config)
        provider = self._live_deployment_provider(deployment_config) if len(chain_configs) > 1 else None
        if deployment_config["mode"] == "live":
            symbols: list[str] = []
            for chain_config in chain_configs:
                symbol, order_gateway = await self._binding_resolver.resolve_live_overlap_preflight(
                    deployment_config,
                    chain_config,
                    self._gateway_registry,
                )
                symbols.append(symbol)
            # The shared starting cash is the first chain's.
            starting_cash = await self._binding_resolver.resolve_starting_cash(deployment_config, chain_configs[0])
            await self._check_live_account(deployment_config, symbols, order_gateway, starting_cash)

        reserved_sessions: dict[str, UUID] = {}
        async with self._repository.pool.acquire() as conn, conn.transaction():
            if self._deployment_entitlement is not None:
                await self._deployment_entitlement.reserve_chain_capacity(
                    conn,
                    requested_delta=len(chain_configs),
                    capability_keys=_deployment_capability_keys(deployment_config),
                )
            deployment_id = await self._repository.create_deployment(
                mode=deployment_config["mode"],
                broker=deployment_config["broker"],
                status="STARTING",
                config_json=deployment_config,
                conn=conn,
            )
            for index, chain_config in enumerate(chain_configs, start=1):
                chain_id = _effective_chain_id(chain_config, index)
                reserved_sessions[chain_id] = await self._repository.reserve_session(
                    deployment_id,
                    chain_id,
                    UUID(str(chain_config["strategy_version_id"])),
                    deployment_config["broker"],
                    chain_config.get("symbol"),
                    conn=conn,
                )

        try:
            if provider is None:
                (session_id,) = reserved_sessions.values()
                return await self._start_deployment(deployment_id, session_id)
            live_deployment = self._instantiate_live_deployment(
                provider,
                {**deployment_config, "deployment_id": str(deployment_id), "reserved_sessions": reserved_sessions},
            )
            started_deployment_id = await live_deployment.start_session()
        except AccountDeclarationError as exc:
            # The broker changed account between the check above and the connect: the same refusal, found later.
            await self._repository.fail_create(deployment_id, error_reason(exc))
            raise InvalidRequestError(str(exc)) from exc
        except BaseException as exc:
            await self._repository.fail_create(deployment_id, error_reason(exc))
            raise
        self._register_pro_deployment(deployment_id, live_deployment)
        return UUID(str(started_deployment_id))

    async def _start_deployment(self, deployment_id: UUID, reserved_session_id: UUID | None = None) -> UUID:
        deployment_row = await self._repository.get_deployment(deployment_id)
        if deployment_row is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        await self._revalidate_deployment_entitlement(deployment_row)
        chain = await self._build_chain(deployment_row)
        try:
            session_id = await chain.start(defer_activation=True, reserved_session_id=reserved_session_id)
            await self._persist_live_session_account_identity(session_id, chain)
            context = self._resources_by_chain_object[id(chain)].context
            mode = _deployment_config(deployment_row.get("config_json") or deployment_row)["mode"]
            async with self._binding_resolver.publication([context], mode) as conn:
                # The record and its event commit or roll back with the promotions and the status change.
                await adopt_session_parameters(
                    conn,
                    repository=self._repository,
                    audit=self._registry.audit,
                    context=context,
                    session_id=session_id,
                    deployment_id=deployment_id,
                    mode=mode,
                )
                await self._repository.update_deployment_status(deployment_id, "RUNNING", conn=conn)
        except BaseException as exc:
            await self._cancel_unactivated_chain(chain, reason=error_reason(exc))
            raise
        self._activate_chain(deployment_id, session_id, chain)
        chain.activate()
        self._ensure_watchdog_started()
        return deployment_id

    async def _build_chain(
        self,
        deployment_row: dict[str, Any],
        session_row: dict[str, Any] | None = None,
        account_record: Mapping[str, str] | None = None,
    ) -> LiveChain:
        """Build the chain of a start, or of a recovered session when its row is given.

        ``account_record`` is the broker account that recovery compared with the session's. A start reads the account.
        """
        deployment_config = _deployment_config(deployment_row.get("config_json") or deployment_row)
        chain_configs = _chain_configs(deployment_config)
        if len(chain_configs) != 1:
            raise ValueError("CE live runtime supports exactly one chain")
        chain_config = dict(chain_configs[0])
        if session_row is not None:
            session_config = session_row.get("config_json")
            if isinstance(session_config, dict):
                chain_config.update(session_config)
            chain_config["session_id"] = str(session_row["id"])
            if session_row.get("started_at") is not None:
                chain_config["started_at"] = session_row["started_at"]

        # A start confirms its parameters; a recovery, which has a session row, trades the values its record holds.
        bootstrap = await self._binding_resolver.resolve_chain_bootstrap(
            deployment_config,
            chain_config,
            self._gateway_registry,
            confirm_parameters=session_row is None,
            parameter_record=stored_parameter_record(session_row) if session_row is not None else None,
        )
        portfolio = PortfolioBook(
            str(session_row["id"]) if session_row is not None else f"deployment:{deployment_row['id']}",
            bootstrap.initial_cash,
        )
        risk_engine = RiskEngine(bootstrap.risk_profile, bootstrap.initial_cash)
        current_bar_context = self._create_current_bar_context(deployment_config["mode"])
        order_adapter = self._binding_resolver.compose_order_adapter(
            bootstrap,
            deployment_config,
            portfolio,
            current_bar_context,
        )
        context = self._binding_resolver.build_chain_context(bootstrap, order_adapter)
        if session_row is None:
            runtime_metadata = await self._runtime_metadata_for_chain(chain_config, context)
        else:
            # A later read could name another account than the one that was compared.
            recorded = dict(chain_config.get("runtime_metadata") or {})
            runtime_metadata = {**recorded, **_missing_account_keys(recorded, account_record or {})}
        runtime_config = self._runtime_chain_config(
            deployment_row=deployment_row,
            deployment_config=deployment_config,
            chain_config=chain_config,
            context=context,
            runtime_metadata=runtime_metadata,
        )
        chain = self._new_chain(runtime_config, context, portfolio, risk_engine, current_bar_context)
        resources = _ChainResources(
            portfolio=portfolio,
            risk_engine=risk_engine,
            context=context,
            current_bar_context=current_bar_context,
        )
        self._resources_by_chain_object[id(chain)] = resources
        if session_row is not None:
            self._resources_by_session[UUID(str(session_row["id"]))] = resources
        return chain

    def _new_chain(
        self,
        runtime_config: dict[str, Any],
        context: ResolvedChainContext,
        portfolio: PortfolioBook,
        risk_engine: RiskEngine,
        current_bar_context: CurrentBarContext | None,
        book_repairs: BookRepairs | None = None,
    ) -> LiveChain:
        """Construct a chain on the given book, risk engine and current-bar context."""
        return LiveChain(
            chain_id=str(runtime_config["chain_id"]),
            chain_config=runtime_config,
            runtime=context.runtime,
            adapter=context.strategy_adapter,
            bar_source=context.bar_source,
            feature_store=context.feature_store,
            input_shaper=context.input_shaper,
            rule_engine=context.rule_engine,
            model_version_id=context.model_version_id,
            portfolio=portfolio,
            risk_engine=risk_engine,
            order_adapter=context.order_adapter,
            order_gateway=context.order_gateway,
            session_repository=self._repository,
            order_persister=self._order_persister,
            inference_pool=self._inference_pool,
            current_bar_context=current_bar_context,
            runtime_alert_callback=self._record_chain_alert,
            broker_timeout=context.broker_timeout,
            book_repairs=book_repairs,
        )

    def _session_lock(self, session_id: UUID) -> asyncio.Lock:
        """Return the lock that serializes every change to one session's chain, creating it on first use."""
        lock = self._session_locks.get(session_id)
        if lock is None:
            lock = self._session_locks[session_id] = asyncio.Lock()
        return lock

    def _deployment_lock(self, deployment_id: UUID) -> asyncio.Lock:
        """Return the lock that serializes the chain list changes of one deployment, creating it on first use."""
        lock = self._deployment_locks.get(deployment_id)
        if lock is None:
            lock = self._deployment_locks[deployment_id] = asyncio.Lock()
        return lock

    @asynccontextmanager
    async def _session_locks_held(self, session_ids: Iterable[UUID]) -> AsyncIterator[None]:
        """Hold the locks of several sessions, taken in session-ID order so that no two callers wait on each other."""
        async with AsyncExitStack() as stack:
            for session_id in sorted(set(session_ids)):
                await stack.enter_async_context(self._session_lock(session_id))
            yield

    def _ensure_shared_accounting(self, bootstrap: ResolvedChainBootstrap) -> None:
        """Validate that bootstrap carries the cash and risk inputs for shared accounting."""
        if bootstrap.risk_profile is None:
            raise ValueError("risk_profile is required")
        if bootstrap.initial_cash <= 0.0:
            raise ValueError("initial_cash must be positive")

    async def _check_live_account(
        self,
        deployment_config: dict[str, Any],
        symbols: Sequence[str],
        order_gateway: OrderGateway,
        starting_cash: float | None,
        *,
        deployment_id: UUID | None = None,
        deployment_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> dict[str, str]:
        """Refuse a live start or an added live chain that the broker account's state rules out; return its record.

        The record is what a session stores of the account that was checked. The account is read once, before anything
        is written, and which account it is comes first: one that differs from the declared account, real money whose
        two account keys are not both set, and, for an added chain, another account than the deployment's sessions in
        ``deployment_rows`` recorded. Then, in this order: an account whose position model is not netting, a symbol
        its broker lists no bars for, a symbol whose profit model is not linear, a symbol the broker quotes in
        another currency than the account's, another deployment's active session on a symbol and the account, a
        position on a symbol that the deployment's own sessions do not own, and starting cash above the account's
        free margin. ``deployment_id`` is the deployment an added chain joins, whose own sessions never count against
        it and are the owners of its positions; a start passes none, so any position refuses. ``starting_cash`` is
        ``None`` for an added chain, which brings none. A position or session refusal raises ``ConflictError``, as do
        another account than the sessions' and an owner session with a change of which it is not known whether it was
        saved. Every other refusal raises ``InvalidRequestError``.
        """
        account = await order_gateway.get_account()
        account_id = account_id_of(account)
        self._refuse_wrong_account(account, account_id, deployment_config, deployment_rows or ())
        broker = str(deployment_config.get("broker") or self._default_broker or "")
        unique_symbols = list(dict.fromkeys(symbols))
        if unique_symbols and not (broker and all(unique_symbols)):
            raise RuntimeError("live account check requires broker and symbol")

        refusal = account_refusal(account)
        if refusal is not None:
            raise InvalidRequestError(f"broker account {account_id!r} {refusal}")
        await self._check_instruments(account, broker, unique_symbols)
        owners: dict[str, list[dict[str, Any]]] = {}
        for symbol in unique_symbols:
            owners[symbol] = []
            for session in await self._repository.get_active_live_sessions_by_broker_symbol(broker, symbol):
                recorded_account_id = session.get("broker_account_id")
                if deployment_id is not None and str(session.get("deployment_id")) == str(deployment_id):
                    if recorded_account_id and str(recorded_account_id) == account_id:
                        owners[symbol].append(session)
                    continue
                if recorded_account_id and str(recorded_account_id) != account_id:
                    continue
                recorded = "" if recorded_account_id else " (the other session has not recorded its account yet)"
                raise ConflictError(
                    f"another live deployment has an active session on broker={broker!r}, symbol={symbol!r}, "
                    f"account={account_id!r}{recorded}"
                )

        positions = await order_gateway.get_positions()
        for symbol, symbol_owners in owners.items():
            held = sum(_signed_quantity(position) for position in positions if position.symbol == symbol)
            try:
                owned = await self._owned_net(symbol_owners, symbol, order_gateway)
            except SaveNotConfirmedError as exc:
                # Only an added chain has owners. What they own is not known, so nothing is decided on it.
                raise ConflictError(f"cannot add a live chain on symbol={symbol!r}: {exc}. Try again.") from exc
            # The account may hold less than the sessions own (a position reduced outside the platform); that is no
            # position that no session owns, so only a net beyond the owned one, in the account's direction, refuses.
            beyond = (held - owned) if held > 0 else (owned - held)
            if abs(held) > self._rehydration_quantity_tolerance and beyond > self._rehydration_quantity_tolerance:
                raise ConflictError(
                    f"the broker account holds a net {plain_amount(held)} on symbol={symbol!r} and the deployment's "
                    f"sessions own {plain_amount(owned)}"
                )

        if starting_cash is not None:
            margin_free = _attr_or_item(account, "margin_free")
            if margin_free is None:
                raise RuntimeError("broker account free margin is required for live account checks")
            if starting_cash > float(margin_free):
                raise InvalidRequestError(
                    f"starting cash {plain_amount(starting_cash)} exceeds the broker account's free margin "
                    f"{plain_amount(float(margin_free))}"
                )
        return broker_account_record(account)


    def _refuse_wrong_account(
        self,
        account: Any,
        account_id: str,
        deployment_config: dict[str, Any],
        deployment_rows: Sequence[Mapping[str, Any]],
    ) -> None:
        """Refuse an account that is not the declared one, undeclared real money, or not the deployment's own account.

        A session that is ``STOPPED``, recorded no account or has no parameter record does not count: the first trades
        no more, and the others never traded.
        """
        declaration = self._binding_resolver.account_declaration(deployment_config)
        refusal = declaration_refusal(account, declaration)
        if refusal is not None:
            raise InvalidRequestError(refusal)
        if undeclared_real_money(account, declaration):
            raise InvalidRequestError(
                f"broker account {account_id!r} counts as real money (the broker reports its kind as "
                f"{account_kind_text(account)}); to trade it, set both account_environment and expected_account_id in "
                "the broker's section of platform.yaml, and restart"
            )
        for row in deployment_rows:
            recorded = _recorded_account_id(row)
            if str(row.get("status")) == "STOPPED" or recorded is None or stored_parameter_record(row) is None:
                continue
            if recorded != account_id:
                raise ConflictError(
                    f"cannot add a live chain: the broker is on account {account_id!r}, and session {row['id']} of the "
                    f"deployment recorded account {recorded!r}; bring the broker back to that account, or start a new "
                    "deployment"
                )

    async def _check_instruments(self, account: Any, broker: str, symbols: Sequence[str]) -> None:
        """Refuse a symbol its broker lists no bars for, one whose profit is not linear, or one quoted in another currency.

        Each symbol is asked of the broker's listing first: only a listing that succeeds and holds no instrument of
        the symbol refuses, and any broker error says only that the broker cannot be asked. The profit refusal comes
        next and the currency refusal, which names both currencies, after it. The currencies are compared trimmed
        and in capitals. Nothing is asked, compared or refused for a broker with no data gateway, nor compared for
        an instrument the broker cannot describe, which the checks that follow refuse in their own terms; and no
        currency is compared when one is unknown.
        """
        account_currency = _currency_code(_attr_or_item(account, "currency"))
        try:
            data_gateway = self._gateway_registry.get_data(broker)
        except KeyError:
            return
        for symbol in symbols:

            if await lists_symbol(data_gateway, symbol) is False:
                raise InvalidRequestError(
                    f"live deployment refused: broker {broker!r} lists no symbol {symbol!r}, so it cannot give the "
                    "strategy's bars; start on a broker that lists the symbol"
                )
            try:
                instrument = await data_gateway.get_instrument(symbol)
            except BrokerError:
                continue
            refusal = instrument_refusal(instrument)
            if refusal is not None:
                raise InvalidRequestError(f"symbol {symbol!r} {refusal}")
            quote_currency = _currency_code(instrument.currency)
            if account_currency and quote_currency and quote_currency != account_currency:
                raise InvalidRequestError(
                    f"symbol {symbol!r} is quoted in {quote_currency} but the broker account's currency is "
                    f"{account_currency}; a live deployment needs a symbol quoted in the account's currency"
                )

    async def _owned_net(self, owners: list[dict[str, Any]], symbol: str, gateway: OrderGateway) -> float:
        """Return the net quantity on a symbol that the owner sessions hold, from their records, deals recorded first."""
        held = _OtherSessions()
        for owner in {str(row["id"]): row for row in owners}.values():
            owner_id = UUID(str(owner["id"]))
            # The caller holds the lock of the deployment that owns them, so none of its close-outs runs meanwhile.
            await self._order_persister.reconcile_fills(owner_id, gateway)
            held.add(
                await self._order_persister.get_orders_by_session(owner_id),
                await self._order_persister.get_fills_by_session(owner_id),
            )
        return held.net(symbol)

    async def _resolve_broker_account_id(self, order_gateway: OrderGateway) -> str:
        return account_id_of(await order_gateway.get_account())

    async def _resolve_broker_account_record(self, order_gateway: OrderGateway) -> dict[str, str]:
        return broker_account_record(await order_gateway.get_account())

    def _create_current_bar_context(self, mode: str) -> CurrentBarContext | None:
        if mode == "paper":
            return CurrentBarContext()
        return None

    async def _rehydrate_startup_state(
        self,
        deployment_row: dict[str, Any],
        active_sessions: list[dict[str, Any]],
        account: RecoveryAccount | None = None,
    ) -> None:
        """Recover the sessions of a CE deployment on the broker account that was verified; a paper one has none."""
        deployment_id = UUID(str(deployment_row["id"]))
        reactivated_count = 0
        own_symbols: set[str] | None = None
        for session_row in active_sessions:
            session_id = UUID(str(session_row["id"]))
            chain = await self._build_chain(
                deployment_row, session_row, account.record if account is not None else None
            )
            try:
                resources = self._resources_by_session[session_id]
                context = resources.context
                broker_open_orders: list[BrokerOrder] = []
                broker_positions: list[BrokerPosition] = []
                unresolved: set[UUID] = set()
                if context.order_gateway is not None:
                    if account is None:
                        raise RuntimeError("a live session is recovered only on a verified broker account")
                    gateway = account.reads(context.order_gateway)
                    unresolved = await resolve_rows_in_doubt(
                        self._order_persister,
                        gateway,
                        session_id,
                        context.broker_timeout,
                        self._record_chain_alert,
                    )
                    if not unresolved:
                        await self._order_persister.reconcile_fills(session_id, gateway)
                    if own_symbols is None:
                        own_symbols = await deployment_symbols(
                            self._repository,
                            deployment_id,
                            _chain_configs(_deployment_config(deployment_row.get("config_json") or deployment_row)),
                        )
                    # The account may hold orders and positions on symbols the deployment does not trade. The orders that
                    # ended at the broker are settled first, so none of them is missed in its open orders.
                    broker_open_orders, ended_unresolved = await read_final_status_at_recovery(
                        self._order_persister,
                        gateway,
                        [session_id],
                        own_symbols,
                        context.broker_timeout,
                        self._record_chain_alert,
                    )
                    unresolved |= ended_unresolved.get(session_id, set())
                    # Read after it, as the records are: a deal that only that read found is in all of them.
                    broker_positions = [
                        position for position in await gateway.get_positions() if position.symbol in own_symbols
                    ]

                orders = await self._order_persister.get_orders_by_session(session_id)
                fills = await self._order_persister.get_fills_by_session(session_id)
                self._order_cache_by_session[session_id] = list(orders)
                self._fill_cache_by_session[session_id] = list(fills)
                chain.mark_fills_applied(
                    self._rebuild_portfolio_from_session(
                        session_row, orders, fills, broker_open_orders, broker_positions
                    )
                )
                if context.order_gateway is not None:
                    self._validate_rehydrated_exposure_mapping(
                        session_row, broker_positions, broker_open_orders, symbols_in_doubt(orders, unresolved)
                    )

                # An order whose outcome stays unknown keeps the session from trading; it is no failed recovery.
                start_paused = str(session_row.get("status", "")).upper() == "PAUSED" or bool(unresolved)
                pause_reason = unresolved_at_restart(orders, unresolved) if unresolved else None
                resumed_session_id = await chain.start(
                    start_paused=start_paused, defer_activation=True, pause_reason=pause_reason
                )
                if unresolved:
                    # An order can be in doubt because its save is not confirmed, and a chain added later shares this
                    # book: no view of it may be taken until that is known. The owed repair asks first.
                    chain._session_book.owe_repair()
                mode = _deployment_config(deployment_row.get("config_json") or deployment_row)["mode"]
                record = stored_parameter_record(session_row)
                # A session whose version is now validated on another run keeps its revision and values.
                moved = moved_parameter_record(record, context) if record is not None else None
                if account is not None and context.order_gateway is not None:
                    await account.check(context.order_gateway)
                async with self._binding_resolver.publication([context], mode) as conn:
                    if moved is not None:
                        # The record and its event commit or roll back with the promotions and the status change.
                        await adopt_session_parameters(
                            conn,
                            repository=self._repository,
                            audit=self._registry.audit,
                            context=context,
                            session_id=resumed_session_id,
                            deployment_id=deployment_id,
                            mode=mode,
                            record=moved,
                            previous=record,
                        )
                    await self._repository.update_deployment_status(deployment_id, "RUNNING", conn=conn)
            except BaseException as exc:
                await self._cancel_unactivated_chain(chain, session_id, reason=error_reason(exc))
                raise
            self._activate_chain(deployment_id, resumed_session_id, chain)
            chain.activate()
            if record is not None and moved is not None:
                self._record_runtime_alert(
                    "session_validated_run_moved",
                    session_id=str(resumed_session_id),
                    deployment_id=str(deployment_id),
                    strategy_version_id=str(context.strategy_version.id),
                    left_validated_bindings_id=str(record["validated_bindings_id"]),
                    validated_bindings_id=moved["validated_bindings_id"],
                )
            reactivated_count += 1
        if reactivated_count:
            await self._repository.update_deployment_status(deployment_id, "RUNNING")
            self._ensure_watchdog_started()

    def _rebuild_portfolio_from_session(
        self,
        session_row: dict[str, Any],
        orders: list[OrderRecord],
        fills: list[FillRecord],
        broker_open_orders: list[BrokerOrder],
        broker_positions: list[BrokerPosition],
    ) -> set[str]:
        """Replay a session's records into its book and return the IDs of the fills the book now holds."""
        _ = broker_positions
        session_id = UUID(str(session_row["id"]))
        resources = self._resources_by_session.get(session_id)
        if resources is None:
            raise RuntimeError(f"session resources are not initialized: {session_id}")
        live_open_by_order_id: dict[UUID, BrokerOrder] | None = None
        if resources.context.order_gateway is not None:
            live_open_by_order_id = self._live_open_orders_by_persisted_order_id(
                session_row, orders, broker_open_orders
            )
            report_open_orders(self._order_persister, orders, live_open_by_order_id)
        return apply_persisted_orders(resources.portfolio, orders, fills, live_open_by_order_id)

    def _live_open_orders_by_persisted_order_id(
        self,
        session_row: dict[str, Any],
        orders: list[OrderRecord],
        broker_open_orders: list[BrokerOrder],
    ) -> dict[UUID, BrokerOrder]:
        identity = (UUID(str(session_row["id"])), str(session_row["chain_id"]))
        return map_broker_open_orders({identity}, orders, broker_open_orders)

    def _validate_rehydrated_exposure_mapping(
        self,
        session_row: dict[str, Any],
        broker_positions: list[BrokerPosition],
        broker_open_orders: list[BrokerOrder],
        skip_symbols: Collection[str],
    ) -> None:
        session_id = UUID(str(session_row["id"]))
        chain_id = str(session_row["chain_id"])
        orders = self._order_cache_by_session.get(session_id, [])
        self._live_open_orders_by_persisted_order_id(session_row, orders, broker_open_orders)
        resources = self._resources_by_session.get(session_id)
        if resources is None:
            raise RuntimeError(f"session resources are not initialized: {session_id}")
        snapshot = resources.portfolio.snapshot(chain_id=chain_id, consume_intent_buffer=False)
        check_book_exposure(
            snapshot.positions, broker_positions, self._rehydration_quantity_tolerance, skip_symbols=skip_symbols
        )

    async def _watchdog_loop(self) -> None:
        self._watchdog_running = True
        while self._watchdog_running:
            await asyncio.sleep(self._watchdog_interval_seconds)
            await self._watchdog_tick()

    async def _watchdog_tick(self) -> None:
        # An addition can be visible in the provider before the manager publishes its session.
        chains = self._chains.copy()
        for deployment in self._pro_deployments.values():
            for chain in deployment.chains.values():
                if self._pro_deployment_for_session(chain.session_id) is deployment:
                    chains[chain.session_id] = chain

        # Sample all chains before the first pause can yield to a removal or a rebuild.
        to_pause: list[tuple[UUID, LiveChain, datetime, str]] = []
        now = datetime.utcnow()
        for session_id, chain in chains.items():
            # A chain that asks the broker about an order takes no bar meanwhile, so it is not counted as stale.
            if chain.status != "RUNNING" or chain.asking_broker:
                continue
            staleness_seconds = (now - chain.last_bar_timestamp.replace(tzinfo=None)).total_seconds()
            threshold_seconds = _staleness_threshold_seconds(chain)
            if staleness_seconds <= threshold_seconds:
                chain.consecutive_stale_checks = 0
                continue
            chain.consecutive_stale_checks += 1
            self._record_runtime_alert(
                "chain_stale",
                chain_id=chain.chain_id,
                session_id=str(session_id),
                staleness_seconds=staleness_seconds,
                threshold_seconds=threshold_seconds,
            )
            if chain.consecutive_stale_checks >= self._max_stale_checks:
                reason = f"no bar for {staleness_seconds:.0f} seconds, past the stale-bar limit of {threshold_seconds:g} seconds"
                to_pause.append((session_id, chain, chain.last_bar_timestamp, reason))

        for session_id, chain, last_bar, reason in to_pause:
            try:
                async with self._session_lock(session_id):
                    owner = self._pro_deployment_for_session(session_id)
                    current = self._chains.get(session_id) if owner is None else owner.chains.get(chain.chain_id)
                    if current is not chain or chain.status != "RUNNING" or chain.last_bar_timestamp != last_bar:
                        continue
                    if chain.asking_broker:
                        continue
                    # Marked as a user's pause is: a round does not compare the symbol of a session that is being paused.
                    with self._work_on([session_id], "lifecycle"):
                        if owner is None:
                            await chain.pause(reason)
                        else:
                            await owner.pause_session(session_id, reason)
            except Exception as exc:
                # The chain stopped trading but its status was not stored; the watchdog goes on with the others.
                self._record_runtime_alert(
                    "chain_pause_failed",
                    chain_id=chain.chain_id,
                    session_id=str(session_id),
                    reason="staleness_threshold_exceeded",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                continue
            self._record_runtime_alert(
                "chain_paused",
                chain_id=chain.chain_id,
                session_id=str(session_id),
                reason="staleness_threshold_exceeded",
            )

    # --- the 60-second round ---


    async def _reconciliation_loop(self) -> None:
        while True:
            await asyncio.sleep(self._round_interval_seconds)
            try:
                await self._reconciliation_tick()
            except Exception as exc:
                # The next round looks at everything again.
                logger.warning("live_reconciliation.tick_failed", error_type=type(exc).__name__, error_message=str(exc))

    async def _reconciliation_tick(self) -> None:
        """Run one round for each broker with live sessions, side by side, and wait for all of them."""
        # Before the sessions are listed, so work of one that joins meanwhile is seen although the session is not.
        sampled = session_activity.sample()
        by_broker = await self._round_sessions_by_broker()
        await asyncio.gather(
            *(self._run_brokers_round(broker, sessions, sampled) for broker, sessions in by_broker.items())
        )

    async def _run_brokers_round(self, broker: str, sessions: list[RoundSession], sampled: ActivitySample) -> None:
        try:
            await run_round(
                sessions,
                cast("OrderGateway", sessions[0].chain._order_gateway),
                self._order_persister,
                self._drift,
                sampled=sampled,
                pause=self._pause_for_round,
                pause_later=self._pause_later,
                alert=self._record_chain_alert,
                expected_account_id=self._binding_resolver.account_declaration(sessions[0].chain.config).account_id,
                account_changes=self._account_changes,
            )
        except Exception as exc:
            # A broker or a database that cannot be read pauses nothing, and the other brokers' rounds go on.
            logger.warning(
                "live_reconciliation.round_ended",
                broker=broker,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

    async def _round_sessions_by_broker(self) -> dict[str, list[RoundSession]]:
        """Return the live sessions that run or are paused, by broker, each with the account that its row records."""
        chains = [chain for chain in self._chains.values() if chain.config.get("mode") == "live"]
        for deployment in self._pro_deployments.values():
            for chain in deployment.chains.values():
                # An addition can be visible in the provider before the manager publishes its session.
                if (
                    chain.config.get("mode") == "live"
                    and self._pro_deployment_for_session(chain.session_id) is deployment
                ):
                    chains.append(chain)
        by_broker: dict[str, list[RoundSession]] = {}
        active: dict[UUID, bool] = {}
        for chain in chains:
            row = await self._repository.get_session(chain.session_id)
            if row is None or chain.status not in {"RUNNING", "PAUSED"}:
                continue
            deployment_id = UUID(str(row["deployment_id"]))
            if deployment_id not in active:
                deployment_row = await self._repository.get_deployment(deployment_id)
                active[deployment_id] = deployment_row is not None and deployment_row["status"] in {
                    "STARTING",
                    "RUNNING",
                }
            if active[deployment_id]:
                broker = str(chain.config["broker"])
                by_broker.setdefault(broker, []).append(
                    RoundSession(
                        session_id=chain.session_id,
                        deployment_id=deployment_id,
                        broker=broker,
                        symbol=chain.symbol,
                        chain=chain,
                        book_repairs=chain.book_repairs,
                        account_id=_recorded_account_id(row),
                    )
                )
        return by_broker

    def _forget_round_pauses(self, session_id: UUID) -> None:
        """Note that a session was resumed, stopped or removed, so another pause of a round has an alert of its own."""
        self._drift.drop(session_id)
        self._account_changes.drop(session_id)

    def _pause_later(self, session: RoundSession, order_id: UUID, reason: str) -> None:
        """Pause a session for an unresolved order in a task of its own, which holds nothing that others wait for."""
        if self._shutdown_started:
            # Nothing trades any more, and the next start asks about the order first.
            return
        task = asyncio.create_task(self._pause_for_late_order(session, order_id, reason))
        self._late_pauses.add(task)
        task.add_done_callback(self._late_pauses.discard)

    async def _pause_for_late_order(self, session: RoundSession, order_id: UUID, reason: str) -> None:
        with self._work_on([session.session_id], "lifecycle"):
            await self._pause_for_round(session, "order_unresolved", reason=reason, order_id=order_id)

    async def _pause_for_round(
        self,
        session: RoundSession,
        cause: str,
        *,
        reason: str,
        generation: int | None = None,
        order_id: UUID | None = None,
        made: Callable[[], None] | None = None,
    ) -> PauseOutcome:
        """Pause a session's present chain for a round, store ``reason``, and return whether the chain is paused now.

        A pause for a difference, which has a ``generation``, is for the chain that was compared, and is left when other
        work on the session has started since. A pause for an unresolved order is for whichever chain the session has
        now, which a resume can have brought back, for as long as the order is unresolved. ``made`` is called while the
        session's lock is still held.
        """
        async with self._session_lock(session.session_id):
            outcome = await self._pause_under_lock(session, cause, reason, generation, order_id)
            if order_id is not None:
                self._order_persister._memory.pause_settled(order_id)
            if outcome == "paused" and made is not None:
                made()
            return outcome

    async def _pause_under_lock(
        self, session: RoundSession, cause: str, reason: str, generation: int | None, order_id: UUID | None
    ) -> PauseOutcome:
        session_id = session.session_id
        chain = self._chain_of(session_id)
        if chain is None:
            return "not needed"
        if generation is not None and (
            chain is not session.chain or session_activity.generation(session_id) != generation
        ):
            return "not needed"
        if order_id is not None and not await self._is_unresolved(session_id, order_id):
            return "not needed"
        if chain.status not in {"RUNNING", "PAUSED"}:
            return "not needed"
        try:
            owner = self._pro_deployment_for_session(session_id)
            if owner is None:
                await chain.pause(reason)
            else:
                await owner.pause_session(session_id, reason)
        except Exception as exc:
            # The chain has stopped trading, and its status is not stored; its next pause stores it.
            self._record_runtime_alert(
                "chain_pause_failed",
                chain_id=chain.chain_id,
                session_id=str(session_id),
                reason=cause,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            return "failed"
        return "paused"

    async def _is_unresolved(self, session_id: UUID, order_id: UUID) -> bool:
        """Return whether an order's row still says that its outcome is not known; a row that cannot be read may."""
        try:
            orders = await self._order_persister.get_orders_by_session(session_id)
        except Exception:
            # No later round looks at an unresolved order, so a pause that is not made now is never made.
            return True
        return any(order.order_id == order_id and order.status == OrderStatus.UNRESOLVED for order in orders)

    def _chain_of(self, session_id: UUID) -> LiveChain | None:
        """Return the chain that runs a session now, of its own or of a multi-chain deployment."""
        owner = self._pro_deployment_for_session(session_id)
        if owner is None:
            return self._chains.get(session_id)
        return next((chain for chain in owner.chains.values() if chain.session_id == session_id), None)

    @contextmanager
    def _work_on(self, session_ids: Iterable[UUID], kind: WorkKind) -> Iterator[None]:
        """Mark work on live sessions for as long as the block runs, for a round that compares their symbols."""
        with ExitStack() as marked:
            for session_id in session_ids:
                chain = self._chain_of(session_id)
                if chain is not None and chain.config.get("mode") == "live":
                    marked.enter_context(
                        session_activity.working(session_id, str(chain.config["broker"]), chain.symbol, kind)
                    )
            yield

    def _record_runtime_alert(self, event_type: str, **kwargs: Any) -> None:
        event = {"event": event_type, "recorded_at": datetime.utcnow().isoformat(), **kwargs}
        logger.warning(
            "live_runtime_alert",
            runtime_event=event_type,
            recorded_at=event["recorded_at"],
            **kwargs,
        )
        self._runtime_alerts.append(event)

    async def _generate_paper_report(
        self,
        session_id: UUID,
        chain: LiveChain,
        stopped_at: datetime | None = None,
    ) -> None:
        min_duration = float(chain.config.get("min_paper_duration_seconds", 0.0))
        started_at = await self._session_started_at(session_id)
        effective_stopped_at = stopped_at or datetime.utcnow()
        duration_seconds = max((effective_stopped_at - started_at).total_seconds(), 0.0)
        if duration_seconds < min_duration:
            return
        validation = getattr(self._registry, "validation", None)
        if validation is None:
            return
        resources = self._resources_by_session.get(session_id)
        if resources is None:
            return
        metrics = resources.portfolio.compute_metrics()
        initial_cash = float(chain.config.get("initial_cash", 0.0) or 0.0)
        total_return = None
        if initial_cash > 0.0 and metrics.get("total_pnl") is not None:
            total_return = float(metrics["total_pnl"]) / initial_cash
        await validation.register_report(
            RegisterTradingReportRequest(
                model_version_id=str(chain.model_version_id) if chain.model_version_id is not None else None,
                report_type="PAPER",
                report_subtype="PAPER_LIVE",
                strategy_version_id=str(chain.config["strategy_version_id"]),
                session_id=str(session_id),
                duration_seconds=duration_seconds,
                sharpe_ratio=_float_or_none(metrics.get("sharpe_ratio")),
                max_drawdown=_float_or_none(metrics.get("max_drawdown")),
                win_rate=_float_or_none(metrics.get("win_rate")),
                profit_factor=_float_or_none(metrics.get("profit_factor")),
                total_trades=_int_or_none(metrics.get("total_trades")),
                total_return=total_return,
                pass_fail="PENDING",
            )
        )

    async def _session_started_at(self, session_id: UUID) -> datetime:
        session_row = await self._repository.get_session(session_id)
        if session_row is not None:
            started_at = _coerce_datetime(session_row.get("started_at"))
            if started_at is not None:
                return started_at
        return datetime.utcnow()

    async def get_deployment(self, deployment_id: UUID) -> dict[str, Any]:
        row = await self._repository.get_deployment(deployment_id)
        if row is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        return await self._deployment_response(row)

    async def list_deployments(
        self,
        status: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = await self._repository.list_deployments(status=status, mode=mode, limit=limit, offset=offset)
        reads = _new_reads()
        return [await self._deployment_response(row, reads) for row in rows]

    async def get_session(self, session_id: UUID) -> dict[str, Any]:
        row = await self._repository.get_session(session_id)
        if row is None:
            raise KeyError(f"session not found: {session_id}")
        return await self._session_response(row, _new_reads())

    async def list_sessions(
        self,
        deployment_id: UUID | None = None,
        status: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        rows = await self._repository.list_sessions(
            deployment_id=deployment_id,
            status=status,
            mode=mode,
            limit=limit,
            offset=offset,
        )
        reads = _new_reads()
        return [await self._session_response(row, reads) for row in rows]

    async def get_deployment_for_session(self, session_id: UUID) -> dict[str, Any]:
        session = await self.get_session(session_id)
        return await self.get_deployment(UUID(str(session["deployment_id"])))

    async def get_session_positions(self, session_id: UUID) -> list[Any]:
        pro_deployment = self._pro_deployment_for_session(session_id)
        if pro_deployment is not None:
            result = pro_deployment.get_session_positions(session_id)
            if hasattr(result, "__await__"):
                result = await result
            return cast("list[Any]", result)
        resources = self._resources_by_session[session_id]
        chain = self._chains[session_id]
        return resources.portfolio.get_positions(
            strategy_version=str(chain.config["strategy_version_id"]),
            chain_id=chain.chain_id,
        )

    async def get_session_metrics(self, session_id: UUID) -> dict[str, Any]:
        pro_deployment = self._pro_deployment_for_session(session_id)
        if pro_deployment is not None:
            result = pro_deployment.chain_metrics(session_id)
            if hasattr(result, "__await__"):
                result = await result
            return cast("dict[str, Any]", result)
        resources = self._resources_by_session[session_id]
        chain = self._chains[session_id]
        chain_id = str(chain.chain_id)
        strategy_version = str(chain.config["strategy_version_id"])
        snapshot = resources.portfolio.snapshot(
            strategy_version=strategy_version,
            chain_id=chain_id,
            consume_intent_buffer=False,
        )
        positions = resources.portfolio.get_positions(strategy_version=strategy_version, chain_id=chain_id)
        unrealized_pnl = sum(float(position.unrealized_pnl) for position in positions)
        initial_cash = float(resources.context.initial_cash)
        total_pnl = float(snapshot.equity) - initial_cash
        return {
            "session_id": session_id,
            "chain_id": chain_id,
            "timestamp": datetime.utcnow(),
            "equity": snapshot.equity,
            "cash": snapshot.cash,
            "position_value": sum(_position_marked_value(position) for position in positions),
            "realized_pnl": total_pnl - unrealized_pnl,
            "unrealized_pnl": unrealized_pnl,
            "drawdown": _current_drawdown(float(snapshot.equity), initial_cash),
            "open_positions": len(positions),
        }

    async def get_session_orders(self, session_id: UUID) -> list[OrderRecord]:
        return await self._order_persister.get_orders_by_session(session_id)

    async def get_session_fills(self, session_id: UUID) -> list[FillRecord]:
        return await self._order_persister.get_fills_by_session(session_id)

    async def add_chain(self, deployment_id: UUID, schema: Any) -> str:
        if deployment_id in self._pro_deployments:
            async with self._deployment_lock(deployment_id):
                return await self._add_chain(deployment_id, schema)
        # An added chain that promotes a CE deployment adopts its sessions' chains, so it waits for any change to one.
        # The deployment lock is taken after the session locks, and no session lock while it is held.
        async with (
            self._session_locks_held(self._deployment_sessions.get(deployment_id, set())),
            self._deployment_lock(deployment_id),
        ):
            return await self._add_chain(deployment_id, schema)

    async def _add_chain(self, deployment_id: UUID, schema: Any) -> str:
        row = await self._repository.get_deployment(deployment_id)
        if row is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        # An addition that waited behind a stop finds the deployment stopped and is refused, as one sent after it.
        if str(row.get("status")) != "RUNNING":
            raise InvalidStateError(
                f"deployment {deployment_id} is {row.get('status')}; only a running deployment takes a chain"
            )
        deployment_config = _deployment_config(row.get("config_json") or row, default_broker=self._default_broker)
        chain_configs = _chain_configs(deployment_config)
        if len(chain_configs) < 1:
            raise ValueError("deployment has no chain configuration")
        new_chain_config = _json_ready_dict(schema)
        new_chain_config.pop("chain_id", None)
        # The deployment's lock is held, so no session joins the deployment between this read and the addition.
        session_rows = await deployment_session_rows(self._repository, deployment_id)
        account_record: dict[str, str] | None = None
        if deployment_config["mode"] == "live":
            symbol, order_gateway = await self._binding_resolver.resolve_live_overlap_preflight(
                deployment_config, new_chain_config, self._gateway_registry
            )
            account_record = await self._check_live_account(
                deployment_config,
                [symbol],
                order_gateway,
                None,
                deployment_id=deployment_id,
                deployment_rows=session_rows,
            )
        new_chain_config["chain_id"] = next_chain_id(chain_configs, _chain_ids_of(session_rows))
        updated_config = {**deployment_config, "chains": [*chain_configs, new_chain_config]}
        live_deployment = self._pro_deployments.get(deployment_id)
        provider = self._live_deployment_provider(updated_config) if live_deployment is None else None

        capability_keys = _deployment_capability_keys(updated_config)
        chain_id: str | None = None
        try:
            async with self._repository.pool.acquire() as conn, conn.transaction():
                if self._deployment_entitlement is not None:
                    await self._deployment_entitlement.reserve_chain_capacity(
                        conn, requested_delta=1, capability_keys=capability_keys
                    )
                if live_deployment is None:
                    live_deployment = await self._promote_ce_deployment_to_pro(
                        deployment_id, deployment_config, provider
                    )
                # The new session records the account that was checked, whatever account the broker is on by then.
                chain_id = str(
                    await live_deployment._add_chain_on_account(
                        new_chain_config, account_record, conn=conn, defer_activation=True
                    )
                )
                updated_config = _deployment_config(live_deployment.config, default_broker=self._default_broker)
                await self._repository.update_deployment_config(deployment_id, updated_config, conn=conn)
        except BaseException as exc:
            if chain_id is not None and live_deployment is not None:
                with suppress(Exception):
                    await live_deployment.discard_chain(chain_id, error_reason(exc))
            raise

        # The admitted Pro wrapper now owns these same chain objects; no
        # cancellation or broker disconnection occurs during ownership transfer.
        for session_id in self._deployment_sessions.pop(deployment_id, set()):
            self._chains.pop(session_id, None)
            self._drop_session_runtime_state(session_id)
        self._register_pro_deployment(deployment_id, live_deployment)
        live_deployment.activate_chain(chain_id)
        return chain_id

    async def _promote_ce_deployment_to_pro(
        self,
        deployment_id: UUID,
        deployment_config: dict[str, Any],
        provider: Any,
    ) -> Any:
        live_deployment = self._instantiate_live_deployment(
            provider, {**deployment_config, "deployment_id": str(deployment_id)}
        )
        for session_id in self._deployment_sessions.get(deployment_id, set()):
            resources = self._resources_by_session[session_id]
            live_deployment.adopt_chain(
                self._chains[session_id],
                resources.context,
                resources.portfolio,
                resources.risk_engine,
                resources.current_bar_context,
            )
        return live_deployment

    async def remove_chain(self, deployment_id: UUID, chain_id: str) -> None:
        row = await self._repository.get_deployment(deployment_id)
        if row is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        live_deployment = self._pro_deployments.get(deployment_id)
        if live_deployment is None:
            raise InvalidStateError(f"multi-chain deployment runtime is not active: {deployment_id}")
        chain = getattr(live_deployment, "chains", {}).get(chain_id)
        session_id = _chain_session_id(chain) if chain is not None else None
        live = str(live_deployment.config.get("mode")) == "live"
        async with AsyncExitStack() as held:
            # A removal waits for a resume of the removed chain's session, and then removes the chain that resume left.
            await held.enter_async_context(self._session_locks_held([] if session_id is None else [session_id]))
            if live:
                # Taken after the session lock and kept to the end: one close-out works on a live deployment at a time.
                await held.enter_async_context(self._deployment_lock(deployment_id))
            # The deployment may have stopped while the removal waited; a removal sent after the stop is refused.
            current: Any = self._pro_deployments.get(deployment_id)
            if live_deployment is not current:
                raise InvalidStateError(f"multi-chain deployment runtime is not active: {deployment_id}")
            held.enter_context(self._work_on([] if session_id is None else [session_id], "lifecycle"))
            # A second removal that waited behind the first finds the chain gone and closes nothing. A configured
            # chain with no running chain (its session left ERROR) is removed with no close-out too.
            if session_id is not None and chain_id in getattr(live_deployment, "chains", {}):
                await self._close_out_removed_session(deployment_id, live_deployment, session_id, live=live)
            if not live:
                # Taken last: an addition in flight finishes before the chain is removed.
                await held.enter_async_context(self._deployment_lock(deployment_id))
            await live_deployment.remove_chain(chain_id)
            # The deployment's own config, from which a chain added or removed meanwhile is not lost.
            deployment_config = _deployment_config(live_deployment.config, default_broker=self._default_broker)
            await self._repository.update_deployment_config(deployment_id, deployment_config)
            self._register_pro_deployment(deployment_id, live_deployment)
            if session_id is not None:
                self._forget_round_pauses(session_id)

    async def _close_out_removed_session(
        self, deployment_id: UUID, live_deployment: Any, session_id: UUID, *, live: bool
    ) -> None:
        """Close out the session of a chain that is being removed, and refuse if the runtime was cut short meanwhile.

        A live one is paused first and refused while the broker is on another account than it recorded, and then the
        deployment's other sessions are held back until it is closed out. A refusal leaves the chain configured and its
        session paused.
        """
        results: list[tuple[UUID, Any]] = []
        async with AsyncExitStack() as held:
            if live:
                chain = next(chain for chain in live_deployment.chains.values() if chain.session_id == session_id)
                await live_deployment.pause_session(session_id)
                await self._refuse_another_account(
                    [(session_id, str(chain.symbol))],
                    cast("OrderGateway", chain._order_gateway),
                    f"remove the chain of session {session_id}",
                )
                held.enter_context(self._work_on([session_id], "trading"))
                await held.enter_async_context(live_deployment.book_repairs.others_held_back({chain.symbol}))
                held.enter_context(self._scope_shared(deployment_id, [chain]))
            await live_deployment._resolve_close_out_session(session_id)
            await live_deployment.prepare_close_out_session(session_id)
            try:
                results.append((session_id, await live_deployment.close_out_session(session_id)))
            finally:
                self._alert_external_closes(deployment_id, results)
        self._ensure_runtime_kept(deployment_id, pro_deployment=live_deployment)


    @contextmanager
    def _scope_shared(self, deployment_id: UUID, chains: Collection[Any]) -> Iterator[CloseOutScope]:
        """Give the chains that a stop or a removal closes out one scope, for as long as it runs."""
        scope = self._close_out_scope(deployment_id, [chain.session_id for chain in chains])
        for chain in chains:
            chain.close_out_scope = scope
        try:
            yield scope
        finally:
            for chain in chains:
                chain.close_out_scope = None

    def _close_out_scope(self, deployment_id: UUID, closing: Iterable[UUID]) -> CloseOutScope:
        async def read_sessions() -> dict[UUID, str]:
            rows: list[dict[str, Any]] = []
            while True:
                page = await self._repository.list_sessions(
                    deployment_id=deployment_id, limit=_SESSION_PAGE, offset=len(rows)
                )
                rows += page
                if len(page) < _SESSION_PAGE:
                    return {UUID(str(row["id"])): str(row["status"]) for row in rows}

        return CloseOutScope(closing=frozenset(closing), read_sessions=read_sessions)

    def _alert_external_closes(self, deployment_id: UUID, results: Iterable[tuple[UUID, Any]]) -> None:
        """Raise the runtime alert of each position part that a close-out recorded as closed outside the platform."""
        for session_id, result in results:
            for external in getattr(result, "external_closes", ()):
                self._record_runtime_alert(
                    "session_close_out_external",
                    session_id=str(session_id),
                    deployment_id=str(deployment_id),
                    symbol=external.symbol,
                    direction=external.direction,
                    quantity=external.quantity,
                    price=external.price,
                )

    def _ensure_runtime_kept(
        self,
        deployment_id: UUID,
        *,
        pro_deployment: Any | None = None,
        chains: dict[UUID, LiveChain] | None = None,
    ) -> None:
        """Refuse when a shutdown began or finished during a close-out, so that nothing is written as stopped.

        A shutdown clears its flag in a ``finally``, so one that finished shows only in the cleared maps, as resume's
        after-commit check reads them. The sessions stay paused for recovery.
        """
        kept = not self._shutdown_started
        if pro_deployment is not None:
            kept = kept and self._pro_deployments.get(deployment_id) is pro_deployment
        for session_id, chain in (chains or {}).items():
            kept = kept and self._chains.get(session_id) is chain
        if not kept:
            raise InvalidStateError(
                f"the runtime of deployment {deployment_id} stopped serving during the close-out; "
                "its sessions stay paused for recovery"
            )

    async def close_session_positions(self, session_id: UUID) -> dict[str, Any]:
        """Close out a live session left in ``ERROR`` that has no running chain, and return it as a read would.

        The session's positions and open orders come from its persisted orders and fills, after the broker's deals
        are recorded. It is closed out as a stop does, with the same coverage, external close, waits and refusals,
        and stays ``ERROR``.
        """

        known = await self._repository.get_session(session_id)
        if known is None:
            raise KeyError(f"session not found: {session_id}")
        deployment_id = UUID(str(known["deployment_id"]))
        # Both locks are held to the end: one close-out works on a live deployment at a time.
        async with self._session_lock(session_id), self._deployment_lock(deployment_id):
            row = await self._repository.get_session(session_id)
            if row is None:
                raise KeyError(f"session not found: {session_id}")
            self._ensure_session_closable(session_id, row)
            deployment_row = await self._repository.get_deployment(deployment_id)
            if deployment_row is None:
                raise KeyError(f"deployment not found: {deployment_id}")
            deployment_config = _deployment_config(
                deployment_row.get("config_json") or deployment_row, default_broker=self._default_broker
            )
            gateway, bar_source = self._binding_resolver.resolve_close_out_sources(
                deployment_config, self._gateway_registry
            )
            recorded_account_id = _recorded_account_id(row)
            account_id = await self._resolve_broker_account_id(gateway)
            if recorded_account_id != account_id:
                raise InvalidStateError(
                    f"session {session_id} recorded broker account {recorded_account_id!r}, "
                    f"but the deployment's broker is on account {account_id!r}"
                )
            broker, symbol = str(row["broker"]), str(row["symbol"])
            # No chain runs this session, so a round would not know of it: its mark keeps the symbol from being compared.
            with session_activity.working(session_id, broker, symbol, "trading"):
                async with self._repairs_of(deployment_id).others_held_back({symbol}):
                    try:
                        await self._close_out_session_without_chain(
                            session_id,
                            row,
                            deployment_id,
                            gateway,
                            bar_source,
                            self._binding_resolver.broker_timeout(deployment_config),
                        )
                    except SaveNotConfirmedError as exc:
                        raise save_not_confirmed(session_id, symbol, exc.session_ids[0]) from exc
        return await self.get_session(session_id)

    def _repairs_of(self, deployment_id: UUID) -> BookRepairs:
        """Return what the deployment's running chains share, or one of its own when it runs none."""
        pro_deployment = self._pro_deployments.get(deployment_id)
        if pro_deployment is not None:
            return cast("BookRepairs", pro_deployment.book_repairs)
        for session_id in self._deployment_sessions.get(deployment_id, set()):
            chain = self._chains.get(session_id)
            if chain is not None:
                return chain.book_repairs
        return BookRepairs()

    def _ensure_session_closable(self, session_id: UUID, row: dict[str, Any]) -> None:
        if session_id in self._chains or self._pro_deployment_for_session(session_id) is not None:
            raise InvalidStateError(
                f"session {session_id} has a running chain; stop the deployment or remove the chain, "
                "either closes its positions"
            )
        if str(row.get("status")) != "ERROR":
            raise InvalidStateError(
                f"session {session_id} is {row.get('status')}; only a session in ERROR has positions to close here"
            )
        if str(row.get("mode")) != "live":
            raise InvalidStateError(f"session {session_id} is a paper session, which has no positions at a broker")

    async def _close_out_session_without_chain(
        self,
        session_id: UUID,
        row: dict[str, Any],
        deployment_id: UUID,
        gateway: OrderGateway,
        bar_source: Any,
        broker_timeout: float | None,
    ) -> None:
        config = _session_config(row)
        interval = config.get("interval")
        if not interval:
            raise InvalidStateError(f"session {session_id} records no interval to read bars on")
        chain_id = str(row["chain_id"])
        strategy_version = str(row["strategy_version_id"])
        persister = self._order_persister
        scope = self._close_out_scope(deployment_id, [session_id])
        # Before any session's deals are read: that could write a change again whose save is not confirmed.
        await _require_confirmed_saves(persister, await scope.sessions(session_id))
        others = [await self._other_sessions_of(deployment_id, session_id, gateway)]
        orders = await persister.get_orders_by_session(session_id)
        sequence = [0]
        for order in orders:
            identity = parse_client_order_id(order.client_order_id) if order.client_order_id else None
            if identity is not None and identity.session_id == session_id and identity.chain_id == chain_id:
                sequence[0] = max(sequence[0], identity.sequence)
        book_holder: list[PortfolioBook] = [PortfolioBook(str(session_id), 0.0)]

        async def rebuild() -> None:
            """Rebuild the session's book from its records, once every change of them is known to be saved or not."""
            await _require_confirmed_saves(persister, {session_id})
            book = PortfolioBook(str(session_id), 0.0)
            apply_persisted_orders(
                book,
                await persister.get_orders_by_session(session_id),
                await persister.get_fills_by_session(session_id),
                None,
            )
            book_holder[0] = book

        async def record_and_rebuild() -> None:
            await persister.reconcile_fills(session_id, gateway)
            await rebuild()

        async def read_others_again() -> None:
            others[0] = await self._other_sessions_of(deployment_id, session_id, None)

        async def book_deals_of(other_id: UUID, *, read: bool) -> bool:
            """Record another session's new deals, and bring the book that its own chain trades on up to date."""
            if read:
                await persister.reconcile_fills(other_id, gateway)
            book = self._repairs_of(deployment_id).book_of(other_id)
            if book is not None:
                await book.repair()
            # Also with no read: the close-out can have saved a deal of the session itself.
            await read_others_again()
            return True

        def alert_late(external: Any) -> None:
            self._alert_external_closes(deployment_id, [(session_id, CloseOutResult((external,)))])

        def next_client_order_id() -> str:
            sequence[0] += 1
            return build_client_order_id(session_id, chain_id, sequence[0])

        def positions() -> list[Any]:
            return book_holder[0].get_positions(strategy_version=strategy_version, chain_id=chain_id)

        context = CloseOutContext(
            session_id=session_id,
            chain_id=chain_id,
            strategy_version=strategy_version,
            symbol=str(row["symbol"]),
            interval=str(interval),
            mode="live",
            book=lambda: book_holder[0],
            positions=positions,
            other_net=lambda symbol: others[0].net(symbol),
            others_trading=lambda symbol: others[0].trading(symbol, self._running_symbols(deployment_id, session_id)),
            order_adapter=BrokerOrderAdapter(gateway),
            order_gateway=gateway,
            bar_source=bar_source,
            persister=persister,
            next_client_order_id=next_client_order_id,
            order_counter=lambda: sequence[0],
            refresh_fills=record_and_rebuild,
            # The book is rebuilt from the records at every refresh, so it never misses a recorded fill.
            fill_applied=lambda _fill_id: True,
            broker_timeout=broker_timeout,
            order_events=self._record_chain_alert,
            repair_book=rebuild,
            refresh_others=read_others_again,
            book_deals_of=book_deals_of,
            late_external_close=alert_late,
            scope=scope,
        )
        # From the records alone: no deal is read before the session's orders in doubt are asked about.
        await rebuild()
        result: Any = context
        try:
            result = await close_out_session(context)
        finally:
            # A close-out that ends early has recorded those its context holds.
            self._alert_external_closes(deployment_id, [(session_id, result)])

    async def _other_sessions_of(
        self, deployment_id: UUID, session_id: UUID, gateway: OrderGateway | None
    ) -> _OtherSessions:
        """Read what the deployment's other sessions hold and have open, from their records.

        With a ``gateway`` their new deals are recorded first.
        """
        others = _OtherSessions()
        offset = 0
        while True:
            page = await self._repository.list_sessions(deployment_id=deployment_id, limit=_SESSION_PAGE, offset=offset)
            for other in page:
                other_id = UUID(str(other["id"]))
                if other_id == session_id:
                    continue
                if gateway is not None:
                    await self._order_persister.reconcile_fills(other_id, gateway)
                others.add(
                    await self._order_persister.get_orders_by_session(other_id),
                    await self._order_persister.get_fills_by_session(other_id),
                )
            if len(page) < _SESSION_PAGE:
                return others
            offset += _SESSION_PAGE

    def _running_symbols(self, deployment_id: UUID, session_id: UUID) -> set[str]:
        """Return the symbols that another session of the deployment runs a chain on in this process."""
        chains: list[Any] = [
            chain
            for other_id in self._deployment_sessions.get(deployment_id, set())
            if other_id != session_id and (chain := self._chains.get(other_id)) is not None
        ]
        pro_deployment = self._pro_deployments.get(deployment_id)
        if pro_deployment is not None:
            chains.extend(getattr(pro_deployment, "chains", {}).values())
        return {str(chain.symbol) for chain in chains if chain.status == "RUNNING"}

    async def stop_deployment(self, deployment_id: UUID) -> None:
        # A stop waits for a resume of any of the deployment's sessions, and then stops the chains that resume left.
        locked: set[UUID] = set()
        while True:
            locked |= await self._deployment_session_ids(deployment_id)
            # The session locks first, the deployment lock last; a retry releases both.
            async with self._session_locks_held(locked), self._deployment_lock(deployment_id):
                # A session can join while the stop waits for a lock, as a chain added to a Pro deployment does.
                # The set is worked out again with the locks held, and the stop runs only when every session's
                # lock is held.
                joined = await self._deployment_session_ids(deployment_id) - locked
                if not joined:
                    with self._work_on(locked, "lifecycle"):
                        await self._stop_deployment(deployment_id)
                    for session_id in locked:
                        self._forget_round_pauses(session_id)
                    return
            locked |= joined

    async def _deployment_session_ids(self, deployment_id: UUID) -> set[UUID]:
        """Return the sessions of a deployment: its Pro deployment's, else its CE chains', else its active rows'."""
        pro_deployment = self._pro_deployments.get(deployment_id)
        if pro_deployment is not None:
            return {UUID(str(session_id)) for session_id in getattr(pro_deployment, "session_ids", ())}
        session_ids = set(self._deployment_sessions.get(deployment_id, set()))
        if not session_ids:
            for session in await self._repository.get_active_sessions(deployment_id):
                session_ids.add(UUID(str(session["id"])))
        return session_ids

    async def _stop_deployment(self, deployment_id: UUID) -> None:
        pro_deployment = self._pro_deployments.get(deployment_id)
        if pro_deployment is not None:
            pro_session_ids = sorted({UUID(str(session_id)) for session_id in pro_deployment.session_ids})
            await self._close_out_for_stop(
                deployment_id,
                pro_session_ids,
                pro_deployment.pause_session,
                pro_deployment._resolve_close_out_session,
                pro_deployment.prepare_close_out_session,
                pro_deployment.close_out_session,
                list(pro_deployment.chains.values()),
            )
            self._ensure_runtime_kept(deployment_id, pro_deployment=pro_deployment)
            self._pro_deployments.pop(deployment_id, None)
            await pro_deployment.stop_all()
            for session_id, owner_deployment_id in list(self._pro_session_deployments.items()):
                if owner_deployment_id == deployment_id:
                    self._pro_session_deployments.pop(session_id, None)
            await self._repository.update_deployment_status(deployment_id, "STOPPED")
            return
        session_ids = set(self._deployment_sessions.get(deployment_id, set()))
        if not session_ids:
            for session in await self._repository.get_active_sessions(deployment_id):
                session_ids.add(UUID(str(session["id"])))
        chains: dict[UUID, LiveChain] = {
            session_id: chain
            for session_id in sorted(session_ids)
            if (chain := self._chains.get(session_id)) is not None
        }
        await self._close_out_for_stop(
            deployment_id,
            list(chains),
            lambda session_id: chains[session_id].pause(),
            lambda session_id: chains[session_id]._resolve_close_out(),
            lambda session_id: chains[session_id].prepare_close_out(),
            lambda session_id: chains[session_id].close_out(others_trading=lambda _symbol: False),
            list(chains.values()),
        )
        self._ensure_runtime_kept(deployment_id, chains=chains)
        for session_id in sorted(session_ids):
            chain = self._chains.get(session_id)
            if chain is not None:
                await chain.cancel()
                if chain.config.get("mode") == "paper":
                    await self._generate_paper_report(session_id, chain)
            else:
                await self._repository.update_session_status(session_id, "STOPPED")
        self._teardown_deployment_runtime_state(deployment_id, session_ids)
        await self._repository.update_deployment_status(deployment_id, "STOPPED")

    async def _close_out_for_stop(
        self,
        deployment_id: UUID,
        session_ids: list[UUID],
        pause: Callable[[UUID], Awaitable[Any]],
        resolve: Callable[[UUID], Awaitable[Any]],
        prepare: Callable[[UUID], Awaitable[Any]],
        close_out: Callable[[UUID], Awaitable[Any]],
        chains: Collection[Any],
    ) -> None:
        """Close out every session of a stopping deployment, in phases, so that no session's coverage is worked out
        while another session can still trade or fill.

        Every session is paused first. Then a live stop is refused while the broker is on another account than one of
        them recorded. Then the broker is asked about each one's orders in doubt, so that one that stays in doubt
        refuses the stop before any session's order is cancelled. Then each one's open orders are cancelled and its
        fills recorded, and last the sessions are closed out one at a time in session-ID order. The broker's open orders
        are read once more before the stop goes through. A refusal anywhere leaves every session paused, and the first
        one propagates. The external closes recorded are alerted even when a later session refuses.
        """
        for session_id in session_ids:
            await pause(session_id)
        live = {chain.session_id: chain for chain in chains if chain.config.get("mode") == "live"}
        targets = [(session_id, str(live[session_id].symbol)) for session_id in session_ids if session_id in live]
        if targets:
            # A deployment has one broker, so one read of its account serves every session.
            gateway = cast("OrderGateway", live[targets[0][0]]._order_gateway)
            await self._refuse_another_account(targets, gateway, f"stop deployment {deployment_id}")
        # Every session is marked as being closed out until the last one is done and checked, also between its steps.
        with self._work_on(session_ids, "trading"), self._scope_shared(deployment_id, chains) as scope:
            for session_id in session_ids:
                await resolve(session_id)
            for session_id in session_ids:
                await prepare(session_id)
            results: list[tuple[UUID, Any]] = []
            try:
                for session_id in session_ids:
                    results.append((session_id, await close_out(session_id)))
                await confirm_close_outs(scope)
            finally:
                self._alert_external_closes(deployment_id, results)

    async def pause_session(self, session_id: UUID) -> None:
        async with self._session_lock(session_id):
            with self._work_on([session_id], "lifecycle"):
                await self._pause_session(session_id)

    async def _pause_session(self, session_id: UUID) -> None:
        pro_deployment = self._pro_deployment_for_session(session_id)
        if pro_deployment is not None:
            result = pro_deployment.pause_session(session_id)
            if hasattr(result, "__await__"):
                await result
            return
        await self._chains[session_id].pause()

    async def resume_session(self, session_id: UUID, params_revision: int | None = None) -> dict[str, Any]:
        """Resume a paused session and return it as a read of it would, with the move this resume made, if any."""

        async with self._session_lock(session_id):
            with self._work_on([session_id], "lifecycle"):
                response = await self._resume_session(session_id, params_revision)
            self._forget_round_pauses(session_id)
            return response

    async def _resume_session(self, session_id: UUID, params_revision: int | None) -> dict[str, Any]:
        await self._revalidate_session_entitlement(session_id)
        row = await self._repository.get_session(session_id)
        if row is None:
            raise KeyError(f"session not found: {session_id}")
        before = stored_parameter_record(row)
        pro_deployment = self._pro_deployment_for_session(session_id)
        try:
            if str(row.get("mode")) == "live":
                await self._ask_before_resume(session_id, UUID(str(row["deployment_id"])), pro_deployment)
            if pro_deployment is not None:
                result = pro_deployment.resume_session(session_id, params_revision=params_revision)
                if hasattr(result, "__await__"):
                    await result
                chain = pro_deployment.chains.get(str(row["chain_id"]))
            else:
                await self._resume_ce_session(session_id, row, params_revision)
                chain = self._chains.get(session_id)
        except (DroppedOrderNotSavedError, SaveNotConfirmedError) as exc:
            # A rebuilt chain meets such a save too, when another close-out read the session's deals meanwhile.
            raise ConflictError(f"cannot resume session {session_id}: {exc}. Try again.") from exc
        # Publication may have replaced the chain. Restart its grace period before a waiting watchdog can act.
        if not self._shutdown_started and chain is not None and chain.status == "RUNNING":
            chain.last_bar_timestamp = datetime.utcnow()
            chain.consecutive_stale_checks = 0
        resumed = await self._repository.get_session(session_id)
        if resumed is None:
            raise KeyError(f"session not found: {session_id}")
        response = await self._session_response(resumed, _new_reads())
        move = resume_move_warning(before, stored_parameter_record(resumed))
        if move is not None:
            # The entry belongs to this response alone: nothing stores it and no runtime alert is raised.
            response["warnings"].append(move)
        return response

    async def _ask_before_resume(self, session_id: UUID, deployment_id: UUID, pro_deployment: Any | None) -> None:
        """Refuse a live resume while the broker does not bear out what the platform knows of the session.

        It runs before any admission. A session that is not paused is refused before the broker is asked, and a pause
        that is still under way is finished first. While another session of the symbol sends an order or is closed out,
        the resume is refused at once. Then the broker's account is compared with the one that the session recorded, the
        broker is asked once about each order whose outcome is not known, and its positions are compared with the
        sessions'. A refusal leaves the session paused, pauses no other one, and the next resume checks again.
        """


        chains: dict[UUID, Any] = self._chains
        if pro_deployment is not None:
            chains = {chain.session_id: chain for chain in pro_deployment.chains.values()}
        chain = chains[session_id]
        if chain.status != "PAUSED":
            raise InvalidStateError(f"session {session_id} is {chain.status}; only a paused session can be resumed")
        await chain.pause()
        sessions = await self._sessions_beside(session_id)
        resumed = next(session for session in sessions if session.session_id == session_id)
        refuse_resume_beside_trading(resumed, sessions)
        gateway = cast("OrderGateway", chain._order_gateway)
        await self._refuse_another_account([(session_id, resumed.symbol)], gateway, f"resume session {session_id}")
        # A send or a close-out of the symbol can have started during that read. Nothing is awaited from here to the
        # admission, which would wait for a close-out instead of refusing.
        refuse_resume_beside_trading(resumed, sessions)
        # Waits while another session of the deployment is closed out on another symbol.
        async with self._repairs_of(deployment_id).admitted():
            in_doubt = await chain._ask_about_rows_in_doubt()
        if in_doubt:
            unresolved = unresolved_reason(in_doubt[0].target.client_order_id, in_doubt[0].cause)
            raise ConflictError(f"cannot resume session {session_id}: {unresolved}; retry the resume")
        # The sessions are listed again: one can have joined the symbol while the orders in doubt were asked about.
        await check_positions_for_resume(
            resumed,
            lambda: self._sessions_beside(session_id),
            gateway,
            self._order_persister,
            alert=self._record_chain_alert,
        )


    async def _refuse_another_account(
        self, targets: Sequence[tuple[UUID, str]], gateway: OrderGateway, action: str
    ) -> None:
        """Raise ``ConflictError`` unless the broker is on the account that every session of ``targets`` recorded.

        Each target is a session and its symbol, and one read of the account serves them all. The error names each
        session that recorded another account, or none, with both account IDs. An account that cannot be read refuses
        too. Nothing is written, and nothing is sent or cancelled.
        """
        named = ", ".join(f"session {session_id} on symbol={symbol!r}" for session_id, symbol in targets)
        try:
            account = await gateway.get_account()
        except CANNOT_ASK_ERRORS as exc:
            cause = str(exc) or type(exc).__name__
            raise ConflictError(
                f"cannot {action}: the broker's account could not be read for {named}: {cause}. Try again."
            ) from exc
        try:
            account_id = account_id_of(account)
        except RuntimeError as exc:
            raise ConflictError(
                f"cannot {action}: the broker reports no account identity to compare for {named}. Try again."
            ) from exc
        elsewhere: list[str] = []
        for session_id, symbol in targets:
            recorded = _recorded_account_id(await self._repository.get_session(session_id) or {})
            if recorded != account_id:
                seen = "no account" if recorded is None else f"account {recorded!r}"
                elsewhere.append(f"session {session_id} on symbol={symbol!r} recorded {seen}")
        if elsewhere:
            raise ConflictError(
                f"cannot {action}: the broker is on account {account_id!r}, and {', '.join(elsewhere)}; retry once the "
                "broker is back on the recorded account"
            )

    async def _sessions_beside(self, session_id: UUID) -> list[RoundSession]:
        """Return a live session, and the others of its broker that trade its symbol on the account that it recorded."""
        sessions = [session for group in (await self._round_sessions_by_broker()).values() for session in group]
        own = next((session for session in sessions if session.session_id == session_id), None)
        if own is None:
            raise InvalidStateError(f"the deployment of session {session_id} is not running")
        return [
            session
            for session in sessions
            if (session.broker, session.symbol, session.account_id) == (own.broker, own.symbol, own.account_id)
        ]

    async def _resume_ce_session(self, session_id: UUID, row: dict[str, Any], params_revision: int | None) -> None:
        """Resume a CE session on its own chain, or on a chain rebuilt on the same session when an input changed."""
        chain = self._chains[session_id]
        if chain.status != "PAUSED":
            raise InvalidStateError(f"session {session_id} is {chain.status}; only a paused session can be resumed")
        # A pause still under way, or one whose status was not stored, is finished first, outside the publication.
        await chain.pause()
        record = stored_parameter_record(row)
        if record is None:
            raise InvalidBindingError(f"session {session_id} has no parameter record and cannot be resumed")
        deployment_id = UUID(str(row["deployment_id"]))
        deployment = await self._repository.get_deployment(deployment_id)
        if deployment is None:
            raise KeyError("deployment not found")
        config = _deployment_config(deployment.get("config_json") or deployment)
        resources = self._resources_by_session[session_id]
        admission = await self._binding_resolver.admit_resume(
            resources.context,
            config,
            chain.config,
            self._gateway_registry,
            record=record,
            params_revision=params_revision,
        )
        rebuilt: LiveChain | None = None
        if admission.bootstrap is not None:
            rebuilt, new_resources = await self._rebuild_ce_chain(
                chain, session_id, deployment, config, resources, admission.bootstrap
            )
        else:
            assert admission.context is not None
            new_resources = _ChainResources(
                portfolio=resources.portfolio,
                risk_engine=resources.risk_engine,
                context=admission.context,
                current_bar_context=resources.current_bar_context,
            )
        context = new_resources.context
        target = chain if rebuilt is None else rebuilt
        # Waits before it opens the publication while another session of the deployment is closed out.
        async with self._repairs_of(deployment_id).admitted():
            try:
                async with self._binding_resolver.publication([context], config["mode"]) as conn:
                    if admission.changes_record:
                        await adopt_session_parameters(
                            conn,
                            repository=self._repository,
                            audit=self._registry.audit,
                            context=context,
                            session_id=session_id,
                            deployment_id=deployment_id,
                            mode=config["mode"],
                            record=admission.record,
                            previous=admission.previous_record,
                        )
                    await target.resume(defer_activation=True, conn=conn)
            except BaseException:
                # A rebuilt chain is dropped with no row write. A kept chain the block set RUNNING is paused again once
                # the block has exited, so its write does not wait on the rolled-back lock.
                if rebuilt is None and chain.status == "RUNNING":
                    await chain.pause()
                raise
            # No await from here to the activation. A shutdown's detach takes no lock and leaves the rows for recovery.
            # It sets its flag before its first await and clears the chains only at its end, so a detach that is still
            # running shows in the flag, and a chain that is no longer this manager's shows in the map. Neither is
            # activated by anybody.
            if self._shutdown_started or self._chains.get(session_id) is not chain:
                return
            if rebuilt is None:
                if admission.switched:
                    context.parameter_timeline.replace(admission.record["parameters"])
            else:
                self._chains[session_id] = rebuilt
            self._resources_by_session[session_id] = new_resources
            target.activate()

    async def _rebuild_ce_chain(
        self,
        chain: LiveChain,
        session_id: UUID,
        deployment_row: dict[str, Any],
        deployment_config: dict[str, Any],
        resources: _ChainResources,
        bootstrap: ResolvedChainBootstrap,
    ) -> tuple[LiveChain, _ChainResources]:
        """Build a paused chain for an existing session on its own book, writing no row and registering nowhere.

        The session keeps its book and current-bar context, and its starting cash and broker connection. The risk
        engine is replaced by one on the run's risk profile with the old base, so drawdown checks stay continuous,
        and in paper mode so is the order adapter, with the fill settings the admission resolved.
        """
        portfolio, current_bar_context = resources.portfolio, resources.current_bar_context
        risk_engine = RiskEngine(bootstrap.risk_profile, resources.context.initial_cash)
        if deployment_config["mode"] == "paper":
            order_adapter = self._binding_resolver.compose_order_adapter(
                bootstrap, deployment_config, portfolio, current_bar_context
            )
        else:
            order_adapter = resources.context.order_adapter
        context = self._binding_resolver.build_chain_context(bootstrap, order_adapter)
        runtime_config = self._runtime_chain_config(
            deployment_row=deployment_row,
            deployment_config=deployment_config,
            chain_config={**chain.config, "session_id": str(session_id)},
            context=context,
            runtime_metadata=dict(chain.config.get("runtime_metadata") or {}),
        )
        rebuilt = self._new_chain(
            runtime_config, context, portfolio, risk_engine, current_bar_context, chain.book_repairs
        )
        # The book is the old chain's, and so is its record of the fills that the book holds and what is owed on it.
        # What is owed is settled first, so the new chain starts from what the book holds.
        async with chain.book_repairs.admitted():
            await chain.book_repairs.run(session_id)
        await rebuilt.start(start_paused=True, defer_activation=True, connect_order_adapter=False)
        return rebuilt, _ChainResources(
            portfolio=portfolio, risk_engine=risk_engine, context=context, current_bar_context=current_bar_context
        )

    async def shutdown(self) -> None:
        # Set before the first await: a resume that commits while the detach runs activates nothing.
        self._shutdown_started = True
        try:
            await self._shutdown()
        finally:
            self._shutdown_started = False

    async def _shutdown(self) -> None:
        self._watchdog_running = False
        for task in (self._watchdog_task, self._reconciliation_task, *self._late_pauses):
            if task is not None:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
        self._watchdog_task = self._reconciliation_task = None
        # A shutdown detaches: sessions and deployments keep their status and no paper report is written, so the
        # next start recovers them. Only a user's stop ends a session.
        shutdown_errors: list[tuple[UUID, Exception]] = []
        for deployment_id, session_ids in list(self._deployment_sessions.items()):
            try:
                for session_id in list(session_ids):
                    chain = self._chains.get(session_id)
                    if chain is not None:
                        await chain.detach()
            except Exception as exc:
                shutdown_errors.append((deployment_id, exc))
                self._record_detach_failure(deployment_id, exc)
        for deployment_id, live_deployment in list(self._pro_deployments.items()):
            try:
                await live_deployment.detach_all()
            except Exception as exc:
                shutdown_errors.append((deployment_id, exc))
                self._record_detach_failure(deployment_id, exc)
        self._clear_runtime_state()
        if shutdown_errors:
            details = ", ".join(
                f"{deployment_id}: {type(exc).__name__}: {exc}" for deployment_id, exc in shutdown_errors
            )
            raise RuntimeError(f"failed to detach {len(shutdown_errors)} deployment(s) during shutdown: {details}")

    def _record_detach_failure(self, deployment_id: UUID, exc: Exception) -> None:
        self._record_runtime_alert(
            "shutdown_detach_failed",
            deployment_id=str(deployment_id),
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    def _clear_runtime_state(self) -> None:
        """Forget every chain and deployment this process runs, so that a second shutdown detaches nothing."""
        self._chains.clear()
        self._session_locks.clear()
        self._deployment_locks.clear()
        self._deployment_sessions.clear()
        self._resources_by_session.clear()
        self._resources_by_chain_object.clear()
        self._order_cache_by_session.clear()
        self._fill_cache_by_session.clear()
        self._pro_deployments.clear()
        self._pro_session_deployments.clear()
        self._drift = DriftMemory()
        self._account_changes = DriftMemory()

    async def reconcile_on_startup(self) -> None:
        await self._repository.finish_stopping_sessions()
        for deployment_row in await self._repository.get_active_deployments():
            deployment_id = UUID(str(deployment_row["id"]))
            # A session in ERROR is not loaded: it stays as it is and raises nothing.
            loaded_sessions = await self._repository.get_active_sessions(deployment_id)
            if not loaded_sessions:
                # Nothing runs for the deployment, and nothing is raised: no session was lost.
                await self._repository.update_deployment_status(deployment_id, "ERROR", reason=NO_SESSION_TO_RECOVER)
                continue
            recorded_sessions = await self._set_unrecorded_sessions_to_error(deployment_id, loaded_sessions)
            if not recorded_sessions:
                await self._repository.update_deployment_status(deployment_id, "ERROR", reason=NO_RECORDED_SESSION)
                continue
            try:
                await self._warn_or_revalidate_recovery_entitlement(deployment_row)
                deployment_config = _deployment_config(
                    deployment_row.get("config_json") or deployment_row,
                    default_broker=self._default_broker,
                )
                account, undeclared = await self._check_recorded_accounts(
                    deployment_id, deployment_config, recorded_sessions
                )
                chain_configs = _chain_configs(deployment_config)
                if len(chain_configs) > 1 or await self._has_removed_chain_session(deployment_id, chain_configs):
                    provider = self._live_deployment_provider(deployment_config)
                    live_deployment = self._instantiate_live_deployment(
                        provider,
                        {
                            **deployment_config,
                            "deployment_id": str(deployment_id),
                            "active_sessions": recorded_sessions,
                        },
                    )
                    # The provider's reads of the broker are checked against it, as those of a CE recovery are.
                    live_deployment._recovery_account = account
                    await live_deployment.start_session()
                    self._register_pro_deployment(deployment_id, live_deployment)
                    # The provider moved each of these sessions inside its publication; its alerts follow the commit.
                    for move in getattr(live_deployment, "recovery_moves", ()):
                        self._record_runtime_alert("session_validated_run_moved", **move)
                else:
                    await self._rehydrate_startup_state(deployment_row, recorded_sessions, account)
                if undeclared and account is not None:
                    # Only sessions that recovered trade on; one that went to ERROR has its own alert.
                    for session in recorded_sessions:
                        self._record_runtime_alert(
                            "account_environment_undeclared",
                            deployment_id=str(deployment_id),
                            session_id=str(session["id"]),
                            broker_account_id=account.record["broker_account_id"],
                            keys_to_set=["account_environment", "expected_account_id"],
                        )
            except Exception as exc:
                reason = error_reason(exc)
                await self._repository.update_deployment_status(deployment_id, "ERROR", reason=reason)
                for session in loaded_sessions:
                    # A session that went to ERROR for a reason of its own keeps that reason.
                    await self._repository.update_session_status(UUID(str(session["id"])), "ERROR", reason=reason)
                self._record_runtime_alert(
                    "startup_reconciliation_failed",
                    deployment_id=str(deployment_id),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )

    async def _check_recorded_accounts(
        self, deployment_id: UUID, deployment_config: dict[str, Any], sessions: list[dict[str, Any]]
    ) -> tuple[RecoveryAccount | None, bool]:
        """Check the broker's account against the declared one and each session's before recovery builds anything.

        An account that differs from a key the broker's configuration declares raises ``AccountDeclarationError``, and
        then a session recorded on another account raises ``InvalidStateError`` naming both accounts. Nothing is
        written for any session then. Once every comparison has passed, a session that recorded no account gets the
        current one and a ``session_account_recorded`` runtime alert, and one whose record lacks the currency or the
        kind gets what is missing with no alert. Returns the verified account, which is read once here and which the
        recovery's later reads of the broker are checked against, and whether it is real money that the configuration
        does not declare. A paper deployment reads no account: ``(None, False)``.
        """


        if deployment_config["mode"] != "live":
            return None, False
        gateway, _ = self._binding_resolver.resolve_close_out_sources(deployment_config, self._gateway_registry)
        account = await gateway.get_account()
        record = broker_account_record(account)
        account_id = record["broker_account_id"]
        declaration = self._binding_resolver.account_declaration(deployment_config)
        refusal = declaration_refusal(account, declaration)
        if refusal is not None:
            raise AccountDeclarationError(refusal)
        for session in sessions:
            recorded_account_id = _recorded_account_id(session)
            if recorded_account_id is not None and recorded_account_id != account_id:
                raise InvalidStateError(
                    f"session {session['id']} recorded broker account {recorded_account_id!r}, "
                    f"but the deployment's broker is on account {account_id!r}"
                )
        for session in sessions:
            session_id = UUID(str(session["id"]))
            if _recorded_account_id(session) is None:
                await self._repository.update_session_metadata(session_id, dict(record))
                self._record_runtime_alert(
                    "session_account_recorded",
                    deployment_id=str(deployment_id),
                    session_id=str(session_id),
                    broker_account_id=account_id,
                )
            elif missing := _missing_account_keys(_session_config(session).get("runtime_metadata") or {}, record):
                await self._repository.update_session_metadata(session_id, missing)
        return RecoveryAccount(record, declaration), undeclared_real_money(account, declaration)

    async def _set_unrecorded_sessions_to_error(
        self, deployment_id: UUID, loaded_sessions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Set each loaded session that has no parameter record to ``ERROR`` and return the others.

        A session with no record was cut off before its first publication committed, so it never traded.
        """
        recorded: list[dict[str, Any]] = []
        for session in loaded_sessions:
            if stored_parameter_record(session) is not None:
                recorded.append(session)
                continue
            session_id = UUID(str(session["id"]))
            await self._repository.update_session_status(session_id, "ERROR", reason=NO_PARAMETER_RECORD)
            self._record_runtime_alert(
                "startup_reconciliation_failed",
                deployment_id=str(deployment_id),
                session_id=str(session_id),
                reason="no_parameter_record",
            )
        return recorded

    async def _has_removed_chain_session(self, deployment_id: UUID, chain_configs: list[dict[str, Any]]) -> bool:
        """Return whether a stopped session belongs to a chain that is no longer configured, so one was removed."""
        configured = {_effective_chain_id(chain_config, index) for index, chain_config in enumerate(chain_configs, 1)}
        for status in ("STOPPED", "STOPPING"):
            offset = 0
            while True:
                page = await self._repository.list_sessions(
                    deployment_id=deployment_id, status=status, limit=_SESSION_PAGE, offset=offset
                )
                if any(str(row.get("chain_id")) not in configured for row in page):
                    return True
                if len(page) < _SESSION_PAGE:
                    break
                offset += _SESSION_PAGE
        return False

    def _activate_chain(self, deployment_id: UUID, session_id: UUID, chain: LiveChain) -> None:
        self._chains[session_id] = chain
        self._deployment_sessions.setdefault(deployment_id, set()).add(session_id)
        resources = self._resources_by_chain_object.pop(id(chain), None)
        if resources is not None:
            self._resources_by_session[session_id] = resources

    async def _cancel_unactivated_chain(self, chain: LiveChain, session_id: UUID | None = None, *, reason: str) -> None:
        session_id = session_id or _chain_session_id(chain)
        with suppress(Exception):
            await chain.abort_initialization(reason)
        if session_id is not None:
            with suppress(Exception):
                await self._repository.update_session_status(session_id, "ERROR", reason=reason)
            self._drop_session_runtime_state(session_id)
        self._resources_by_chain_object.pop(id(chain), None)

    def _teardown_deployment_runtime_state(self, deployment_id: UUID, session_ids: set[UUID]) -> None:
        tracked_session_ids = self._deployment_sessions.pop(deployment_id, set())
        for session_id in session_ids | tracked_session_ids:
            self._drop_session_runtime_state(session_id)

    def _drop_session_runtime_state(self, session_id: UUID) -> None:
        self._chains.pop(session_id, None)
        self._resources_by_session.pop(session_id, None)
        self._order_cache_by_session.pop(session_id, None)
        self._fill_cache_by_session.pop(session_id, None)

    async def _revalidate_deployment_entitlement(self, deployment_row: dict[str, Any]) -> None:
        if self._deployment_entitlement is None:
            return
        capability_keys = _deployment_capability_keys(
            _deployment_config(deployment_row.get("config_json") or deployment_row)
        )
        if capability_keys:
            self._deployment_entitlement.require_capabilities(capability_keys)

    async def _revalidate_session_entitlement(self, session_id: UUID) -> None:
        if self._deployment_entitlement is None:
            return
        session_row = await self._repository.get_session(session_id)
        if session_row is None:
            return
        deployment_row = await self._repository.get_deployment(UUID(str(session_row["deployment_id"])))
        if deployment_row is not None:
            await self._revalidate_deployment_entitlement(deployment_row)

    async def _warn_or_revalidate_recovery_entitlement(self, deployment_row: dict[str, Any]) -> None:
        if self._deployment_entitlement is None:
            return
        capability_keys = _deployment_capability_keys(
            _deployment_config(deployment_row.get("config_json") or deployment_row)
        )
        if not capability_keys:
            return
        async with self._repository.pool.acquire() as conn, conn.transaction():
            await self._deployment_entitlement.warn_if_currently_over_limit(conn, capability_keys)

    def _ensure_watchdog_started(self) -> None:
        """Start the watchdog and the 60-second round, which run for as long as the manager has had a chain."""
        if self._watchdog_task is None or self._watchdog_task.done():
            self._watchdog_task = asyncio.create_task(self._watchdog_loop())
        if self._reconciliation_task is None or self._reconciliation_task.done():
            self._reconciliation_task = asyncio.create_task(self._reconciliation_loop())

    def _record_chain_alert(self, alert: dict[str, Any]) -> None:
        event_type = str(alert.get("event") or alert.get("event_type") or "runtime_alert")
        payload = {key: value for key, value in alert.items() if key not in {"event", "event_type"}}
        self._record_runtime_alert(event_type, **payload)

    def _live_deployment_provider(self, deployment_config: dict[str, Any]) -> Any:
        capability_keys = _deployment_capability_keys(deployment_config)
        capability = sorted(capability_keys)[0] if capability_keys else "live_multi_chain"
        if self._extension_registry is None:
            raise ProFeatureRequiredError(capability=capability)
        provider = self._extension_registry.get("cadlag.execution", "live_deployment")
        if provider is None:
            raise ProFeatureRequiredError(capability=capability)
        return provider

    def _instantiate_live_deployment(self, provider: Any, deployment_config: dict[str, Any]) -> Any:
        instance = provider(
            self._registry,
            self._data_service,
            None,
            self._gateway_registry,
            self._repository,
            self._binding_resolver,
            self._order_persister,
            self._inference_pool,
            deployment_config,
        )
        if not hasattr(instance, "start_session"):
            raise TypeError("live_deployment provider must expose start_session()")
        # The deployment drops its chains' other alerts; those of an order need the operator.
        instance.order_event_sink = self._record_chain_alert
        return instance

    def _register_pro_deployment(self, deployment_id: UUID, live_deployment: Any) -> None:
        self._pro_deployments[deployment_id] = live_deployment
        for session_id, owner_deployment_id in list(self._pro_session_deployments.items()):
            if owner_deployment_id == deployment_id:
                self._pro_session_deployments.pop(session_id, None)
        session_ids = getattr(live_deployment, "session_ids", None)
        if session_ids is None:
            return
        for session_id in session_ids:
            self._pro_session_deployments[UUID(str(session_id))] = deployment_id
        if session_ids:
            self._ensure_watchdog_started()

    def _pro_deployment_for_session(self, session_id: UUID) -> Any | None:
        deployment_id = self._pro_session_deployments.get(session_id)
        if deployment_id is None:
            return None
        return self._pro_deployments.get(deployment_id)

    async def _deployment_response(
        self, row: dict[str, Any], reads: dict[str, dict[str, Any]] | None = None
    ) -> dict[str, Any]:
        deployment_id = UUID(str(row["id"]))
        session_rows = await self._repository.list_sessions(deployment_id=deployment_id, limit=1000)
        config = _row_config(row)
        # One response shares its reads across every deployment it covers; a single read gets its own.
        reads = _new_reads() if reads is None else reads
        warnings_by_chain = {
            chain_id: (await self._session_parameter_fields(session, reads))["warnings"]
            for chain_id, session in _latest_session_by_chain_id(session_rows).items()
        }
        chains = _deployment_chain_responses(row, session_rows, warnings_by_chain)
        chain_count = len(chains)
        return {
            "id": row["id"],
            "mode": _response_mode(row, config),
            "status": str(row["status"]),
            "status_reason": row.get("status_reason"),
            "deployment_type": "single" if chain_count <= 1 else "multi",
            "chain_count": chain_count,
            "broker": row.get("broker", config.get("broker")),
            "chains": chains,
            "created_at": row.get("created_at"),
            "updated_at": row.get("updated_at"),
        }

    async def _session_response(self, row: dict[str, Any], reads: dict[str, dict[str, Any]]) -> dict[str, Any]:
        return {
            "id": row["id"],
            "deployment_id": row["deployment_id"],
            "chain_id": str(row["chain_id"]),
            "mode": str(row["mode"]),
            "status": str(row["status"]),
            "status_reason": row.get("status_reason"),
            "strategy_version_id": row["strategy_version_id"],
            "started_at": row.get("started_at"),
            "stopped_at": row.get("stopped_at"),
            "metadata": _session_metadata(row),
            **await self._session_parameter_fields(row, reads),
        }

    async def _session_parameter_fields(self, row: dict[str, Any], reads: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Compute a session's revision, pending update and warnings from its record; nothing is stored.

        ``reads`` belongs to one response, so each strategy version and each other validated run is read once.
        """

        record = stored_parameter_record(row)
        if record is None:
            return {"params_revision": None, "params_update_pending": False, "warnings": []}
        strategy_id = str(row["strategy_version_id"])
        if strategy_id not in reads["strategy"]:
            reads["strategy"][strategy_id] = await self._registry.strategy.get(strategy_id)
        strategy = reads["strategy"][strategy_id]
        run_id = str(record["validated_bindings_id"])
        if run_id == str(strategy.validated_bindings_id):
            run_values = strategy.validated_parameters
        else:
            if run_id not in reads["run"]:
                reads["run"][run_id] = await self._binding_resolver.recorded_run_parameters(run_id)
            run_values = reads["run"][run_id]
        warnings = session_parameter_warnings(record, strategy, run_values)
        session_id = UUID(str(row["id"]))
        deployment_warning = getattr(self._pro_deployment_for_session(session_id), "deployment_settings_warning", None)
        if deployment_warning is not None and (entry := deployment_warning(session_id)) is not None:
            warnings.append(entry)
        return {
            "params_revision": int(record["params_revision"]),
            "params_update_pending": params_update_pending(record, strategy),
            "warnings": warnings,
        }

    async def _runtime_metadata_for_chain(
        self,
        chain_config: dict[str, Any],
        context: ResolvedChainContext,
    ) -> dict[str, Any]:
        runtime_metadata = dict(chain_config.get("runtime_metadata") or {})
        if context.order_gateway is not None:
            runtime_metadata.update(await self._resolve_broker_account_record(context.order_gateway))
        return runtime_metadata

    async def _persist_live_session_account_identity(self, session_id: UUID, chain: LiveChain) -> None:
        resources = self._resources_by_chain_object.get(id(chain)) or self._resources_by_session.get(session_id)
        if resources is None or resources.context.order_gateway is None:
            return
        runtime_metadata = dict(chain.config.get("runtime_metadata") or {})
        if not runtime_metadata.get("broker_account_id"):
            runtime_metadata.update(await self._resolve_broker_account_record(resources.context.order_gateway))
            chain.config["runtime_metadata"] = runtime_metadata
        account = {key: str(runtime_metadata[key]) for key in _ACCOUNT_KEYS if runtime_metadata.get(key)}
        await self._repository.update_session_metadata(session_id, account)

    def _runtime_chain_config(
        self,
        *,
        deployment_row: dict[str, Any],
        deployment_config: dict[str, Any],
        chain_config: dict[str, Any],
        context: ResolvedChainContext,
        runtime_metadata: dict[str, Any],
    ) -> dict[str, Any]:
        strategy = context.strategy_version
        timeframes = getattr(strategy, "timeframes", [])
        interval = str(chain_config.get("interval") or _first_interval(timeframes))
        config = {
            **chain_config,
            "deployment_id": str(deployment_row["id"]),
            "chain_id": str(chain_config.get("chain_id") or "chain-1"),
            "strategy_version_id": str(strategy.id),
            "broker": deployment_config["broker"],
            "mode": deployment_config["mode"],
            "symbol": str(chain_config.get("symbol") or strategy.symbol),
            "interval": interval,
            "parameter_timeline": context.parameter_timeline,
            "feature_config": dict(context.feature_config),
            "feature_lookback": context.feature_lookback,
            "model_config": dict(context.model_config or {}),
            "initial_cash": context.initial_cash,
            "strategy_config": adapter_strategy_config(strategy, context.feature_config),
            "model_version_id": str(context.model_version_id) if context.model_version_id is not None else None,
            "runtime_metadata": runtime_metadata,
        }
        # The revision a chain trades lives only in its session's parameter record. A recovered session's
        # config holds that record from before any move, so neither key is carried into the chain's config.
        config.pop("params_revision", None)
        config.pop("parameter_record", None)
        return config

    def _chain_config_with_bootstrap(
        self,
        chain_config: dict[str, Any],
        bootstrap: ResolvedChainBootstrap,
    ) -> dict[str, Any]:
        strategy = bootstrap.strategy_version
        return {
            **chain_config,
            "strategy_version_id": str(strategy.id),
            "symbol": str(chain_config.get("symbol") or strategy.symbol),
            "interval": str(chain_config.get("interval") or _first_interval(getattr(strategy, "timeframes", []))),
        }



async def _require_confirmed_saves(persister: LiveOrderPersister, session_ids: Collection[UUID]) -> None:
    """Raise ``SaveNotConfirmedError`` while it is not known whether a change of one of the sessions was saved."""
    unknown = await persister._confirm_saves(session_ids)
    if unknown is not None:
        raise SaveNotConfirmedError({unknown})



async def resolve_rows_in_doubt(
    persister: LiveOrderPersister,
    gateway: OrderGateway,
    session_id: UUID,
    broker_timeout: float | None,
    alert: Callable[[dict[str, Any]], None],
) -> set[UUID]:
    """Resolve a recovered session's orders whose outcome is not known, before anything else is read for it.

    A pending order is asked about until its wait has run out, an unresolved one once. Returns the IDs of the orders
    that stay in doubt, each of which raises one ``order_unresolved`` alert. The new deals of the session's other
    orders are recorded with them, and theirs are held back: the caller polls the session only when none is returned.
    """

    def settled(resolution: Resolution) -> None:
        for event in order_events(resolution, report_unresolved=False):
            alert(event)

    in_doubt: set[UUID] = set()
    async with OrderCheck(gateway, persister, session_id, broker_timeout, settled=settled) as check:
        if check.targets:
            # A read that fails is tried again by the asks that need it.
            with suppress(*CANNOT_ASK_ERRORS):
                await check.read_session()
        for target in check.targets:
            ask = until_wait if target.status == OrderStatus.PENDING else unresolved_once
            resolution = await ask(check, target)
            if resolution.in_doubt:
                in_doubt.add(target.order_id)
                alert(
                    {
                        "event": "order_unresolved",
                        "session_id": str(session_id),
                        "client_order_id": target.client_order_id,
                        "cause": resolution.cause,
                    }
                )
    return in_doubt



async def read_final_status_at_recovery(
    persister: LiveOrderPersister,
    gateway: OrderGateway,
    session_ids: Sequence[UUID],
    symbols: Collection[str],
    broker_timeout: float | None,
    alert: Callable[[dict[str, Any]], None],
) -> tuple[list[BrokerOrder], dict[UUID, set[UUID]]]:
    """Settle the orders of a deployment's sessions that worked at the broker and that its open orders no longer show.

    Returns the broker's open orders on ``symbols``, which the sessions' working orders are to be mapped to, and by session
    the orders whose outcome is not known, each of which raises one ``order_unresolved`` alert. An order that cannot be
    settled raises ``FinalStatusNotReadError``.
    """

    def settled(resolution: Resolution) -> None:
        for event in order_events(resolution, report_unresolved=True):
            alert(event)

    async def read_open_orders() -> list[BrokerOrder]:
        return [order for order in await gateway.get_open_orders() if order.symbol in symbols]

    resolutions, open_orders = await final_status_at_recovery(
        lambda session_id: OrderCheck(gateway, persister, session_id, broker_timeout, settled=settled),
        persister,
        session_ids,
        read_open_orders,
    )
    unresolved: dict[UUID, set[UUID]] = {}
    for resolution in resolutions:
        if resolution.in_doubt:
            unresolved.setdefault(resolution.target.session_id, set()).add(resolution.target.order_id)
    return list(open_orders), unresolved


def symbols_in_doubt(orders: Iterable[OrderRecord], in_doubt: Collection[UUID]) -> set[str]:
    """Return the symbols of the orders that stay in doubt."""
    return {order.symbol for order in orders if order.order_id in in_doubt}


def unresolved_at_restart(orders: Iterable[OrderRecord], in_doubt: Collection[UUID]) -> str:
    """Return why a recovered session comes back paused: it names the orders that stay in doubt, and their symbols."""
    left = [order for order in orders if order.order_id in in_doubt]
    named = ", ".join(str(order.client_order_id) for order in left)
    return f"order {named} on {', '.join(sorted({order.symbol for order in left}))} stayed unresolved at the restart"



def report_open_orders(
    persister: LiveOrderPersister, orders: Iterable[OrderRecord], live_open_by_order_id: Mapping[UUID, BrokerOrder]
) -> None:
    """Keep the filled quantity that the broker's list of open orders reports for each of the orders."""
    for order in orders:
        if order.order_id in live_open_by_order_id:
            persister._memory.report(order.client_order_id, live_open_by_order_id[order.order_id].filled_quantity)


def apply_persisted_orders(
    portfolio: PortfolioBook,
    orders: list[OrderRecord],
    fills: list[FillRecord],
    live_open_by_order_id: dict[UUID, BrokerOrder] | None,
) -> set[str]:
    """Replay persisted fills into a book, record its working orders and return the IDs of the fills it replayed.

    ``live_open_by_order_id`` maps persisted order ids to the broker's open orders; pass ``None`` when no broker
    is polled, and every persisted working order then stays one. An order whose outcome is not known is no working
    order, whatever the broker lists.
    """
    orders_by_id = {order.order_id: order for order in orders}
    fills_by_order_id: dict[UUID, list[FillRecord]] = {}
    replayed: set[str] = set()
    for fill in fills:
        fills_by_order_id.setdefault(fill.order_id, []).append(fill)
        order = orders_by_id.get(fill.order_id)
        if order is None:
            continue
        portfolio.process_fill(fill_result_from_record(fill, order), _intent_from_order_record(order))
        if fill.broker_fill_id is not None:
            replayed.add(fill.broker_fill_id)

    for order in orders:
        persisted_status = order.status.upper()
        if persisted_status not in WORKING_STATES:
            portfolio.remove_working_order(str(order.order_id))
            continue
        broker_open_order = None
        if live_open_by_order_id is not None:
            broker_open_order = live_open_by_order_id.get(order.order_id)
            if broker_open_order is None:
                continue
        status = (
            order_status_from_broker(broker_open_order.status) if broker_open_order is not None else persisted_status
        )
        if status not in WORKING_STATES:
            portfolio.remove_working_order(str(order.order_id))
            continue
        filled_quantity = sum(abs(fill.quantity) for fill in fills_by_order_id.get(order.order_id, []))
        if broker_open_order is not None:
            filled_quantity = broker_open_order.filled_quantity
        portfolio.record_submission(
            _intent_from_order_record(order),
            OrderResult(
                order_id=str(order.order_id),
                client_order_id=order.client_order_id,
                symbol=order.symbol,
                direction=order.direction,
                quantity=broker_open_order.quantity if broker_open_order is not None else order.quantity,
                filled_quantity=filled_quantity,
                status=status,
                fill_price=broker_open_order.price if broker_open_order is not None else order.price,
                timestamp=broker_open_order.created_at if broker_open_order is not None else order.updated_at,
                broker_order_id=broker_open_order.broker_order_id
                if broker_open_order is not None
                else order.broker_order_id,
            ),
        )
    return replayed


def map_broker_open_orders(
    sessions: Collection[tuple[UUID, str]],
    orders: list[OrderRecord],
    broker_open_orders: list[BrokerOrder],
) -> dict[UUID, BrokerOrder]:
    """Map the broker's open orders to the persisted working orders of the given sessions.

    ``sessions`` holds the ``(session_id, chain_id)`` pair of every session whose orders are passed. Raises
    ``RuntimeError`` when a persisted working order is missing at the broker, a broker order has no persisted
    order, or an identity does not match. An order whose outcome is not known may be at the broker or not: a broker
    order that matches one by its client order ID or comment token is mapped to it, and none has to be there.
    """
    in_doubt = [order for order in orders if order.status.upper() in IN_DOUBT_STATES and order.client_order_id]
    in_doubt_at_the_broker: dict[UUID, BrokerOrder] = {}
    persisted_by_client_order_id: dict[str, OrderRecord] = {}
    for order in orders:
        if order.status.upper() not in WORKING_STATES:
            continue
        if not order.client_order_id:
            raise RuntimeError("persisted live working order has no client_order_id")
        identity = parse_client_order_id(order.client_order_id)
        if identity is None or (identity.session_id, identity.chain_id) not in sessions:
            raise RuntimeError("persisted live working order cannot be mapped to active session")
        if order.client_order_id in persisted_by_client_order_id:
            raise RuntimeError("duplicate persisted live working order client_order_id")
        persisted_by_client_order_id[order.client_order_id] = order

    # Broker open orders may carry only a comment token (MT5), so they are mapped by the
    # persisted broker_order_id and then verified against the persisted id or its token.
    persisted_by_broker_order_id: dict[str, OrderRecord] = {}
    for persisted in persisted_by_client_order_id.values():
        if not persisted.broker_order_id:
            continue
        if persisted.broker_order_id in persisted_by_broker_order_id:
            raise RuntimeError("duplicate persisted live working order broker_order_id")
        persisted_by_broker_order_id[persisted.broker_order_id] = persisted
    broker_by_broker_order_id: dict[str, BrokerOrder] = {}
    for open_order in broker_open_orders:
        if open_order.broker_order_id in broker_by_broker_order_id:
            raise RuntimeError("duplicate broker open order broker_order_id")
        persisted_order = persisted_by_broker_order_id.get(open_order.broker_order_id)
        if persisted_order is None:
            unknown = next(
                (o for o in in_doubt if matches_client_order_id(open_order.client_order_id, str(o.client_order_id))),
                None,
            )
            if unknown is not None:
                in_doubt_at_the_broker[unknown.order_id] = open_order
                continue
            raise RuntimeError("broker open order has no persisted non-terminal order")
        if not persisted_order.client_order_id or not matches_client_order_id(
            open_order.client_order_id, persisted_order.client_order_id
        ):
            raise RuntimeError("broker open order does not match persisted client_order_id")
        broker_by_broker_order_id[open_order.broker_order_id] = open_order

    missing_orders = [
        order
        for order in persisted_by_client_order_id.values()
        if order.broker_order_id not in broker_by_broker_order_id
    ]
    if missing_orders:
        raise RuntimeError("persisted live working order missing from broker open orders")

    return in_doubt_at_the_broker | {
        persisted_order.order_id: broker_by_broker_order_id[broker_order_id]
        for broker_order_id, persisted_order in persisted_by_broker_order_id.items()
    }


def check_book_exposure(
    positions: Iterable[PositionSnapshot],
    broker_positions: list[BrokerPosition],
    quantity_tolerance: float = _REHYDRATION_QUANTITY_TOLERANCE,
    *,
    skip_symbols: Collection[str] = (),
) -> None:
    """Require matching signed net quantities per symbol, except on ``skip_symbols``.

    The broker can round or recompute the entry price of a net position. What an order in doubt has done to its
    symbol's position is not known, so that symbol cannot be compared.
    """
    differences: dict[str, list[float]] = defaultdict(list)
    for position in positions:
        differences[position.symbol].append(position.quantity)
    for broker_position in broker_positions:
        differences[broker_position.symbol].append(-_signed_quantity(broker_position))

    for symbol, quantities in differences.items():
        if symbol not in skip_symbols and not isclose(fsum(quantities), 0.0, abs_tol=quantity_tolerance):
            raise RuntimeError("broker position quantity differs from persisted exposure")


def _effective_chain_id(chain_config: dict[str, Any], index: int) -> str:
    return str(chain_config.get("chain_id") or f"chain-{index}")


def chains_without(chain_configs: list[dict[str, Any]], chain_id: str) -> list[dict[str, Any]]:
    """Return the chain configs left after removing one chain, each carrying its own chain id.

    A chain saved without a ``chain_id`` is named ``chain-N`` by its 1-based position. Writing that name into the
    kept entries stops a later position from renaming them.
    """
    kept: list[dict[str, Any]] = []
    for index, chain_config in enumerate(chain_configs, start=1):
        effective_id = _effective_chain_id(chain_config, index)
        if effective_id != chain_id:
            kept.append({**chain_config, "chain_id": effective_id})
    return kept


def _deployment_config(schema: Any, *, default_broker: str | None = None) -> dict[str, Any]:
    if isinstance(schema, dict):
        raw = dict(schema)
    elif hasattr(schema, "model_dump"):
        raw = cast("dict[str, Any]", schema.model_dump(mode="json", exclude_none=True))
    else:
        raw = dict(vars(schema))
    if "config_json" in raw and isinstance(raw["config_json"], dict):
        raw = dict(cast("dict[str, Any]", raw["config_json"]))
    mode = deployment_mode(raw)
    broker = raw.get("broker") or default_broker
    if broker is None:
        broker = "phantom"
    result: dict[str, Any] = {
        "mode": mode,
        "broker": str(broker),
    }
    if raw.get("strategy_version_id") is not None:
        result["strategy_version_id"] = str(raw["strategy_version_id"])
    if raw.get("initial_cash") is not None:
        result["initial_cash"] = float(raw["initial_cash"])
    if raw.get("fill_sim_config") is not None:
        result["fill_sim_config"] = raw["fill_sim_config"]
    # A Pro deployment stores its starting cash, risk profile and fill settings here. A request never names the
    # key, so keeping it on every rewrite of a stored config is what stops a rewrite from dropping it.
    if raw.get("deployment_settings") is not None:
        result["deployment_settings"] = raw["deployment_settings"]
    chains = raw.get("chains")
    if chains is not None:
        result["chains"] = [_json_ready_dict(chain) for chain in cast("Iterable[Any]", chains)]
    else:
        chain: dict[str, Any] = {}
        # A shorthand request's params_revision belongs to its one chain, never to the deployment.
        for key in ("strategy_version_id", "initial_cash", "symbol", "interval", "chain_id", "params_revision"):
            if result.get(key) is not None:
                chain[key] = result[key]
            elif raw.get(key) is not None:
                chain[key] = raw[key]
        result["chains"] = [chain]
    return result


def _chain_configs(deployment_config: dict[str, Any]) -> list[dict[str, Any]]:
    chains = deployment_config.get("chains")
    if isinstance(chains, list) and chains:
        return [_json_ready_dict(chain) for chain in chains]
    strategy_id = deployment_config.get("strategy_version_id")
    if strategy_id is None:
        raise ValueError("deployment requires a strategy_version_id or one chain")
    return [{"strategy_version_id": strategy_id, "initial_cash": deployment_config.get("initial_cash")}]


def next_chain_id(chain_configs: list[dict[str, Any]], used_chain_ids: Collection[str]) -> str:
    """Return the ID of the next chain to add: ``chain-N`` with N one more than the highest ``chain-<number>`` used.

    Both the configured chains' IDs (a chain with none is ``chain-<position>``) and the IDs in ``used_chain_ids``,
    every chain ID a session of the deployment ever had, count, so a removed or failed chain's ID is never given again.
    """
    taken = {_effective_chain_id(chain_config, index) for index, chain_config in enumerate(chain_configs, 1)}
    taken.update(str(chain_id) for chain_id in used_chain_ids)
    highest = 0
    for chain_id in taken:
        match = _CHAIN_NUMBER.fullmatch(chain_id)
        if match is not None:
            highest = max(highest, int(match.group(1)))
    number = highest + 1
    while f"chain-{number}" in taken:
        number += 1
    return f"chain-{number}"


async def deployment_session_rows(repository: LiveDeploymentRepository, deployment_id: UUID) -> list[dict[str, Any]]:
    """Return the row of every session the deployment has had, whatever its status."""
    rows: list[dict[str, Any]] = []
    while True:
        page = await repository.list_sessions(deployment_id=deployment_id, limit=_SESSION_PAGE, offset=len(rows))
        rows.extend(page)
        if len(page) < _SESSION_PAGE:
            return rows


def _chain_ids_of(rows: Iterable[Mapping[str, Any]]) -> set[str]:
    return {str(row["chain_id"]) for row in rows if row.get("chain_id") is not None}


async def deployment_chain_ids(repository: LiveDeploymentRepository, deployment_id: UUID) -> set[str]:
    """Return the chain ID of every session the deployment has had, whatever its status."""
    return _chain_ids_of(await deployment_session_rows(repository, deployment_id))


async def deployment_symbols(
    repository: LiveDeploymentRepository, deployment_id: UUID, chain_configs: list[dict[str, Any]]
) -> set[str]:
    """Return the symbols a deployment trades.

    These are the symbol of every session it has had, whatever its status, and of every chain config naming one.
    """
    symbols: set[str] = {str(chain_config["symbol"]) for chain_config in chain_configs if chain_config.get("symbol")}
    offset = 0
    while True:
        page = await repository.list_sessions(deployment_id=deployment_id, limit=_SESSION_PAGE, offset=offset)
        symbols.update(str(row["symbol"]) for row in page)
        if len(page) < _SESSION_PAGE:
            return symbols
        offset += _SESSION_PAGE


def _deployment_capability_keys(deployment_config: dict[str, Any]) -> frozenset[str]:
    chain_count = len(_chain_configs(deployment_config))
    if chain_count <= 1:
        return frozenset()
    if deployment_mode(deployment_config) == "paper":
        return frozenset({"paper_trading_multi"})
    return frozenset({"live_multi_chain"})


def _new_reads() -> dict[str, dict[str, Any]]:
    """Return the empty per-response caches of strategy versions and of validated runs' parameters."""
    return {"strategy": {}, "run": {}}


def _deployment_chain_responses(
    row: dict[str, Any], session_rows: list[dict[str, Any]], warnings_by_chain: dict[str, list[str]]
) -> list[dict[str, Any]]:
    deployment_config = _row_config(row)
    chain_configs = _response_chain_configs(deployment_config)
    sessions_by_chain = _latest_session_by_chain_id(session_rows)
    responses: list[dict[str, Any]] = []
    for index, chain_config in enumerate(chain_configs):
        chain_id = str(chain_config.get("chain_id") or f"chain-{index + 1}")
        session = sessions_by_chain.get(chain_id)
        strategy_version_id = chain_config.get("strategy_version_id") or deployment_config.get("strategy_version_id")
        if strategy_version_id is None and session is not None:
            strategy_version_id = session.get("strategy_version_id")
        responses.append(
            {
                "chain_id": chain_id,
                "strategy_version_id": strategy_version_id,
                "session_id": session.get("id") if session is not None else None,
                "status": str(session.get("status")) if session is not None else str(row["status"]),
                "status_reason": session.get("status_reason") if session is not None else None,
                "initial_cash": chain_config.get("initial_cash", deployment_config.get("initial_cash")),
                "warnings": warnings_by_chain.get(chain_id, []),
            }
        )
    return responses


def _response_chain_configs(deployment_config: dict[str, Any]) -> list[dict[str, Any]]:
    chains = deployment_config.get("chains")
    if isinstance(chains, list) and chains:
        return [_json_ready_dict(chain) for chain in chains]
    strategy_id = deployment_config.get("strategy_version_id")
    if strategy_id is None:
        return []
    chain: dict[str, Any] = {"strategy_version_id": strategy_id}
    if deployment_config.get("initial_cash") is not None:
        chain["initial_cash"] = deployment_config["initial_cash"]
    return [chain]


def _latest_session_by_chain_id(session_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    sessions_by_chain: dict[str, dict[str, Any]] = {}
    for session in session_rows:
        sessions_by_chain.setdefault(str(session.get("chain_id") or ""), session)
    return sessions_by_chain


def _response_mode(row: dict[str, Any], config: dict[str, Any]) -> str:
    if row.get("mode") is not None:
        return str(row["mode"])
    return deployment_mode(config)


def _row_config(row: dict[str, Any]) -> dict[str, Any]:
    config = row.get("config_json")
    if isinstance(config, dict):
        return config
    return {}


def _session_metadata(row: dict[str, Any]) -> dict[str, Any]:
    config = _row_config(row)
    metadata = config.get("runtime_metadata")
    if isinstance(metadata, dict):
        return dict(metadata)
    metadata = config.get("metadata")
    if isinstance(metadata, dict):
        return dict(metadata)
    return {}


def _position_marked_value(position: Any) -> float:
    market_value = float(position.current_price) * float(position.size)
    return market_value if str(position.direction).upper() == "LONG" else -market_value


def _current_drawdown(equity: float, initial_cash: float) -> float:
    if initial_cash <= 0.0:
        return 0.0
    return max(0.0, (initial_cash - equity) / initial_cash)


def _chain_session_id(chain: LiveChain) -> UUID | None:
    try:
        return chain.session_id
    except RuntimeError:
        return None


def _json_ready_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        raw = dict(value)
    elif hasattr(value, "model_dump"):
        raw = cast("dict[str, Any]", value.model_dump(mode="json", exclude_none=True))
    else:
        raw = dict(vars(value))
    return {key: _json_ready(item) for key, item in raw.items() if item is not None}


def _json_ready(value: Any) -> Any:
    if isinstance(value, UUID):
        return str(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json", exclude_none=True)
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    return value


def _first_interval(timeframes: Any) -> str:
    if not timeframes:
        return "M5"
    first = next(iter(timeframes))
    if isinstance(first, int):
        from cadlag_ce.core.domain import timeframe_minutes_to_interval

        return timeframe_minutes_to_interval(first)
    return str(first)


def _staleness_threshold_seconds(chain: LiveChain) -> float:
    interval = str(chain.config.get("interval") or chain.interval)
    multiplier = float(chain.config.get("staleness_multiplier", _DEFAULT_STALENESS_MULTIPLIER))
    if multiplier <= 0.0:
        raise ValueError("staleness_multiplier must be positive")
    return float(interval_to_timeframe_minutes(interval) * 60) * multiplier


def _attr_or_item(source: Any, name: str) -> Any:
    if isinstance(source, dict):
        return source.get(name)
    return getattr(source, name, None)


def _coerce_datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).replace(tzinfo=None)
        except ValueError:
            return None
    return None




def _intent_from_order_record(record: OrderRecord) -> OrderIntent:
    return OrderIntent(
        timestamp=record.timestamp,
        symbol=record.symbol,
        direction=record.direction,
        quantity=record.quantity,
        order_type=record.order_type,
        limit_price=record.limit_price,
        reason="rehydrated_live_order",
        strategy_version=str(record.strategy_version_id),
        tag=record.tag,
        chain_id=record.chain_id,
        metadata={"client_order_id": record.client_order_id, "broker_order_id": record.broker_order_id},
    )


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def open_order_symbols(orders: Iterable[OrderRecord]) -> set[str]:
    """Return the symbols of the orders that work at the broker or whose outcome is not known."""
    return {order.symbol for order in orders if order.status.upper() in WORKING_STATES | IN_DOUBT_STATES}


class _OtherSessions:
    """The net quantity and open orders that a deployment's other sessions hold, read from their records."""

    def __init__(self) -> None:
        self._net: dict[str, float] = {}
        self._open_symbols: set[str] = set()

    def add(self, orders: list[OrderRecord], fills: list[FillRecord]) -> None:
        by_id = {order.order_id: order for order in orders}
        for fill in fills:
            order = by_id.get(fill.order_id)
            if order is None:
                continue
            sign = 1.0 if order.direction.upper() == "BUY" else -1.0
            self._net[order.symbol] = self._net.get(order.symbol, 0.0) + sign * abs(fill.quantity)
        self._open_symbols.update(open_order_symbols(orders))

    def net(self, symbol: str) -> float:
        return self._net.get(symbol, 0.0)

    def trading(self, symbol: str, running_symbols: set[str]) -> bool:
        return symbol in running_symbols or symbol in self._open_symbols


def _session_config(row: Mapping[str, Any]) -> dict[str, Any]:
    config = row.get("config_json")
    if isinstance(config, str):
        config = json.loads(config)
    return dict(config) if isinstance(config, dict) else {}


def _currency_code(value: Any) -> str:
    """Return a reported currency trimmed and in capitals, or an empty string when none is reported."""
    return "" if value is None else str(value).strip().upper()


def broker_account_record(account: Any) -> dict[str, str]:
    """Return a broker account's ID and, when the broker reports them, its currency and kind, as session metadata."""
    record = {"broker_account_id": account_id_of(account)}
    currency = _attr_or_item(account, "currency")
    if currency is not None and str(currency).strip():
        record["broker_account_currency"] = str(currency).strip()
    kind = reported_kind(account)
    if kind is not None:
        record["broker_account_environment"] = kind
    return record


def _missing_account_keys(recorded: Mapping[str, Any], record: Mapping[str, str]) -> dict[str, str]:
    """Return the entries of an account's ``record`` that a session's metadata does not hold."""
    return {key: value for key, value in record.items() if not recorded.get(key)}


def _signed_quantity(position: BrokerPosition) -> float:
    """Return a broker position's quantity, positive for a buy or long side and negative for the other."""
    return abs(position.quantity) if position.side.lower() in {"buy", "long"} else -abs(position.quantity)


def _recorded_account_id(row: Mapping[str, Any]) -> str | None:
    """Return the broker account ID a session recorded when it started, or ``None``."""
    recorded = (_session_config(row).get("runtime_metadata") or {}).get("broker_account_id")
    return None if not recorded else str(recorded)
