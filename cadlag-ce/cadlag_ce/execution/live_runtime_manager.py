# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Application-state manager for CE live and paper runtime sessions."""

from __future__ import annotations

import asyncio
import json
import re
from collections import deque
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

import structlog

from cadlag_ce.core.broker_types import account_refusal, instrument_refusal, lists_symbol
from cadlag_ce.core.domain import (
    FillRecord,
    FillResult,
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
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.adapters.broker_order_adapter import BrokerOrderAdapter
from cadlag_ce.execution.adapters.paper_order_adapter import CurrentBarContext
from cadlag_ce.execution.deployment_binding import (
    adopt_session_parameters,
    moved_parameter_record,
    params_update_pending,
    resume_move_warning,
    session_parameter_warnings,
    stored_parameter_record,
)
from cadlag_ce.execution.live_chain import LiveChain
from cadlag_ce.execution.order_identity import build_client_order_id, parse_client_order_id
from cadlag_ce.execution.portfolio_book import PortfolioBook
from cadlag_ce.execution.risk_engine import RiskEngine
from cadlag_ce.execution.session_close_out import CloseOutContext, close_out_session
from cadlag_ce.execution.strategy_config import adapter_strategy_config
from cadlag_ce.registry.validation_registry import RegisterTradingReportRequest

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Collection, Iterable, Sequence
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
    from cadlag_ce.registry.registry import Registry

__all__ = [
    "LiveRuntimeManager",
    "apply_persisted_orders",
    "chains_without",
    "check_book_exposure",
    "deployment_chain_ids",
    "deployment_symbols",
    "map_broker_open_orders",
    "next_chain_id",
]

logger = structlog.get_logger(__name__)

_TERMINAL_ORDER_STATUSES = frozenset({"FILLED", "CANCELLED", "EXPIRED", "REJECTED"})
_NON_TERMINAL_ORDER_STATUSES = frozenset({"PENDING", "SUBMITTED", "PARTIALLY_FILLED"})
_DEFAULT_STALENESS_MULTIPLIER = 3.0
_SESSION_PAGE = 100
_CHAIN_NUMBER = re.compile(r"chain-(\d+)")
_REHYDRATION_QUANTITY_TOLERANCE = 1e-8
_REHYDRATION_NOTIONAL_TOLERANCE = 1e-6
_ACCOUNT_KEYS = ("broker_account_id", "broker_account_currency")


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
        self._rehydration_quantity_tolerance = _REHYDRATION_QUANTITY_TOLERANCE
        self._rehydration_notional_tolerance = _REHYDRATION_NOTIONAL_TOLERANCE

    @property
    def runtime_alerts(self) -> list[dict[str, Any]]:
        """Return recorded local runtime alerts."""
        return list(self._runtime_alerts)

    async def create_deployment(self, schema: Any) -> UUID:
        """Create one deployment row, start its CE chain, and return the deployment id."""
        deployment_config = _deployment_config(schema, default_broker=self._default_broker)
        chain_configs = _chain_configs(deployment_config)
        if len(chain_configs) != 1:
            return await self._create_multi_chain_deployment(deployment_config, chain_configs)

        chain_config = chain_configs[0]
        if deployment_config["mode"] == "live":
            symbol, order_gateway = await self._binding_resolver.resolve_live_overlap_preflight(
                deployment_config,
                chain_config,
                self._gateway_registry,
            )
            starting_cash = await self._binding_resolver.resolve_starting_cash(deployment_config, chain_config)
            await self._check_live_account(deployment_config, [symbol], order_gateway, starting_cash)

        capability_keys = _deployment_capability_keys(deployment_config)
        if self._deployment_entitlement is not None and capability_keys:
            async with self._repository.pool.acquire() as conn, conn.transaction():
                await self._deployment_entitlement.reserve_chain_capacity(
                    conn,
                    requested_delta=len(chain_configs),
                    capability_keys=capability_keys,
                )
                deployment_id = await self._repository.create_deployment(
                    mode=deployment_config["mode"],
                    broker=deployment_config["broker"],
                    status="STARTING",
                    config_json=deployment_config,
                    conn=conn,
                )
        else:
            deployment_id = await self._repository.create_deployment(
                mode=deployment_config["mode"],
                broker=deployment_config["broker"],
                status="STARTING",
                config_json=deployment_config,
            )
        try:
            await self._start_deployment(deployment_id)
        except Exception:
            await self._mark_deployment_start_failed(deployment_id)
            raise
        return deployment_id

    async def _create_multi_chain_deployment(
        self,
        deployment_config: dict[str, Any],
        chain_configs: list[dict[str, Any]],
    ) -> UUID:
        provider = self._live_deployment_provider(deployment_config)
        if deployment_config["mode"] == "live":
            symbols: list[str] = []
            order_gateway: OrderGateway | None = None
            for chain_config in chain_configs:
                symbol, order_gateway = await self._binding_resolver.resolve_live_overlap_preflight(
                    deployment_config,
                    chain_config,
                    self._gateway_registry,
                )
                symbols.append(symbol)
            if order_gateway is not None:
                # The shared starting cash is the first chain's.
                starting_cash = await self._binding_resolver.resolve_starting_cash(deployment_config, chain_configs[0])
                await self._check_live_account(deployment_config, symbols, order_gateway, starting_cash)

        capability_keys = _deployment_capability_keys(deployment_config)
        if self._deployment_entitlement is not None:
            async with self._repository.pool.acquire() as conn, conn.transaction():
                await self._deployment_entitlement.reserve_chain_capacity(
                    conn,
                    requested_delta=len(chain_configs),
                    capability_keys=capability_keys,
                )
                deployment_id = await self._repository.create_deployment(
                    mode=deployment_config["mode"],
                    broker=deployment_config["broker"],
                    status="STARTING",
                    config_json=deployment_config,
                    conn=conn,
                )
        else:
            deployment_id = await self._repository.create_deployment(
                mode=deployment_config["mode"],
                broker=deployment_config["broker"],
                status="STARTING",
                config_json=deployment_config,
            )

        live_deployment = self._instantiate_live_deployment(
            provider,
            {**deployment_config, "deployment_id": str(deployment_id)},
        )
        try:
            started_deployment_id = await live_deployment.start_session()
        except Exception:
            await self._repository.update_deployment_status(deployment_id, "ERROR")
            raise
        self._register_pro_deployment(deployment_id, live_deployment)
        return UUID(str(started_deployment_id))

    async def _start_deployment(self, deployment_id: UUID) -> UUID:
        deployment_row = await self._repository.get_deployment(deployment_id)
        if deployment_row is None:
            raise KeyError(f"deployment not found: {deployment_id}")
        await self._revalidate_deployment_entitlement(deployment_row)
        chain = await self._build_chain(deployment_row)
        try:
            session_id = await chain.start(defer_activation=True)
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
        except BaseException:
            await self._cancel_unactivated_chain(chain)
            raise
        self._activate_chain(deployment_id, session_id, chain)
        chain.activate()
        self._ensure_watchdog_started()
        return deployment_id

    async def _build_chain(
        self, deployment_row: dict[str, Any], session_row: dict[str, Any] | None = None
    ) -> LiveChain:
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
        runtime_metadata = await self._runtime_metadata_for_chain(chain_config, context)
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

    async def _mark_deployment_start_failed(self, deployment_id: UUID) -> None:
        session_ids = set(self._deployment_sessions.pop(deployment_id, set()))
        with suppress(Exception):
            for session in await self._repository.get_active_sessions(deployment_id):
                session_ids.add(UUID(str(session["id"])))

        for session_id in session_ids:
            chain = self._chains.pop(session_id, None)
            if chain is not None:
                with suppress(Exception):
                    await chain.cancel()
            self._resources_by_session.pop(session_id, None)
            self._order_cache_by_session.pop(session_id, None)
            self._fill_cache_by_session.pop(session_id, None)
            with suppress(Exception):
                await self._repository.update_session_status(session_id, "ERROR")

        with suppress(Exception):
            await self._repository.update_deployment_status(deployment_id, "ERROR")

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
    ) -> None:
        """Refuse a live start or an added live chain that the broker account's state rules out.

        The checks read before anything is written, in this order: an account whose position model is not netting, a
        symbol its broker lists no bars for, a symbol whose profit model is not linear, a symbol the broker quotes in
        another currency than the account's, another deployment's active session on a symbol and the account, a
        position on a symbol that the deployment's own sessions do not own, and starting cash above the account's
        free margin. ``deployment_id`` is the deployment an added chain joins, whose own sessions never count against
        it and are the owners of its positions; a start passes none, so any position refuses. ``starting_cash`` is
        ``None`` for an added chain, which brings none. A position or session refusal raises ``ConflictError``, and a
        position model, unlisted symbol, profit model, currency or cash refusal ``InvalidRequestError``.
        """
        account = await order_gateway.get_account()
        account_id = _account_id_of(account)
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
            owned = await self._owned_net(symbol_owners, symbol, order_gateway)
            # The account may hold less than the sessions own (a position reduced outside the platform); that is no
            # position that no session owns, so only a net beyond the owned one, in the account's direction, refuses.
            beyond = (held - owned) if held > 0 else (owned - held)
            if abs(held) > self._rehydration_quantity_tolerance and beyond > self._rehydration_quantity_tolerance:
                raise ConflictError(
                    f"the broker account holds a net {_plain_amount(held)} on symbol={symbol!r} and the deployment's "
                    f"sessions own {_plain_amount(owned)}"
                )

        if starting_cash is not None:
            margin_free = _attr_or_item(account, "margin_free")
            if margin_free is None:
                raise RuntimeError("broker account free margin is required for live account checks")
            if starting_cash > float(margin_free):
                raise InvalidRequestError(
                    f"starting cash {_plain_amount(starting_cash)} exceeds the broker account's free margin "
                    f"{_plain_amount(float(margin_free))}"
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
            await self._order_persister.reconcile_fills(owner_id, gateway)
            held.add(
                await self._order_persister.get_orders_by_session(owner_id),
                await self._order_persister.get_fills_by_session(owner_id),
            )
        return held.net(symbol)

    async def _resolve_broker_account_id(self, order_gateway: OrderGateway) -> str:
        return _account_id_of(await order_gateway.get_account())

    async def _resolve_broker_account_record(self, order_gateway: OrderGateway) -> dict[str, str]:
        return _account_record(await order_gateway.get_account())

    def _create_current_bar_context(self, mode: str) -> CurrentBarContext | None:
        if mode == "paper":
            return CurrentBarContext()
        return None

    async def _rehydrate_startup_state(
        self,
        deployment_row: dict[str, Any],
        active_sessions: list[dict[str, Any]],
    ) -> None:
        deployment_id = UUID(str(deployment_row["id"]))
        reactivated_count = 0
        own_symbols: set[str] | None = None
        for session_row in active_sessions:
            session_id = UUID(str(session_row["id"]))
            chain = await self._build_chain(deployment_row, session_row)
            try:
                resources = self._resources_by_session[session_id]
                context = resources.context
                broker_open_orders: list[BrokerOrder] = []
                broker_positions: list[BrokerPosition] = []
                if context.order_gateway is not None:
                    await self._order_persister.reconcile_fills(session_id, context.order_gateway)
                    if own_symbols is None:
                        own_symbols = await deployment_symbols(
                            self._repository,
                            deployment_id,
                            _chain_configs(_deployment_config(deployment_row.get("config_json") or deployment_row)),
                        )
                    # The account may hold orders and positions on symbols the deployment does not trade.
                    broker_open_orders = [
                        order for order in await context.order_gateway.get_open_orders() if order.symbol in own_symbols
                    ]
                    broker_positions = [
                        position
                        for position in await context.order_gateway.get_positions()
                        if position.symbol in own_symbols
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
                    self._validate_rehydrated_exposure_mapping(session_row, broker_positions, broker_open_orders)

                start_paused = str(session_row.get("status", "")).upper() == "PAUSED"
                resumed_session_id = await chain.start(start_paused=start_paused, defer_activation=True)
                await self._persist_live_session_account_identity(resumed_session_id, chain)
                mode = _deployment_config(deployment_row.get("config_json") or deployment_row)["mode"]
                record = stored_parameter_record(session_row)
                # A session whose version is now validated on another run keeps its revision and values.
                moved = moved_parameter_record(record, context) if record is not None else None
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
            except BaseException:
                await self._cancel_unactivated_chain(chain, session_id)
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
            snapshot.positions,
            broker_positions,
            self._rehydration_quantity_tolerance,
            self._rehydration_notional_tolerance,
        )

    async def _watchdog_loop(self) -> None:
        self._watchdog_running = True
        while self._watchdog_running:
            await asyncio.sleep(self._watchdog_interval_seconds)
            await self._watchdog_tick()

    async def _watchdog_tick(self) -> None:
        now = datetime.utcnow()
        for session_id, chain in list(self._chains.items()):
            if chain.status != "RUNNING":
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
            if chain.consecutive_stale_checks < self._max_stale_checks:
                continue
            try:
                await chain.pause()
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
        if deployment_config["mode"] == "live":
            symbol, order_gateway = await self._binding_resolver.resolve_live_overlap_preflight(
                deployment_config, new_chain_config, self._gateway_registry
            )
            await self._check_live_account(
                deployment_config, [symbol], order_gateway, None, deployment_id=deployment_id
            )
        new_chain_config["chain_id"] = next_chain_id(
            chain_configs, await deployment_chain_ids(self._repository, deployment_id)
        )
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
                chain_id = str(await live_deployment.add_chain(new_chain_config, conn=conn, defer_activation=True))
                updated_config = _deployment_config(live_deployment.config, default_broker=self._default_broker)
                await self._repository.update_deployment_config(deployment_id, updated_config, conn=conn)
        except BaseException:
            if chain_id is not None and live_deployment is not None:
                with suppress(Exception):
                    await live_deployment.discard_chain(chain_id)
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
        # A removal waits for a resume of the removed chain's session, and then removes the chain that resume left.
        async with self._session_locks_held([] if session_id is None else [session_id]):
            # The deployment may have stopped while the removal waited; a removal sent after the stop is refused.
            current: Any = self._pro_deployments.get(deployment_id)
            if live_deployment is not current:
                raise InvalidStateError(f"multi-chain deployment runtime is not active: {deployment_id}")
            # A second removal that waited behind the first finds the chain gone and closes nothing. A configured
            # chain with no running chain (its session left ERROR) is removed with no close-out too.
            if session_id is not None and chain_id in getattr(live_deployment, "chains", {}):
                await self._close_out_removed_session(deployment_id, live_deployment, session_id)
            # The deployment lock is taken last: an addition in flight finishes before the chain is removed.
            async with self._deployment_lock(deployment_id):
                await live_deployment.remove_chain(chain_id)
                # The deployment's own config, from which a chain added or removed meanwhile is not lost.
                deployment_config = _deployment_config(live_deployment.config, default_broker=self._default_broker)
                await self._repository.update_deployment_config(deployment_id, deployment_config)
                self._register_pro_deployment(deployment_id, live_deployment)

    async def _close_out_removed_session(self, deployment_id: UUID, live_deployment: Any, session_id: UUID) -> None:
        """Close out the session of a chain that is being removed, and refuse if the runtime was cut short meanwhile.

        A refusal leaves the chain configured and its session paused.
        """
        await live_deployment.prepare_close_out_session(session_id)
        results: list[tuple[UUID, Any]] = []
        try:
            results.append((session_id, await live_deployment.close_out_session(session_id)))
        finally:
            self._alert_external_closes(deployment_id, results)
        self._ensure_runtime_kept(deployment_id, pro_deployment=live_deployment)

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

        async with self._session_lock(session_id):
            row = await self._repository.get_session(session_id)
            if row is None:
                raise KeyError(f"session not found: {session_id}")
            self._ensure_session_closable(session_id, row)
            deployment_id = UUID(str(row["deployment_id"]))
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
            await self._close_out_session_without_chain(session_id, row, deployment_id, gateway, bar_source)
        return await self.get_session(session_id)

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
    ) -> None:
        config = _session_config(row)
        interval = config.get("interval")
        if not interval:
            raise InvalidStateError(f"session {session_id} records no interval to read bars on")
        chain_id = str(row["chain_id"])
        strategy_version = str(row["strategy_version_id"])
        persister = self._order_persister
        others = await self._other_sessions_of(deployment_id, session_id, gateway)
        orders = await persister.get_orders_by_session(session_id)
        sequence = [0]
        for order in orders:
            identity = parse_client_order_id(order.client_order_id) if order.client_order_id else None
            if identity is not None and identity.session_id == session_id and identity.chain_id == chain_id:
                sequence[0] = max(sequence[0], identity.sequence)
        # A crash loses at most the order in flight, so the ID after the highest persisted one is looked for too.
        sequence[0] += 1
        book_holder: list[PortfolioBook] = [PortfolioBook(str(session_id), 0.0)]

        async def rebuild() -> None:
            """Record the broker's deals and rebuild the session's book from its records."""
            await persister.reconcile_fills(session_id, gateway)
            book = PortfolioBook(str(session_id), 0.0)
            apply_persisted_orders(
                book,
                await persister.get_orders_by_session(session_id),
                await persister.get_fills_by_session(session_id),
                None,
            )
            book_holder[0] = book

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
            other_net=others.net,
            others_trading=lambda symbol: others.trading(symbol, self._running_symbols(deployment_id, session_id)),
            order_adapter=BrokerOrderAdapter(gateway),
            order_gateway=gateway,
            bar_source=bar_source,
            persister=persister,
            next_client_order_id=next_client_order_id,
            order_counter=lambda: sequence[0],
            refresh_fills=rebuild,
            # The book is rebuilt from the records at every refresh, so it never misses a recorded fill.
            fill_applied=lambda _fill_id: None,
        )
        await rebuild()
        result = await close_out_session(context)
        self._alert_external_closes(deployment_id, [(session_id, result)])

    async def _other_sessions_of(self, deployment_id: UUID, session_id: UUID, gateway: OrderGateway) -> _OtherSessions:
        """Read what the deployment's other sessions hold and have open, from their records, deals recorded first."""
        others = _OtherSessions()
        offset = 0
        while True:
            page = await self._repository.list_sessions(deployment_id=deployment_id, limit=_SESSION_PAGE, offset=offset)
            for other in page:
                other_id = UUID(str(other["id"]))
                if other_id == session_id:
                    continue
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
                    await self._stop_deployment(deployment_id)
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
                pro_deployment.prepare_close_out_session,
                pro_deployment.close_out_session,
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
        chains = {
            session_id: chain
            for session_id in sorted(session_ids)
            if (chain := self._chains.get(session_id)) is not None
        }
        await self._close_out_for_stop(
            deployment_id,
            list(chains),
            lambda session_id: chains[session_id].pause(),
            lambda session_id: chains[session_id].prepare_close_out(),
            lambda session_id: chains[session_id].close_out(others_trading=lambda _symbol: False),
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
        prepare: Callable[[UUID], Awaitable[Any]],
        close_out: Callable[[UUID], Awaitable[Any]],
    ) -> None:
        """Close out every session of a stopping deployment, in two phases, so that no session's coverage is worked
        out while another session can still trade or fill.

        Phase 1 pauses every session first, then cancels each one's open orders and records its fills; phase 2
        closes the sessions out one at a time in session-ID order. Every session is paused before any order is
        cancelled, so a refusal anywhere leaves every session paused. The first refusal propagates. The external
        closes recorded are alerted even when a later session refuses.
        """
        for session_id in session_ids:
            await pause(session_id)
        for session_id in session_ids:
            await prepare(session_id)
        results: list[tuple[UUID, Any]] = []
        try:
            for session_id in session_ids:
                results.append((session_id, await close_out(session_id)))
        finally:
            self._alert_external_closes(deployment_id, results)

    async def pause_session(self, session_id: UUID) -> None:
        async with self._session_lock(session_id):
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
            await self._revalidate_session_entitlement(session_id)
            row = await self._repository.get_session(session_id)
            if row is None:
                raise KeyError(f"session not found: {session_id}")
            before = stored_parameter_record(row)
            pro_deployment = self._pro_deployment_for_session(session_id)
            if pro_deployment is not None:
                result = pro_deployment.resume_session(session_id, params_revision=params_revision)
                if hasattr(result, "__await__"):
                    await result
            else:
                await self._resume_ce_session(session_id, row, params_revision)
            resumed = await self._repository.get_session(session_id)
            if resumed is None:
                raise KeyError(f"session not found: {session_id}")
            response = await self._session_response(resumed, _new_reads())
            move = resume_move_warning(before, stored_parameter_record(resumed))
            if move is not None:
                # The entry belongs to this response alone: nothing stores it and no runtime alert is raised.
                response["warnings"].append(move)
            return response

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
        rebuilt = self._new_chain(runtime_config, context, portfolio, risk_engine, current_bar_context)
        # The book is the old chain's, so the new chain holds the fills the old one applied.
        rebuilt.mark_fills_applied(chain.applied_fill_ids)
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
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            with suppress(asyncio.CancelledError):
                await self._watchdog_task
            self._watchdog_task = None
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

    async def reconcile_on_startup(self) -> None:
        for deployment_row in await self._repository.get_active_deployments():
            deployment_id = UUID(str(deployment_row["id"]))
            # A session in ERROR is not loaded: it stays as it is and raises nothing.
            loaded_sessions = await self._repository.get_active_sessions(deployment_id)
            if not loaded_sessions:
                # Nothing runs for the deployment, and nothing is raised: no session was lost.
                await self._repository.update_deployment_status(deployment_id, "ERROR")
                continue
            recorded_sessions = await self._set_unrecorded_sessions_to_error(deployment_id, loaded_sessions)
            if not recorded_sessions:
                await self._repository.update_deployment_status(deployment_id, "ERROR")
                continue
            try:
                await self._warn_or_revalidate_recovery_entitlement(deployment_row)
                deployment_config = _deployment_config(
                    deployment_row.get("config_json") or deployment_row,
                    default_broker=self._default_broker,
                )
                await self._check_recorded_accounts(deployment_id, deployment_config, recorded_sessions)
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
                    await live_deployment.start_session()
                    self._register_pro_deployment(deployment_id, live_deployment)
                    # The provider moved each of these sessions inside its publication; its alerts follow the commit.
                    for move in getattr(live_deployment, "recovery_moves", ()):
                        self._record_runtime_alert("session_validated_run_moved", **move)
                else:
                    await self._rehydrate_startup_state(deployment_row, recorded_sessions)
            except Exception as exc:
                await self._repository.update_deployment_status(deployment_id, "ERROR")
                for session in loaded_sessions:
                    await self._repository.update_session_status(UUID(str(session["id"])), "ERROR")
                self._record_runtime_alert(
                    "startup_reconciliation_failed",
                    deployment_id=str(deployment_id),
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )

    async def _check_recorded_accounts(
        self, deployment_id: UUID, deployment_config: dict[str, Any], sessions: list[dict[str, Any]]
    ) -> None:
        """Compare each session's recorded broker account with the broker's before recovery builds anything.

        A session recorded on another account raises ``InvalidStateError`` naming both accounts, and nothing is
        written for it. Once every comparison has passed, a session that recorded no account gets the current one
        and a ``session_account_recorded`` runtime alert. A paper deployment reads no account.
        """

        if deployment_config["mode"] != "live":
            return
        gateway, _ = self._binding_resolver.resolve_close_out_sources(deployment_config, self._gateway_registry)
        record = await self._resolve_broker_account_record(gateway)
        account_id = record["broker_account_id"]
        unrecorded: list[dict[str, Any]] = []
        for session in sessions:
            recorded_account_id = _recorded_account_id(session)
            if recorded_account_id is None:
                unrecorded.append(session)
            elif recorded_account_id != account_id:
                raise InvalidStateError(
                    f"session {session['id']} recorded broker account {recorded_account_id!r}, "
                    f"but the deployment's broker is on account {account_id!r}"
                )
        for session in unrecorded:
            session_id = UUID(str(session["id"]))
            await self._repository.update_session_metadata(session_id, dict(record))
            self._record_runtime_alert(
                "session_account_recorded",
                deployment_id=str(deployment_id),
                session_id=str(session_id),
                broker_account_id=account_id,
            )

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
            await self._repository.update_session_status(session_id, "ERROR")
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

    async def _cancel_unactivated_chain(self, chain: LiveChain, session_id: UUID | None = None) -> None:
        session_id = session_id or _chain_session_id(chain)
        with suppress(Exception):
            await chain.abort_initialization()
        if session_id is not None:
            with suppress(Exception):
                await self._repository.update_session_status(session_id, "ERROR")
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
        if self._watchdog_task is not None and not self._watchdog_task.done():
            return
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())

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


def apply_persisted_orders(
    portfolio: PortfolioBook,
    orders: list[OrderRecord],
    fills: list[FillRecord],
    live_open_by_order_id: dict[UUID, BrokerOrder] | None,
) -> set[str]:
    """Replay persisted fills into a book, record its working orders and return the IDs of the fills it replayed.

    ``live_open_by_order_id`` maps persisted order ids to the broker's open orders; pass ``None`` when no broker
    is polled, and every persisted non-terminal order then stays a working order.
    """
    orders_by_id = {order.order_id: order for order in orders}
    fills_by_order_id: dict[UUID, list[FillRecord]] = {}
    replayed: set[str] = set()
    for fill in fills:
        fills_by_order_id.setdefault(fill.order_id, []).append(fill)
        order = orders_by_id.get(fill.order_id)
        if order is None:
            continue
        portfolio.process_fill(_fill_result_from_record(fill, order), _intent_from_order_record(order))
        if fill.broker_fill_id is not None:
            replayed.add(fill.broker_fill_id)

    for order in orders:
        persisted_status = order.status.upper()
        if persisted_status not in _NON_TERMINAL_ORDER_STATUSES:
            portfolio.remove_working_order(str(order.order_id))
            continue
        broker_open_order = None
        if live_open_by_order_id is not None:
            broker_open_order = live_open_by_order_id.get(order.order_id)
            if broker_open_order is None:
                continue
        status = (
            _broker_open_order_status(broker_open_order.status) if broker_open_order is not None else persisted_status
        )
        if status not in _NON_TERMINAL_ORDER_STATUSES:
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
    """Map the broker's open orders to the persisted non-terminal orders of the given sessions.

    ``sessions`` holds the ``(session_id, chain_id)`` pair of every session whose orders are passed. Raises
    ``RuntimeError`` when a persisted working order is missing at the broker, a broker order has no persisted
    order, or an identity does not match.
    """
    persisted_by_client_order_id: dict[str, OrderRecord] = {}
    for order in orders:
        if order.status.upper() not in _NON_TERMINAL_ORDER_STATUSES:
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

    return {
        persisted_order.order_id: broker_by_broker_order_id[broker_order_id]
        for broker_order_id, persisted_order in persisted_by_broker_order_id.items()
    }


def check_book_exposure(
    positions: Iterable[PositionSnapshot],
    broker_positions: list[BrokerPosition],
    quantity_tolerance: float = _REHYDRATION_QUANTITY_TOLERANCE,
    notional_tolerance: float = _REHYDRATION_NOTIONAL_TOLERANCE,
) -> None:
    """Raise ``RuntimeError`` unless the book's positions match the broker's, by symbol and side."""
    expected_quantity_by_key: dict[tuple[str, str], float] = {}
    expected_notional_by_key: dict[tuple[str, str], float] = {}
    for position in positions:
        side = "long" if position.quantity >= 0.0 else "short"
        key = (position.symbol, side)
        expected_quantity_by_key[key] = expected_quantity_by_key.get(key, 0.0) + abs(float(position.quantity))
        expected_notional_by_key[key] = expected_notional_by_key.get(key, 0.0) + abs(
            position.quantity * position.avg_entry_price
        )

    actual_quantity_by_key: dict[tuple[str, str], float] = {}
    actual_notional_by_key: dict[tuple[str, str], float] = {}
    for broker_position in broker_positions:
        side = "long" if broker_position.side.lower() in {"buy", "long"} else "short"
        key = (broker_position.symbol, side)
        actual_quantity_by_key[key] = actual_quantity_by_key.get(key, 0.0) + abs(broker_position.quantity)
        actual_notional_by_key[key] = actual_notional_by_key.get(key, 0.0) + abs(
            broker_position.quantity * broker_position.entry_price
        )

    exposure_keys = set(expected_quantity_by_key) | set(actual_quantity_by_key)
    for exposure_key in exposure_keys:
        quantity_delta = abs(
            expected_quantity_by_key.get(exposure_key, 0.0) - actual_quantity_by_key.get(exposure_key, 0.0)
        )
        if quantity_delta and quantity_delta > quantity_tolerance:
            raise RuntimeError("broker position quantity differs from persisted exposure")
        if (
            abs(expected_notional_by_key.get(exposure_key, 0.0) - actual_notional_by_key.get(exposure_key, 0.0))
            > notional_tolerance
        ):
            raise RuntimeError("broker position notional differs from persisted exposure")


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


async def deployment_chain_ids(repository: LiveDeploymentRepository, deployment_id: UUID) -> set[str]:
    """Return the chain ID of every session the deployment has had, whatever its status."""
    chain_ids: set[str] = set()
    offset = 0
    while True:
        page = await repository.list_sessions(deployment_id=deployment_id, limit=_SESSION_PAGE, offset=offset)
        chain_ids.update(str(row["chain_id"]) for row in page if row.get("chain_id") is not None)
        if len(page) < _SESSION_PAGE:
            return chain_ids
        offset += _SESSION_PAGE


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


def _broker_open_order_status(status: str) -> str:
    normalized = status.strip().lower()
    if normalized in {"partial", "partially_filled", "partially-filled"}:
        return "PARTIALLY_FILLED"
    if normalized in {"pending", "submitted", "accepted", "open", "placed"}:
        return "SUBMITTED"
    return status.upper()


def _intent_from_order_record(record: OrderRecord) -> OrderIntent:
    return OrderIntent(
        timestamp=record.timestamp,
        symbol=record.symbol,
        direction=record.direction,
        quantity=record.quantity,
        order_type=record.order_type,
        limit_price=record.limit_price,
        reason="rehydrated_live_order",
        stop_loss=record.stop_loss,
        strategy_version=str(record.strategy_version_id),
        tag=record.tag,
        chain_id=record.chain_id,
        metadata={"client_order_id": record.client_order_id, "broker_order_id": record.broker_order_id},
    )


def _fill_result_from_record(fill_record: FillRecord, order_record: OrderRecord) -> FillResult:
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


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    return float(value)


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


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
        self._open_symbols.update(
            order.symbol for order in orders if order.status.upper() in _NON_TERMINAL_ORDER_STATUSES
        )

    def net(self, symbol: str) -> float:
        return self._net.get(symbol, 0.0)

    def trading(self, symbol: str, running_symbols: set[str]) -> bool:
        return symbol in running_symbols or symbol in self._open_symbols


def _session_config(row: dict[str, Any]) -> dict[str, Any]:
    config = row.get("config_json")
    if isinstance(config, str):
        config = json.loads(config)
    return dict(config) if isinstance(config, dict) else {}


def _plain_amount(value: float) -> str:
    """Return an amount in full precision and plain notation, so two different amounts never print alike."""
    text = format(Decimal(repr(value + 0.0)), "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _account_id_of(account: Any) -> str:
    """Return the ID of a broker account, which a live account check cannot do without."""
    account_id = _attr_or_item(account, "account_id")
    if account_id is None or str(account_id).strip() == "":
        raise RuntimeError("broker account identity is required for live account checks")
    return str(account_id)


def _currency_code(value: Any) -> str:
    """Return a reported currency trimmed and in capitals, or an empty string when none is reported."""
    return "" if value is None else str(value).strip().upper()


def _account_record(account: Any) -> dict[str, str]:
    """Return a broker account's ID and, when the broker reports one, its currency, as session metadata."""
    record = {"broker_account_id": _account_id_of(account)}
    currency = _attr_or_item(account, "currency")
    if currency is not None and str(currency).strip():
        record["broker_account_currency"] = str(currency).strip()
    return record


def _signed_quantity(position: BrokerPosition) -> float:
    """Return a broker position's quantity, positive for a buy or long side and negative for the other."""
    return abs(position.quantity) if position.side.lower() in {"buy", "long"} else -abs(position.quantity)


def _recorded_account_id(row: dict[str, Any]) -> str | None:
    """Return the broker account ID a session recorded when it started, or ``None``."""
    recorded = (_session_config(row).get("runtime_metadata") or {}).get("broker_account_id")
    return None if not recorded else str(recorded)
