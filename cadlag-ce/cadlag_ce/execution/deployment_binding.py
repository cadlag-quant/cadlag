# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Deployment binding resolution for live and paper runtime chains."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, cast, get_args
from uuid import UUID

from cadlag_ce.core.artifact_hash import (
    STRATEGY_SOURCE_REMEDY,
    compare_recorded_hashes,
    registered_hashes,
    verify_artifact_files,
    verify_strategy_source_hash,
)
from cadlag_ce.core.broker_types import AccountDeclaration, lists_symbol
from cadlag_ce.core.domain import DataSourceType, FillSimConfig, ResolvedBindings, VersionBindings, deployment_mode
from cadlag_ce.core.exceptions import (
    ConflictError,
    InvalidBindingError,
    InvalidRequestError,
    ProFeatureRequiredError,
)
from cadlag_ce.core.parameter_timeline import create_parameter_timeline, normalize_parameters
from cadlag_ce.core.user_code import is_platform_module, stale_user_modules
from cadlag_ce.core.version_binding import (
    check_output_schema_compatibility,
    check_provider_mismatch,
    check_schema_compatibility,
    validate_bindings,
    validate_rule_bindings,
    validate_source_type_compatibility,
)
from cadlag_ce.data.adapters.basic_polling_adapter import BasicPollingAdapter
from cadlag_ce.data.adapters.broker_bar_source import BrokerBarSource
from cadlag_ce.execution.adapters.broker_order_adapter import BrokerOrderAdapter
from cadlag_ce.execution.adapters.paper_order_adapter import CurrentBarContext, PaperOrderAdapter
from cadlag_ce.execution.fill_simulator import FillSimulator
from cadlag_ce.execution.model_runtime import create_model_runtime
from cadlag_ce.execution.order_resolution import require_usable_timeout
from cadlag_ce.execution.rule_engine import create_rule_engine
from cadlag_ce.execution.strategy_adapter import (
    check_strategy_parameters,
    current_strategy_source,
    resolve_adapter_class,
)
from cadlag_ce.execution.strategy_config import resolve_strategy_config
from cadlag_ce.registry.risk_policy import RiskProfile
from cadlag_ce.registry.strategy_registry import (
    PromotionRefusedError,
    data_symbol_refusal,
    promotion_refusal,
    same_parameters,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Collection
    from concurrent.futures import Executor

    import asyncpg

    from cadlag_ce.core.protocols import (
        BarSource,
        DataGateway,
        InputShaper,
        ModelRuntime,
        OrderGateway,
        RuleEngine,
        StrategyAdapter,
    )
    from cadlag_ce.data.data_service import DataService
    from cadlag_ce.data.feature_store import FeatureStore
    from cadlag_ce.data.gateway_registry import GatewayRegistry
    from cadlag_ce.execution.adapters.base import OrderAdapter
    from cadlag_ce.execution.live_deployment_repository import LiveDeploymentRepository
    from cadlag_ce.execution.portfolio_book import PortfolioBook
    from cadlag_ce.registry.audit import AuditLog
    from cadlag_ce.registry.feature_registry import FeatureSetVersion
    from cadlag_ce.registry.model_registry import ModelArtifact
    from cadlag_ce.registry.registry import Registry
    from cadlag_ce.registry.strategy_registry import StrategyVersion

__all__ = [
    "DeploymentBindingResolver",
    "ResolvedChainBootstrap",
    "ResolvedChainContext",
    "ResumeAdmission",
    "adopt_session_parameters",
    "build_parameter_record",
    "moved_parameter_record",
    "params_update_pending",
    "resume_move_warning",
    "session_parameter_warnings",
    "stored_parameter_record",
]

log = logging.getLogger(__name__)


@dataclass
class ResolvedChainBootstrap:
    """Resolved chain dependencies before shared accounting exists."""

    bindings: ResolvedBindings
    strategy_version: StrategyVersion
    runtime: ModelRuntime | None
    rule_engine: RuleEngine | None
    strategy_adapter: StrategyAdapter
    bar_source: BarSource
    order_gateway: OrderGateway | None
    feature_store: FeatureStore
    feature_config: dict[str, Any]
    feature_lookback: int
    parameter_timeline: Any
    risk_profile: RiskProfile
    initial_cash: float
    fill_sim_config: FillSimConfig
    input_shaper: InputShaper | None
    model_config: dict[str, Any] | None
    model_version_id: UUID | None
    admission_rows: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    admission_audits: list[dict[str, Any]] = field(default_factory=list)
    check_params_revision: bool = False
    # Seconds the live broker's requests may take; None for a broker without a configured limit, and for a paper chain.
    broker_timeout: float | None = None


@dataclass
class ResolvedChainContext:
    """Resolved chain dependencies after OrderAdapter composition."""

    bindings: ResolvedBindings
    strategy_version: StrategyVersion
    runtime: ModelRuntime | None
    rule_engine: RuleEngine | None
    strategy_adapter: StrategyAdapter
    bar_source: BarSource
    order_gateway: OrderGateway | None
    feature_store: FeatureStore
    feature_config: dict[str, Any]
    feature_lookback: int
    parameter_timeline: Any
    order_adapter: OrderAdapter
    risk_profile: RiskProfile
    initial_cash: float
    input_shaper: InputShaper | None
    model_config: dict[str, Any] | None
    model_version_id: UUID | None
    admission_rows: list[tuple[str, str, dict[str, Any]]] = field(default_factory=list)
    admission_audits: list[dict[str, Any]] = field(default_factory=list)
    check_params_revision: bool = False
    # Seconds the live broker's requests may take; None for a broker without a configured limit, and for a paper chain.
    broker_timeout: float | None = None


@dataclass
class _ChainAdmission:
    strategy: StrategyVersion
    bindings: ResolvedBindings
    rows: list[tuple[str, str, dict[str, Any]]]
    audits: list[dict[str, Any]]


@dataclass
class ResumeAdmission:
    """What the admission of a resume decided, before anything is written.

    ``record`` is the parameter record the session holds after the resume and ``previous_record`` the one it
    holds now. ``switched`` is true when the resume moves the session to another revision of the version's
    values, and ``moved`` when the version's current validated run is not the one the record names. Exactly one
    of ``context`` (the chain is kept, with its new admission) and ``bootstrap`` (the chain is rebuilt) is set.
    """

    record: dict[str, Any]
    previous_record: dict[str, Any]
    switched: bool
    moved: bool
    context: ResolvedChainContext | None = None
    bootstrap: ResolvedChainBootstrap | None = None

    @property
    def changes_record(self) -> bool:
        """Return whether the publication writes the session's record and its adoption event."""
        return self.switched or self.moved


class DeploymentBindingResolver:
    """Resolve registry bindings and compose live/paper runtime dependencies."""

    def __init__(
        self,
        registry: Registry,
        data_service: DataService,
        input_shaper: InputShaper,
        inference_pool: Executor,
        default_broker: str | None = None,
        configured_brokers: Collection[str] | None = None,
        broker_timeouts: Mapping[str, float] | None = None,
        account_declarations: Mapping[str, AccountDeclaration] | None = None,
    ) -> None:
        """Build the resolver; ``configured_brokers`` names the brokers the platform is configured with.

        A paper chain whose broker is neither the default broker nor in that set is refused. ``None`` means the set
        is not known, and no broker name is refused for being unconfigured. ``broker_timeouts`` holds the request
        timeout, in seconds, of each broker whose configuration has one; one that no wait can be made of is refused.
        ``account_declarations`` holds the account that each broker's configuration declares.
        """
        if registry is None:
            raise ValueError("registry is required")
        if data_service is None:
            raise ValueError("data_service is required")
        if input_shaper is None:
            raise ValueError("input_shaper is required")
        if inference_pool is None:
            raise ValueError("inference_pool is required")
        self._registry = registry
        self._data_service = data_service
        self._input_shaper = input_shaper
        self._inference_pool = inference_pool
        self._default_broker = default_broker
        self._configured_brokers = None if configured_brokers is None else frozenset(configured_brokers)
        self._account_declarations = dict(account_declarations or {})
        self._broker_timeouts = dict(broker_timeouts or {})
        for broker, timeout in self._broker_timeouts.items():
            try:
                require_usable_timeout(timeout)
            except ValueError as exc:
                raise ValueError(f"broker {broker!r}: {exc}") from exc

    async def resolve_chain_bootstrap(
        self,
        deployment_config: Any,
        chain_config: Any,
        gateway_registry: GatewayRegistry,
        *,
        confirm_parameters: bool,
        parameter_record: Mapping[str, Any] | None = None,
    ) -> ResolvedChainBootstrap:
        """Prepare a chain, rejecting unavailable or invalid resolved artifacts.

        A start and an added chain pass ``confirm_parameters=True``: the chain's
        ``params_revision`` must be the strategy version's current one, and must be named
        when the current values differ from the validated run. A recovery passes ``False``
        and the ``parameter_record`` of its session, and builds its timeline from the values
        that record holds. A record together with ``confirm_parameters=True`` raises ``ValueError``.
        """
        if parameter_record is not None and confirm_parameters:
            raise ValueError("a parameter record is passed only by a recovery, which confirms no parameters")
        try:
            return await self._prepare_chain(
                deployment_config,
                chain_config,
                gateway_registry,
                confirm_parameters=confirm_parameters,
                parameter_record=parameter_record,
                recovery=parameter_record is not None,
            )
        except (KeyError, ValueError, OSError) as exc:
            raise InvalidBindingError(f"deployment binding preparation failed: {exc}") from exc

    async def _prepare_chain(
        self,
        deployment_config: Any,
        chain_config: Any,
        gateway_registry: GatewayRegistry,
        *,
        confirm_parameters: bool,
        parameter_record: Mapping[str, Any] | None,
        admission: _ChainAdmission | None = None,
        recovery: bool = False,
    ) -> ResolvedChainBootstrap:
        """Resolve a chain without constructing its OrderAdapter.

        A resume passes the ``admission`` it already read, so that it decides and builds on one read.
        """
        if admission is None:
            admission = await self._read_chain_admission(deployment_config, chain_config, gateway_registry)
        strategy, bindings = admission.strategy, admission.bindings

        _require_recorded_settings(strategy)
        if confirm_parameters:
            _confirm_parameters(strategy, _config_get(chain_config, "params_revision"))


        await asyncio.to_thread(_refuse_stale_user_code)
        adapter_cls = resolve_adapter_class(str(strategy.adapter_class))


        await asyncio.to_thread(_verify_strategy_source, adapter_cls, strategy, bindings.ids)

        values = strategy.selected_params if parameter_record is None else parameter_record["parameters"]
        check_strategy_parameters(adapter_cls, values, recovery=recovery)
        await self._verify_artifact_hashes(bindings)
        risk_profile = bindings.risk_profile
        fill_sim_config = self._resolve_fill_sim_config(deployment_config, risk_profile)
        initial_cash = self._resolve_initial_cash(strategy, chain_config, deployment_config)

        parameter_timeline = (
            bindings.parameter_timeline
            if parameter_record is None
            else create_parameter_timeline(parameter_record["parameters"])
        )
        bindings = replace(
            bindings,
            risk_profile=risk_profile,
            fill_sim_config=fill_sim_config,
            initial_cash=initial_cash,
            parameter_timeline=parameter_timeline,
        )

        runtime: ModelRuntime | None = None
        rule_engine: RuleEngine | None = None
        input_shaper: InputShaper | None = None
        model_config: dict[str, Any] | None = None
        model_version_id: UUID | None = None

        if len(bindings.model_versions) == 1:
            model = bindings.model_versions[0]
            assert bindings.feature_set_version is not None
            runtime = self._load_runtime(model, self._inference_pool, bindings.feature_set_version.feature_schema)
            input_shaper = self._input_shaper
            model_config = _model_config(model)
            model_version_id = _uuid_required(getattr(model, "id", None), field_name="model_version_id")
        else:
            rule_engine = self._resolve_rule_engine(strategy, bindings)

        strategy_adapter = _instantiate_strategy_adapter(strategy)
        bar_source = self._select_bar_source(deployment_config, gateway_registry)
        order_gateway = self._select_order_gateway(deployment_config, gateway_registry)

        return ResolvedChainBootstrap(
            bindings=bindings,
            strategy_version=strategy,
            runtime=runtime,
            rule_engine=rule_engine,
            strategy_adapter=strategy_adapter,
            bar_source=bar_source,
            order_gateway=order_gateway,
            feature_store=self._data_service.feature_store,
            feature_config=dict(bindings.feature_config or {}),
            feature_lookback=int(bindings.feature_lookback),
            parameter_timeline=bindings.parameter_timeline,
            risk_profile=risk_profile,
            initial_cash=initial_cash,
            fill_sim_config=fill_sim_config,
            input_shaper=input_shaper,
            model_config=model_config,
            model_version_id=model_version_id,
            admission_rows=admission.rows,
            admission_audits=admission.audits,
            check_params_revision=confirm_parameters,
            broker_timeout=None if order_gateway is None else self.broker_timeout(deployment_config),
        )

    @staticmethod
    async def _verify_artifact_hashes(bindings: ResolvedBindings) -> None:
        """Refuse a start whose bound files or registry hashes differ from the validated run's record."""

        if bindings.dataset_version is None or bindings.feature_set_version is None:
            raise InvalidBindingError("live/paper deployment requires a bound dataset and feature set")
        current = registered_hashes(bindings.dataset_version, bindings.feature_set_version, bindings.model_versions)
        reason = compare_recorded_hashes(
            bindings.ids,
            {
                "dataset_hash": current.dataset_hash,
                "feature_hash": current.feature_hash,
                "model_hashes": current.model_hashes,
            },
        )
        if reason is not None:
            run_id = getattr(bindings.strategy_version, "validated_bindings_id", None)
            raise InvalidBindingError(f"validated run {run_id} cannot start: {reason}")
        await asyncio.to_thread(
            verify_artifact_files,
            bindings.dataset_version,
            bindings.feature_set_version,
            list(bindings.model_versions),
        )

    async def _read_chain_admission(
        self, deployment_config: Any, chain_config: Any, gateway_registry: GatewayRegistry
    ) -> _ChainAdmission:
        strategy_id = _strategy_version_id(deployment_config, chain_config)
        strategy = await self._registry.strategy.get(str(strategy_id))
        mode = _deployment_mode(deployment_config)

        if self._strategy_target(strategy, mode) == "LIVE" and strategy.status != "LIVE":
            await self._require_promotion_eligible(strategy)
        bindings = await self._resolve_bindings(strategy, self._registry)
        resolve_strategy_config(strategy, bindings.feature_config)
        rows = self._validate_resolved_objects(strategy, bindings)
        await self._require_data_symbol(strategy, bindings)

        await self._require_paper_symbol_bars(strategy, deployment_config, chain_config, gateway_registry)
        if len(bindings.model_versions) > 1:
            raise ProFeatureRequiredError("composite_runtime")
        self._select_order_gateway(deployment_config, gateway_registry)
        audits = await self._validate_sources(strategy, bindings, deployment_config, gateway_registry, rows)
        await asyncio.to_thread(self._data_service.feature_store.require_builders, bindings.feature_config or {})
        return _ChainAdmission(strategy, bindings, rows, audits)

    async def _require_promotion_eligible(self, strategy: StrategyVersion) -> None:
        """Refuse a move into ``LIVE`` for a version whose promotion status is not eligible for it."""
        assert self._registry.validation is not None
        status = await self._registry.validation.get_promotion_status(str(strategy.id))
        if not status.live_eligible:
            raise InvalidBindingError(f"live deployment refused: {promotion_refusal(status)}")

    async def _require_data_symbol(self, strategy: StrategyVersion, bindings: ResolvedBindings) -> None:
        """Refuse a version whose validated run is bound to data of a symbol it neither trades nor lists."""
        dataset = bindings.dataset_version
        assert dataset is not None
        assert self._registry.dataset is not None
        family = await self._registry.dataset.get_dataset(str(dataset.dataset_id))
        refusal = data_symbol_refusal(strategy, family.symbol)
        if refusal is not None:
            raise InvalidBindingError(f"deployment refused: {refusal}")

    async def _require_paper_symbol_bars(
        self,
        strategy: StrategyVersion,
        deployment_config: Any,
        chain_config: Any,
        gateway_registry: GatewayRegistry,
    ) -> None:
        """Refuse a paper chain whose broker cannot give its symbol bars.

        The broker is the deployment's, else the default one; with neither, the chain reads the stored bars and
        nothing is asked. A broker with a data gateway is asked to list the chain's symbol, and refuses only when
        that call succeeds and returns no instrument of the symbol; any broker error, such as an unreachable bridge
        or a terminal that is not running, says only that the broker cannot be asked and refuses nothing. A broker
        with no data gateway refuses only when it is neither the default broker nor a configured one, so a
        configured broker that is disabled or failed to connect keeps the stored bars.
        """
        if _deployment_mode(deployment_config) != "paper":
            return
        broker = _broker_id(deployment_config, self._default_broker)
        if broker is None:
            return
        gateway = self._select_data_gateway(deployment_config, gateway_registry)
        if gateway is None:
            if (
                self._configured_brokers is not None
                and broker != self._default_broker
                and broker not in self._configured_brokers
            ):
                configured = ", ".join(sorted(self._configured_brokers)) or "none"
                raise InvalidBindingError(
                    f"paper deployment refused: broker {broker!r} is not configured (configured brokers: {configured})"
                )
            return
        symbol = str(_config_get(chain_config, "symbol") or strategy.symbol)
        if await lists_symbol(gateway, symbol) is False:
            raise InvalidBindingError(
                f"paper deployment refused: broker {broker!r} lists no symbol {symbol!r}, so it cannot give the "
                "strategy's bars; start on a broker that lists the symbol"
            )

    async def admit_resume(
        self,
        previous: ResolvedChainContext,
        deployment_config: Any,
        chain_config: Any,
        gateway_registry: GatewayRegistry,
        *,
        record: Mapping[str, Any],
        params_revision: int | None,
    ) -> ResumeAdmission:
        """Decide a resume of a paused session before anything is written.

        The session keeps the revision and values of its ``record``, whatever the version holds now. A
        ``params_revision`` that is named must be the version's current one, even when it is the record's, and
        switches the session to the version's current values. The chain is kept, reading no file, when none of
        the inputs it was built from changed, and is rebuilt on the current validated run, with a start's file
        checks, otherwise. A revision is read from no chain config.
        """

        try:
            admission = await self._read_chain_admission(deployment_config, chain_config, gateway_registry)
            strategy = admission.strategy
            _require_recorded_settings(strategy)
            if params_revision is not None:
                _confirm_parameters(strategy, params_revision)
            previous_record = dict(record)
            switched = params_revision is not None and params_revision != int(record["params_revision"])
            current_run = str(strategy.validated_bindings_id)
            moved = str(record["validated_bindings_id"]) != current_run
            if switched:
                resumed = _strategy_record(strategy)
            else:
                resumed = {
                    "params_revision": record["params_revision"],
                    "parameters": record["parameters"],
                    "validated_bindings_id": current_run,
                }
            check_params_revision = params_revision is not None
            if (
                _same_resume_inputs(previous.admission_rows, admission.rows)
                and previous.bindings.ids.strategy_source_hash == admission.bindings.ids.strategy_source_hash
            ):
                if switched:
                    # The values are checked as a timeline here, so the swap after the commit cannot refuse them. A
                    # rebuilt chain checks them in _prepare_chain, after the user code the server holds is compared.
                    create_parameter_timeline(resumed["parameters"])
                    check_strategy_parameters(resolve_adapter_class(str(strategy.adapter_class)), resumed["parameters"])
                context = replace(
                    previous,
                    strategy_version=strategy,
                    admission_rows=admission.rows,
                    admission_audits=admission.audits,
                    check_params_revision=check_params_revision,
                    bindings=replace(
                        admission.bindings,
                        parameter_timeline=previous.parameter_timeline,
                        fill_sim_config=previous.bindings.fill_sim_config,
                        initial_cash=previous.bindings.initial_cash,
                    ),
                )
                return ResumeAdmission(resumed, previous_record, switched, moved, context=context)
            bootstrap = await self._prepare_chain(
                deployment_config,
                chain_config,
                gateway_registry,
                confirm_parameters=False,
                parameter_record=resumed,
                admission=admission,
            )
            bootstrap.check_params_revision = check_params_revision
            return ResumeAdmission(resumed, previous_record, switched, moved, bootstrap=bootstrap)
        except (KeyError, ValueError, OSError) as exc:
            raise InvalidBindingError(f"deployment binding preparation failed: {exc}") from exc

    async def resolve_live_overlap_preflight(
        self,
        deployment_config: Any,
        chain_config: Any,
        gateway_registry: GatewayRegistry,
    ) -> tuple[str, OrderGateway]:
        """Resolve broker account preflight inputs without lifecycle changes.

        Raises ``InvalidBindingError`` when a chain that names no symbol has a strategy version that does not exist.
        """
        if _deployment_mode(deployment_config) != "live":
            raise ValueError("live overlap preflight requires live mode")
        order_gateway = self._select_order_gateway(deployment_config, gateway_registry)
        if order_gateway is None:
            raise InvalidBindingError("live deployment requires an order gateway")
        symbol = _config_get(chain_config, "symbol")
        if symbol is None:
            try:
                strategy_id = _strategy_version_id(deployment_config, chain_config)
                strategy = await self._registry.strategy.get(str(strategy_id))
            except (KeyError, ValueError) as exc:
                raise InvalidBindingError(f"deployment binding preparation failed: {exc}") from exc
            symbol = getattr(strategy, "symbol", None)
        if symbol is None or str(symbol).strip() == "":
            raise InvalidBindingError("live overlap check requires a symbol")
        return str(symbol), order_gateway

    async def resolve_starting_cash(self, deployment_config: Any, chain_config: Any) -> float:
        """Return the starting cash a start resolves for the chain: its own, the deployment's, the strategy's, or 5000.

        The strategy version is read only when neither config names a starting cash. Raises ``InvalidBindingError``
        when that strategy version does not exist.
        """
        strategy: StrategyVersion | None = None
        if _config_get(chain_config, "initial_cash") is None and _config_get(deployment_config, "initial_cash") is None:
            try:
                strategy = await self._registry.strategy.get(str(_strategy_version_id(deployment_config, chain_config)))
            except (KeyError, ValueError) as exc:
                raise InvalidBindingError(f"deployment binding preparation failed: {exc}") from exc
        return self._resolve_initial_cash(strategy, chain_config, deployment_config)

    def resolve_close_out_sources(
        self, deployment_config: Any, gateway_registry: GatewayRegistry
    ) -> tuple[OrderGateway, BarSource]:
        """Return the live broker's order gateway and bar source for a close-out that has no chain.

        Raises ``InvalidBindingError`` for a paper config or a broker with no order gateway.
        """
        order_gateway = self._select_order_gateway(deployment_config, gateway_registry)
        if order_gateway is None:
            raise InvalidBindingError("a close-out of positions at a broker requires a live deployment")
        return order_gateway, self._select_bar_source(deployment_config, gateway_registry)

    def broker_timeout(self, deployment_config: Any) -> float | None:
        """Return the request timeout, in seconds, of the deployment's broker, or ``None`` when it has none."""
        broker = _broker_id(deployment_config, self._default_broker)
        return None if broker is None else self._broker_timeouts.get(broker)


    def account_declaration(self, deployment_config: Any) -> AccountDeclaration:
        """Return the account that the configuration of the deployment's broker declares; no key set when it has none."""
        broker = _broker_id(deployment_config, self._default_broker)
        return self._account_declarations.get(broker or "", AccountDeclaration())

    def compose_order_adapter(
        self,
        bootstrap: ResolvedChainBootstrap,
        deployment_config: Any,
        portfolio: PortfolioBook,
        current_bar_context: CurrentBarContext | None = None,
    ) -> OrderAdapter:
        """Compose the concrete live or paper order adapter."""
        return self._compose_order_adapter(bootstrap, deployment_config, portfolio, current_bar_context)

    def build_chain_context(
        self,
        bootstrap: ResolvedChainBootstrap,
        order_adapter: OrderAdapter,
    ) -> ResolvedChainContext:
        """Combine bootstrap dependencies with the concrete order adapter."""
        return ResolvedChainContext(
            bindings=bootstrap.bindings,
            strategy_version=bootstrap.strategy_version,
            runtime=bootstrap.runtime,
            rule_engine=bootstrap.rule_engine,
            strategy_adapter=bootstrap.strategy_adapter,
            bar_source=bootstrap.bar_source,
            order_gateway=bootstrap.order_gateway,
            feature_store=bootstrap.feature_store,
            feature_config=bootstrap.feature_config,
            feature_lookback=bootstrap.feature_lookback,
            parameter_timeline=bootstrap.parameter_timeline,
            order_adapter=order_adapter,
            risk_profile=bootstrap.risk_profile,
            initial_cash=bootstrap.initial_cash,
            input_shaper=bootstrap.input_shaper,
            model_config=bootstrap.model_config,
            model_version_id=bootstrap.model_version_id,
            admission_rows=bootstrap.admission_rows,
            admission_audits=bootstrap.admission_audits,
            check_params_revision=bootstrap.check_params_revision,
            broker_timeout=bootstrap.broker_timeout,
        )

    @staticmethod
    def _strategy_target(strategy: StrategyVersion, mode: str) -> str:
        current = str(strategy.status)
        if current not in {"VALIDATED", "PAPER_TRADING", "LIVE"}:
            raise InvalidBindingError(f"{mode} deployment requires strategy status >= VALIDATED, got {current!r}")
        if mode == "paper":
            return "PAPER_TRADING" if current == "VALIDATED" else current
        if mode == "live":
            return "LIVE"
        raise ValueError("mode must be 'live' or 'paper'")

    def _validate_resolved_objects(
        self, strategy: StrategyVersion, bindings: ResolvedBindings
    ) -> list[tuple[str, str, dict[str, Any]]]:
        if strategy.model_versions:
            validate_bindings(bindings.ids, promotion_grade=True)
        else:
            validate_rule_bindings(bindings.ids)
            if bindings.model_versions:
                raise InvalidBindingError("rule strategy cannot bind ML models")
        if sorted(model.version_tag for model in bindings.model_versions) != sorted(strategy.model_versions):
            raise InvalidBindingError("validated model selection does not match strategy model versions")
        feature = bindings.feature_set_version
        dataset = bindings.dataset_version
        if feature is None or feature.status != "MATERIALIZED":
            raise InvalidBindingError("live/paper deployment requires feature status MATERIALIZED")
        if dataset is None or dataset.status != "FROZEN":
            raise InvalidBindingError("live/paper deployment requires dataset status FROZEN")
        if str(feature.id) != str(bindings.ids.feature_set_version_id) or str(dataset.id) != str(
            bindings.ids.dataset_version_id
        ):
            raise InvalidBindingError("resolved artifact identity does not match validated binding")
        if str(bindings.risk_profile.id) != str(bindings.ids.risk_profile_id):
            raise InvalidBindingError("resolved risk identity does not match validated binding")
        if str(feature.dataset_version_id) != str(dataset.id):
            raise InvalidBindingError("dataset/feature lineage mismatch")
        rows = [
            _snapshot(
                "strategy_versions",
                strategy,
                "model_versions",
                "status",
                "validated_bindings_id",
                "adapter_class",
                "selected_params",
                "expected_output_schema",
                "data_source_requirements",
                "symbol",
                "timeframes",
                "risk_profile_id",
                "initial_cash",
            ),
            _snapshot(
                "feature_set_versions",
                feature,
                "status",
                "feature_schema",
                "dataset_version_id",
                "definition_id",
                "content_hash",
            ),
            _snapshot(
                "dataset_versions", dataset, "status", "dataset_type", "source_providers", "storage_uri", "content_hash"
            ),
        ]
        rows.append(
            (
                "feature_set_definitions",
                str(feature.definition_id),
                {"feature_config": bindings.feature_config, "feature_lookback": bindings.feature_lookback},
            )
        )
        risk = bindings.risk_profile
        rows.append(
            _snapshot(
                "risk_profiles",
                risk,
                "max_drawdown",
                "max_position_count",
                "max_exposure_symbol",
                "sizing_method",
                "risk_per_trade",
                "max_daily_loss",
                "max_consec_losses",
                "fill_sim_config",
                "custom_rules",
            )
        )
        for model in bindings.model_versions:
            if model.status not in {"VALIDATED", "DEPLOYED"}:
                raise InvalidBindingError("live/paper deployment requires model status VALIDATED or DEPLOYED")
            schema = _feature_schema_from_model(model)
            result = check_schema_compatibility(_schema_columns(schema), _schema_columns(feature.feature_schema or {}))
            if not result.compatible:
                raise InvalidBindingError(result.summary)
            rows.append(
                _snapshot(
                    "model_artifacts",
                    model,
                    "status",
                    "version_tag",
                    "framework",
                    "model_path",
                    "model_file",
                    "config_json",
                    "feature_hash",
                    "model_hash",
                )
            )
        return rows

    async def _validate_sources(
        self,
        strategy: StrategyVersion,
        bindings: ResolvedBindings,
        config: Any,
        gateways: GatewayRegistry,
        rows: list[tuple[str, str, dict[str, Any]]],
    ) -> list[dict[str, Any]]:
        model_types: set[DataSourceType] = set()
        for model in bindings.model_versions:
            training_ids = _model_config(model).get("training_dataset_version_ids") or []
            if not training_ids:
                raise InvalidBindingError("validated model requires non-empty training_dataset_version_ids")
            for dataset_id in training_ids:
                assert self._registry.dataset is not None
                dataset = await self._registry.dataset.resolve_version(str(dataset_id))
                if dataset.status != "FROZEN":
                    raise InvalidBindingError("model training dataset must be FROZEN")
                model_types.add(_source_type(dataset.dataset_type))
                rows.append(_snapshot("dataset_versions", dataset, "status", "dataset_type", "source_providers"))
            pool = getattr(self._registry, "pool", None)
            if pool is not None:
                async with pool.acquire() as conn:
                    signature = await conn.fetchrow(
                        "SELECT * FROM model_signatures WHERE model_id = $1::uuid", UUID(str(model.id))
                    )
                output = _decode(signature["output_schema"]) if signature is not None else None
                if signature is not None:
                    rows.append(("model_signatures", str(signature["id"]), {"output_schema": output}))
            else:
                output = _model_config(model).get(
                    "output_schema", {"output_dims": _model_config(model).get("output_dims")}
                )
            result = check_output_schema_compatibility(output, strategy.expected_output_schema)
            if not result.compatible:
                raise InvalidBindingError(result.summary)
        strategy_types = frozenset(_source_type(req["source_type"]) for req in strategy.data_source_requirements)
        broker = _broker_id(config, self._default_broker)
        gateway = self._select_data_gateway(config, gateways)
        supported = (
            gateway.get_capabilities().supported_source_types
            if gateway is not None
            else frozenset({_source_type("ohlcv")})
        )
        validate_source_type_compatibility(frozenset(model_types), strategy_types, frozenset(supported))
        assert bindings.dataset_version is not None
        providers = set(bindings.dataset_version.source_providers)
        provider = gateways.get_provider_type(broker) if gateway is not None and broker is not None else "questdb"
        if providers and check_provider_mismatch(providers, provider):
            return [
                {
                    "entity_type": "strategy_version",
                    "entity_id": str(strategy.id),
                    "action": "deployment_provider_mismatch",
                    "metadata": {"validation_providers": sorted(providers), "deployment_provider": provider},
                }
            ]
        return []

    @asynccontextmanager
    async def publication(
        self, contexts: list[ResolvedChainContext], mode: str, *, conn: asyncpg.Connection | None = None
    ) -> AsyncIterator[asyncpg.Connection]:
        """Lock prepared inputs and atomically publish one initialized attempt."""
        if conn is None:
            async with self._registry.pool.acquire() as owned, owned.transaction():
                await self._publish(contexts, mode, owned)
                yield owned
        else:
            if not conn.is_in_transaction():
                raise ValueError("admission publication requires an active transaction")
            async with conn.transaction():
                await self._publish(contexts, mode, conn)
                yield conn

    async def _publish(self, contexts: list[ResolvedChainContext], mode: str, conn: asyncpg.Connection) -> None:
        # Lock every input before any mutation. PostgreSQL row locks also cover
        # writers that do not use this resolver. A stale prepared attempt fails.
        await conn.execute("SET LOCAL lock_timeout = '5s'")
        for context in contexts:
            payload = await conn.fetchval(
                "SELECT bindings_json FROM backtest_results WHERE run_id = $1::uuid FOR SHARE",
                UUID(str(context.strategy_version.validated_bindings_id)),
            )
            if payload is None:
                raise InvalidBindingError("validated binding record disappeared")
            current_ids = VersionBindings.model_validate(_decode(payload))
            if current_ids.dataset_version_id is None and not context.bindings.model_versions:
                current_ids = current_ids.model_copy(
                    update={"dataset_version_id": context.bindings.ids.dataset_version_id}
                )
            if current_ids != context.bindings.ids:
                raise InvalidBindingError("validated bindings changed during initialization")
        snapshots = [row for context in contexts for row in context.admission_rows]
        statuses: dict[tuple[str, str], str] = {}
        # Match StrategyRegistry.update_status: strategies before their bound
        # models. A writer arriving between row locks must serialize, not deadlock.
        for table, identity, expected in sorted(
            snapshots, key=lambda item: (item[0] != "strategy_versions", item[0], item[1])
        ):
            row = await conn.fetchrow(f"SELECT * FROM {table} WHERE id = $1::uuid FOR UPDATE", UUID(identity))
            if row is not None and table == "strategy_versions":

                _require_prepared_revision(identity, int(row["params_revision"]), contexts)
            if row is None or not _matches_admission_row(table, expected, row):
                raise InvalidBindingError(f"deployment input changed during initialization: {table}/{identity}")
            if table in {"strategy_versions", "model_artifacts"}:
                statuses[table, identity] = row["status"]

        # Another start may have promoted these inputs. Use the locked state and each promotion
        # made here so that several chains using the same version publish the change just once.
        for context in contexts:
            for model in context.bindings.model_versions:
                model_id = str(model.id)
                if statuses["model_artifacts", model_id] == "VALIDATED":
                    assert self._registry.model is not None
                    await self._registry.model.update_status(
                        model_id, "DEPLOYED", reason="deployment admission", conn=conn
                    )
                    statuses["model_artifacts", model_id] = "DEPLOYED"
            strategy = context.strategy_version
            strategy_id = str(strategy.id)
            current = statuses["strategy_versions", strategy_id]
            target = self._strategy_target(replace(strategy, status=current), mode)
            if target != current:
                try:
                    await self._registry.strategy.update_status(
                        strategy_id, target, reason="deployment admission", conn=conn
                    )
                except PromotionRefusedError as exc:
                    # The locked read found what admission did not, such as a leakage finding filed in between.
                    raise InvalidBindingError(f"live deployment refused: {exc.refusal}") from exc
                statuses["strategy_versions", strategy_id] = target
            for event in context.admission_audits:
                await self._registry.audit.log(**event, conn=conn)

    async def _resolve_bindings(self, strategy_version: StrategyVersion, registry: Registry) -> ResolvedBindings:
        validated_bindings_id = getattr(strategy_version, "validated_bindings_id", None)
        if validated_bindings_id is None:
            raise InvalidBindingError("strategy_version.validated_bindings_id is required for live/paper deployment")

        ids = await self._load_validated_binding_ids(registry, str(validated_bindings_id))
        strategy_id = _uuid_required(getattr(strategy_version, "id", None), field_name="strategy_version_id")
        if strategy_version.model_versions:
            validate_bindings(ids, promotion_grade=True)
        else:
            validate_rule_bindings(ids)
        if ids.strategy_version_id != strategy_id:
            raise InvalidBindingError("validated binding strategy_version_id does not match deployment strategy")

        model_registry = registry.model
        if model_registry is None:
            if ids.model_version_ids:
                raise InvalidBindingError("model registry is required for ML live/paper bindings")
            models: list[ModelArtifact] = []
        else:
            models = [await model_registry.get(str(model_id)) for model_id in ids.model_version_ids]
        feature_set_version: FeatureSetVersion | None = None
        dataset_version: Any | None = None
        feature_config: dict[str, Any] | None = None
        feature_lookback = 0

        feature_registry = registry.feature
        if ids.feature_set_version_id is not None and feature_registry is not None:
            feature_set_version = await feature_registry.resolve_version(str(ids.feature_set_version_id))
            definition = await feature_registry.get_definition(str(feature_set_version.definition_id))
            feature_config = dict(definition.feature_config)
            feature_lookback = int(definition.feature_lookback)
            if ids.dataset_version_id is None and getattr(feature_set_version, "dataset_version_id", None) is not None:
                ids = ids.model_copy(
                    update={"dataset_version_id": _uuid_or_none(feature_set_version.dataset_version_id)}
                )

        dataset_registry = registry.dataset
        if ids.dataset_version_id is not None and dataset_registry is not None:
            dataset_version = await dataset_registry.resolve_version(str(ids.dataset_version_id))

        if ids.risk_profile_id is None:
            risk_profile = await self._resolve_risk_profile(strategy_version, registry)
            ids = ids.model_copy(update={"risk_profile_id": _uuid_or_none(getattr(risk_profile, "id", None))})
        else:
            risk_registry = registry.risk
            if risk_registry is None:
                raise InvalidBindingError("risk registry is required for live/paper bindings")
            risk_profile = await risk_registry.get(str(ids.risk_profile_id))

        fill_sim_config = self._fill_sim_config_from_risk(risk_profile)
        initial_cash = float(getattr(strategy_version, "initial_cash", 5000.0) or 5000.0)
        parameter_timeline = create_parameter_timeline(getattr(strategy_version, "selected_params", None))

        return ResolvedBindings(
            ids=ids,
            strategy_version=strategy_version,
            model_versions=models,
            risk_profile=risk_profile,
            fill_sim_config=fill_sim_config,
            parameter_timeline=parameter_timeline,
            initial_cash=initial_cash,
            dataset_version=dataset_version,
            feature_set_version=feature_set_version,
            feature_config=feature_config,
            feature_lookback=feature_lookback,
        )

    async def _resolve_risk_profile(self, strategy_version: StrategyVersion, registry: Registry) -> RiskProfile:
        risk_profile_id = getattr(strategy_version, "risk_profile_id", None)
        risk_registry = registry.risk
        if risk_profile_id is not None and risk_registry is not None:
            return await risk_registry.get(str(risk_profile_id))
        if risk_registry is not None:
            return await risk_registry.get_active("default")
        return RiskProfile(name="default")

    def _resolve_initial_cash(
        self, strategy_version: StrategyVersion | None, chain_config: Any, deployment_config: Any
    ) -> float:
        chain_cash = _config_get(chain_config, "initial_cash")
        if chain_cash is not None:
            return float(chain_cash)
        deployment_cash = _config_get(deployment_config, "initial_cash")
        if deployment_cash is not None:
            return float(deployment_cash)
        strategy_cash = getattr(strategy_version, "initial_cash", None)
        if strategy_cash is not None:
            return float(strategy_cash)
        return 5000.0

    def _load_runtime(
        self, model_artifact: ModelArtifact, inference_pool: Executor, feature_schema: dict[str, Any] | None
    ) -> ModelRuntime:
        _ = inference_pool
        runtime = create_model_runtime(str(model_artifact.framework))
        runtime.load(model_artifact)
        result = runtime.validate_schema(feature_schema or {})
        if not result.compatible:
            raise InvalidBindingError(result.summary)
        return runtime

    def _resolve_rule_engine(self, strategy_version: StrategyVersion, bindings: ResolvedBindings) -> RuleEngine | None:
        if not self._is_rule_based_strategy(strategy_version, bindings):
            return None
        engine = create_rule_engine()
        engine.load(resolve_strategy_config(strategy_version, bindings.feature_config))
        return engine

    def _is_rule_based_strategy(self, strategy_version: StrategyVersion, bindings: ResolvedBindings) -> bool:
        _ = strategy_version
        return not bindings.model_versions and bindings.ids.is_rule_bound()

    def _select_bar_source(self, deployment_config: Any, gateway_registry: GatewayRegistry) -> BarSource:
        broker = _broker_id(deployment_config, self._default_broker)
        if broker is not None and self._select_data_gateway(deployment_config, gateway_registry) is not None:
            return cast("BarSource", BrokerBarSource(broker, gateway_registry))
        return cast("BarSource", BasicPollingAdapter(self._data_service.query))

    def _select_data_gateway(self, deployment_config: Any, gateway_registry: GatewayRegistry) -> DataGateway | None:
        broker = _broker_id(deployment_config, self._default_broker)
        if broker is not None:
            try:
                return gateway_registry.get_data(broker)
            except KeyError:
                pass
        return None

    def _select_order_gateway(self, deployment_config: Any, gateway_registry: GatewayRegistry) -> OrderGateway | None:
        if _deployment_mode(deployment_config) == "paper":
            return None
        broker = _broker_id(deployment_config, self._default_broker)
        if broker is None:
            raise InvalidBindingError("live deployment requires a broker")
        try:
            return gateway_registry.get_order(broker)
        except KeyError as exc:
            raise InvalidBindingError(f"order gateway not registered for broker {broker!r}") from exc

    def _compose_order_adapter(
        self,
        bootstrap: ResolvedChainBootstrap,
        deployment_config: Any,
        portfolio: PortfolioBook,
        current_bar_context: CurrentBarContext | None = None,
    ) -> OrderAdapter:
        mode = _deployment_mode(deployment_config)
        if mode == "paper":
            if current_bar_context is None:
                raise ValueError("paper order adapter requires a shared current bar context")
            return PaperOrderAdapter(FillSimulator(bootstrap.fill_sim_config), portfolio, current_bar_context)
        if bootstrap.order_gateway is None:
            raise InvalidBindingError("live order adapter requires a resolved order gateway")
        return BrokerOrderAdapter(bootstrap.order_gateway, declaration=self.account_declaration(deployment_config))

    async def recorded_run_parameters(self, run_id: str) -> dict[str, Any] | None:
        """Return the parameters a validated run recorded, or ``None`` when it recorded none or no longer exists."""
        pool = getattr(self._registry, "pool", None)
        if pool is None:
            raise InvalidBindingError("registry cannot load validated run settings")
        async with pool.acquire() as conn:
            row = await conn.fetchrow("SELECT run_settings FROM backtest_results WHERE run_id = $1::uuid", run_id)
        if row is None or row["run_settings"] is None:
            return None
        settings = _decode(row["run_settings"])
        parameters = settings.get("parameters") if isinstance(settings, dict) else None
        return dict(parameters) if isinstance(parameters, dict) else None

    async def _load_validated_binding_ids(self, registry: Registry, run_id: str) -> VersionBindings:
        custom_loader = getattr(registry, "resolve_validated_bindings", None)
        if custom_loader is not None:
            loaded = await custom_loader(run_id)
            if isinstance(loaded, VersionBindings):
                return loaded
            if isinstance(loaded, dict):
                return VersionBindings.model_validate(loaded)

        pool = getattr(registry, "pool", None)
        if pool is None:
            raise InvalidBindingError("registry cannot load validated bindings")
        async with pool.acquire() as conn:
            row = await conn.fetchrow("SELECT bindings_json FROM backtest_results WHERE run_id = $1::uuid", run_id)
        if row is None:
            raise InvalidBindingError(f"validated bindings result not found: {run_id}")
        payload = row["bindings_json"]
        if isinstance(payload, str):
            payload = json.loads(payload)
        return VersionBindings.model_validate(payload)

    def _resolve_fill_sim_config(self, deployment_config: Any, risk_profile: RiskProfile) -> FillSimConfig:
        config = _config_get(deployment_config, "fill_sim_config")
        if isinstance(config, FillSimConfig):
            return config
        if isinstance(config, dict):
            return FillSimConfig.model_validate(config)
        return self._fill_sim_config_from_risk(risk_profile)

    @staticmethod
    def _fill_sim_config_from_risk(risk_profile: RiskProfile) -> FillSimConfig:
        risk_fill_config = getattr(risk_profile, "fill_sim_config", None)
        if isinstance(risk_fill_config, FillSimConfig):
            return risk_fill_config
        if isinstance(risk_fill_config, dict) and risk_fill_config:
            return FillSimConfig.model_validate(risk_fill_config)
        return FillSimConfig()


def _deployment_mode(deployment_config: Any) -> str:
    mode = deployment_mode(deployment_config)
    if mode not in {"live", "paper"}:
        raise ValueError("mode must be 'live' or 'paper'")
    return mode


def _strategy_version_id(deployment_config: Any, chain_config: Any) -> UUID:
    value = _config_get(chain_config, "strategy_version_id") or _config_get(deployment_config, "strategy_version_id")
    return _uuid_required(value, field_name="strategy_version_id")


def _broker_id(deployment_config: Any, default_broker: str | None) -> str | None:
    broker = _config_get(deployment_config, "broker", default_broker)
    return str(broker) if broker is not None else None


def _config_get(source: Any, key: str, default: Any = None) -> Any:
    if isinstance(source, dict):
        return source.get(key, default)
    return getattr(source, key, default)


def _refuse_stale_user_code() -> None:
    """Refuse while the server holds user code that no longer matches its file."""
    stale = stale_user_modules()
    if not stale:
        return
    sentences = [
        f"user code module '{item.module}' changed after the server loaded it."
        if item.unreadable is None
        else f"the file of user code module '{item.module}' cannot be read: {item.unreadable}."
        for item in stale
    ]
    raise InvalidBindingError(
        " ".join(sentences) + " Run ./cadlag restart, then start again; the restart brings running sessions"
        " back on the files as they are then, except that when a strategy file whose SHA-256 a session's"
        " validated run recorded has changed, that session's deployment goes to ERROR with all its sessions."
    )


def _verify_strategy_source(adapter_cls: type, strategy: StrategyVersion, recorded: VersionBindings) -> None:
    """Compare the strategy module's current source SHA-256 with the validated run's recorded digest."""
    module_name = adapter_cls.__module__
    expected = recorded.strategy_source_hash
    run_id = getattr(strategy, "validated_bindings_id", None)
    if expected is None:
        if is_platform_module(module_name):
            return
        log.warning(
            "strategy_source_hash_missing: strategy version %s validated run %s has no recorded strategy source "
            "hash for module '%s'; source file was not compared",
            strategy.id,
            run_id,
            module_name,
        )
        return
    try:
        resolved_module, current_hash, source_path = current_strategy_source(adapter_cls)
    except OSError as exc:
        raise InvalidBindingError(
            f"validated run {run_id} cannot start: strategy module '{module_name}' file cannot be read: {exc}. "
            f"{STRATEGY_SOURCE_REMEDY}"
        ) from exc
    verify_strategy_source_hash(
        module_name=resolved_module,
        recorded_hash=expected,
        run_id=run_id,
        current_hash=current_hash,
        source_path=source_path,
    )


def _instantiate_strategy_adapter(strategy_version: StrategyVersion) -> StrategyAdapter:
    cls = resolve_adapter_class(str(strategy_version.adapter_class))
    return cast("StrategyAdapter", cls())


def _require_recorded_settings(strategy: StrategyVersion) -> None:
    """Refuse a validated run that recorded no settings to compare the version's values with."""


    if strategy.parameter_status == "not_validated":
        raise InvalidBindingError(
            f"validated run {strategy.validated_bindings_id} has no recorded settings. "
            "Validate a new promotion-grade run, or reset the database, which removes all data."
        )


def _confirm_parameters(strategy: StrategyVersion, named: int | None) -> None:
    """Check the revision a start or an added chain trades against the version's current one."""

    if named is not None and named != strategy.params_revision:
        raise ConflictError(
            f"params_revision {named} of strategy version {strategy.id} is not current; the current revision is "
            f"{strategy.params_revision}. Read the strategy again and retry"
        )
    if named is None and strategy.parameter_status == "differs_from_validated":
        keys = _differing_parameter_keys(strategy.selected_params, strategy.validated_parameters)
        raise InvalidRequestError(
            f"strategy version {strategy.id} trades values that differ from validated run "
            f"{strategy.validated_bindings_id} (differing keys: {', '.join(keys)}); send its current revision "
            f"as params_revision {strategy.params_revision} to trade them"
        )


def _require_prepared_revision(identity: str, current: int, contexts: list[ResolvedChainContext]) -> None:
    """Refuse an attempt whose prepared revision of a version is no longer the current one."""
    for context in contexts:
        prepared = context.strategy_version
        if context.check_params_revision and str(prepared.id) == identity and int(prepared.params_revision) != current:
            raise ConflictError(
                f"params_revision {prepared.params_revision} of strategy version {identity} is no longer current; "
                f"the current revision is {current}. Read the strategy again and retry"
            )


def _same_resume_inputs(
    previous: list[tuple[str, str, dict[str, Any]]], current: list[tuple[str, str, dict[str, Any]]]
) -> bool:
    """Compare the inputs a chain was built from with the current ones, as a resume keeps or rebuilds its chain.

    The rows left out are the lifecycle ``status`` of every row, and the version's ``selected_params`` and
    ``validated_bindings_id``: a changed value, revision, status or validated run alone keeps the chain.
    """


    def content(rows: list[tuple[str, str, dict[str, Any]]]) -> list[tuple[str, str, dict[str, Any]]]:
        return [
            (
                table,
                identity,
                {
                    key: value
                    for key, value in values.items()
                    if key != "status"
                    and not (table == "strategy_versions" and key in {"selected_params", "validated_bindings_id"})
                },
            )
            for table, identity, values in rows
        ]

    return content(previous) == content(current)


def resume_move_warning(previous: Mapping[str, Any] | None, current: Mapping[str, Any] | None) -> str | None:
    """Return the entry a resume's response carries when it moved the session to another validated run."""

    if previous is None or current is None:
        return None
    left, taken = str(previous["validated_bindings_id"]), str(current["validated_bindings_id"])
    if left == taken:
        return None
    return f"the resume moved the session from validated run {left} to validated run {taken}"


def _strategy_record(strategy: StrategyVersion) -> dict[str, Any]:
    """Return the record for the version's current revision, normalized values and validated run."""
    return {
        "params_revision": int(strategy.params_revision),
        "parameters": normalize_parameters(strategy.selected_params),
        "validated_bindings_id": str(strategy.validated_bindings_id),
    }


def build_parameter_record(context: ResolvedChainContext) -> dict[str, Any]:
    """Return the record a session keeps: the revision it trades, its normalized values and its validated run."""
    return _strategy_record(context.strategy_version)


def stored_parameter_record(session_row: Mapping[str, Any]) -> dict[str, Any] | None:
    """Return the parameter record a session row holds in its config, or ``None`` when it holds none.

    A session has no record until its first publication commits. This is the one reader of a
    stored record, for recovery and for every response.
    """

    config = session_row.get("config_json")
    if not isinstance(config, Mapping):
        return None
    record = config.get("parameter_record")
    return dict(record) if isinstance(record, Mapping) else None


def moved_parameter_record(record: Mapping[str, Any], context: ResolvedChainContext) -> dict[str, Any] | None:
    """Return the record a recovered session takes when its version is validated on another run, else ``None``.

    The session keeps its revision and values and takes the version's current validated run.
    """

    current_run = context.strategy_version.validated_bindings_id
    if current_run is None or str(current_run) == str(record["validated_bindings_id"]):
        return None
    return {
        "params_revision": record["params_revision"],
        "parameters": record["parameters"],
        "validated_bindings_id": str(current_run),
    }


async def adopt_session_parameters(
    conn: asyncpg.Connection,
    *,
    repository: LiveDeploymentRepository,
    audit: AuditLog,
    context: ResolvedChainContext,
    session_id: UUID,
    deployment_id: UUID,
    mode: str,
    record: Mapping[str, Any] | None = None,
    previous: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write a session's parameter record, then the event that records its adoption, on one connection.

    Run it inside the publication block of a start, an added chain or a recovery that moves a
    session. A start passes neither ``record``, which then holds the version's current values, nor
    ``previous``. A move passes the new ``record`` and the ``previous`` record it replaces, which the
    event keeps as its old value. A failure of either write raises, so the publication transaction
    rolls back and the attempt fails.
    """

    written = dict(record) if record is not None else build_parameter_record(context)
    await repository.set_parameter_record(session_id, written, conn=conn)
    strategy = context.strategy_version
    await audit.log(
        entity_type="live_session",
        entity_id=str(session_id),
        action="deployment_parameter_adoption",
        old_value=dict(previous) if previous is not None else None,
        new_value=written,
        metadata={
            "differs_from_validated": not same_parameters(written["parameters"], strategy.validated_parameters),
            "strategy_version_id": str(strategy.id),
            "deployment_id": str(deployment_id),
            "mode": mode,
        },
        conn=conn,
    )
    return written


def session_parameter_warnings(
    record: Mapping[str, Any] | None, strategy: StrategyVersion, run_values: object
) -> list[str]:
    """Return one entry per condition that holds for a session, or none for a session with no record.

    ``run_values`` are the parameters recorded by the validated run the session trades on.
    """

    if record is None:
        return []
    warnings: list[str] = []
    traded_run = str(record["validated_bindings_id"])
    if not same_parameters(record["parameters"], run_values):
        warnings.append(
            f"the session trades the values of revision {record['params_revision']}, which differ from those "
            f"recorded by validated run {traded_run}"
        )
    current_run = strategy.validated_bindings_id
    if current_run is not None and str(current_run) != traded_run:
        warnings.append(
            f"strategy version {strategy.id} is now validated on run {current_run}, not run {traded_run}; "
            "the session takes the new run at its next resume, or its next start that is not a safe start"
        )
    return warnings


def params_update_pending(record: Mapping[str, Any] | None, strategy: StrategyVersion) -> bool:
    """Return whether the version's current values differ from those a session trades."""
    if record is None:
        return False
    return not same_parameters(strategy.selected_params, record["parameters"])


def _differing_parameter_keys(current: object, validated: object) -> list[str]:
    """Return the sorted top-level keys held by only one of two parameter values or held with unequal values."""
    now = normalize_parameters(current)
    then = normalize_parameters(validated)
    return sorted(key for key in now.keys() | then.keys() if key not in now or key not in then or now[key] != then[key])


def _feature_schema_from_model(model: ModelArtifact) -> dict[str, Any]:
    config = _model_config(model)
    input_schema = config.get("input_schema")
    if isinstance(input_schema, dict):
        return dict(input_schema)
    feature_list = config.get("feature_list") or config.get("feature_names") or []
    if isinstance(feature_list, list):
        return {"columns": [str(item) for item in feature_list]}
    return {"columns": []}


def _model_config(model: ModelArtifact) -> dict[str, Any]:
    config = model.config_json
    if isinstance(config, dict):
        return dict(config)
    if hasattr(config, "model_dump"):
        dumped = config.model_dump(mode="json")
        if isinstance(dumped, dict):
            return dict(dumped)
    if hasattr(config, "__dict__"):
        return dict(vars(config))
    raise InvalidBindingError("model.config_json must be dict-like")


def _uuid_required(value: object | None, *, field_name: str) -> UUID:
    parsed = _uuid_or_none(value)
    if parsed is None:
        raise InvalidBindingError(f"{field_name} is required")
    return parsed


def _uuid_or_none(value: object | None) -> UUID | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except ValueError as exc:
        raise InvalidBindingError("value must be a UUID") from exc


def _matches_admission_row(table: str, expected: dict[str, Any], row: Mapping[str, Any]) -> bool:
    """Accept only promotions that preserve the prepared inputs."""
    for key, value in expected.items():
        if key == "status" and (table, value, row[key]) in {
            ("strategy_versions", "VALIDATED", "PAPER_TRADING"),
            ("strategy_versions", "VALIDATED", "LIVE"),
            ("strategy_versions", "PAPER_TRADING", "LIVE"),
            ("model_artifacts", "VALIDATED", "DEPLOYED"),
        }:
            continue
        if _canonical(row[key]) != _canonical(value):
            return False
    return True


def _snapshot(table: str, obj: Any, *fields: str) -> tuple[str, str, dict[str, Any]]:
    return table, str(obj.id), {key: _decode(json.loads(json.dumps(getattr(obj, key), default=str))) for key in fields}


def _decode(value: Any) -> Any:
    if isinstance(value, str) and value[:1] in {"{", "["}:
        return json.loads(value)
    return value


def _canonical(value: Any) -> str:
    return json.dumps(_decode(value), default=str, sort_keys=True)


def _schema_columns(schema: dict[str, Any]) -> list[str]:
    columns = schema.get("columns", schema.get("features", schema.get("feature_names")))
    if isinstance(columns, list):
        return [str(column["name"]) if isinstance(column, dict) else str(column) for column in columns]
    if isinstance(columns, dict):
        return list(columns)
    return list(schema)


def _source_type(value: str) -> DataSourceType:
    if value not in get_args(DataSourceType):
        raise InvalidBindingError(f"unknown source type: {value!r}")
    return cast("DataSourceType", value)
