# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Async backtest orchestration boundary."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import importlib
import json
import logging
import math
import pickle
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast
from uuid import UUID, uuid4

from pydantic import BaseModel, ValidationError

from cadlag_ce.core import user_code
from cadlag_ce.core.artifact_hash import dataset_file, is_sha256_hex, verify_artifact_files
from cadlag_ce.core.domain import (
    RUN_SETTINGS_SCHEMA_VERSION,
    BacktestResult,
    ExecutionConfig,
    FillSimConfig,
    ResolvedBindings,
    RunSettings,
    VersionBindings,
)
from cadlag_ce.core.exceptions import (
    BacktestCapacityError,
    BindingMismatchError,
    InvalidBindingError,
    InvalidRequestError,
    ResourceNotFoundError,
    SchemaIncompatibleError,
    SweepParentIdentityCollisionError,
)
from cadlag_ce.core.parameter_timeline import create_parameter_timeline, normalize_parameters
from cadlag_ce.core.version_binding import (
    check_output_schema_compatibility,
    check_schema_compatibility,
)
from cadlag_ce.data.query_engine import check_interval
from cadlag_ce.execution.dataset_bars import load_replay_bars, warmup_bar_count
from cadlag_ce.execution.optimizer import BasicSequentialOptimizer, _stable_combo_id
from cadlag_ce.execution.simulation_engine import SimulationEngine, model_environment
from cadlag_ce.execution.strategy_adapter import is_builtin_adapter, run_checked_child, strategy_source_hash
from cadlag_ce.execution.strategy_config import resolve_strategy_config
from cadlag_ce.registry.strategy_registry import data_symbol_refusal

if TYPE_CHECKING:
    from collections.abc import Iterator
    from concurrent.futures import Executor

    from cadlag_ce.core.domain import OHLCVBar
    from cadlag_ce.core.protocols import InputShaper, ParameterTimeline
    from cadlag_ce.data.data_service import DataService
    from cadlag_ce.registry.dataset_registry import DatasetVersion
    from cadlag_ce.registry.feature_registry import FeatureSetDefinition, FeatureSetVersion
    from cadlag_ce.registry.model_registry import ModelArtifact
    from cadlag_ce.registry.risk_policy import RiskProfile
    from cadlag_ce.registry.strategy_registry import StrategyVersion

__all__ = ["ExecutionRouter"]

_VALID_MODES = {"simulation", "research", "sweep", "backtrader"}
_SWEEP_PARENT_ALLOCATION_ATTEMPTS = 10

log = logging.getLogger(__name__)


@contextlib.contextmanager
def _reference_lookup() -> Iterator[None]:
    """Translate a registry miss only around an individual ID lookup."""
    try:
        yield
    except ValueError as exc:
        raise ResourceNotFoundError(str(exc)) from exc


class ExecutionRouter:
    """Dispatch backtest requests through binding resolution, execution, and persistence."""

    def __init__(
        self,
        registry: Any,
        data_service: Any,
        backtest_repo: Any,
        input_shaper: InputShaper,
        settings: Any,
        backtest_pool: Executor,
        optimizer_class: type[Any] | None = None,
    ) -> None:
        self.registry = registry
        self.data_service = data_service
        self.backtest_repo = backtest_repo
        self.input_shaper = input_shaper
        self.settings = settings
        self.backtest_pool = backtest_pool
        self._max_concurrent_backtests = int(settings.execution.max_concurrent_backtests)
        self._capacity_lock = asyncio.Lock()
        self._active_backtests = 0
        self.simulation = SimulationEngine(
            registry,
            data_service,
            optimizer_class=optimizer_class or BasicSequentialOptimizer,
            input_shaper=input_shaper,
        )

    async def run_backtest(
        self,
        request: ExecutionConfig,
        *,
        snapshot_bars: list[OHLCVBar] | None = None,
        snapshot_features: dict[datetime, dict[str, Any]] | None = None,
    ) -> BacktestResult | list[BacktestResult]:
        """Resolve, dispatch, persist, and return one backtest request."""
        self._validate_request(request)
        self._validate_snapshot_args(request, snapshot_bars, snapshot_features)
        await self._acquire_capacity()
        try:
            if request.mode == "sweep":
                request = request.model_copy(update={"sweep_parent_run_id": await self._allocate_sweep_parent_run_id()})

            bindings = await self._resolve_bindings(request)
            settings = cast("RunSettings", bindings.run_settings)
            if snapshot_bars is not None:
                assert snapshot_features is not None
                bindings.snapshot_bars = snapshot_bars
                bindings.snapshot_features = snapshot_features
                settings = settings.model_copy(update={"bar_source": "dataset_file"})
            elif request.promotion_grade:
                await self._check_dataset(request, bindings)
                settings = settings.model_copy(update={"bar_source": "dataset_file"})
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                self.backtest_pool,
                contextvars.copy_context().run,
                run_simulation,
                self.simulation,
                request,
                bindings,
            )

            if isinstance(result, list):
                parent_run_id = request.sweep_parent_run_id
                if parent_run_id is None:
                    raise ValueError("Sweep mode requires an allocated sweep_parent_run_id before persistence")
                for row in result:
                    row.run_settings = _sweep_row_settings(settings, row)
                await self.backtest_repo.persist_sweep(result, parent_run_id, replace_existing=False)
                return result

            persisted = result
            persisted.run_settings = settings
            await self.backtest_repo.persist(persisted)
            return persisted
        finally:
            await self._release_capacity()

    async def _allocate_sweep_parent_run_id(self) -> UUID:
        """Return an unused sweep parent UUID or fail after bounded retries."""
        for _ in range(_SWEEP_PARENT_ALLOCATION_ATTEMPTS):
            candidate = uuid4()
            exists = cast("bool", await self.backtest_repo.sweep_parent_exists(candidate))
            if not exists:
                return candidate
        raise SweepParentIdentityCollisionError("Unable to allocate a unique sweep parent identity after 10 attempts.")

    async def shutdown(self) -> None:
        """Release router-owned resources."""
        return None

    async def _resolve_bindings(self, request: ExecutionConfig) -> ResolvedBindings:
        """Resolve request selectors into execution-ready binding objects."""
        strategy = cast(
            "StrategyVersion",
            await self.registry.strategy.resolve_selector(request.strategy_version_id, request.strategy_name),
        )
        explicit_tags = await self._explicit_model_tags(request)
        model_tags = self._resolve_model_tags(request, strategy, explicit_tags)
        models = await self._resolve_models(model_tags)
        self._validate_model_statuses(models, request.promotion_grade)
        risk = await self._resolve_risk_profile(request, strategy)
        initial_cash = self._resolve_initial_cash(request, strategy, risk)
        parameter_timeline = self._build_parameter_timeline(strategy)

        if not request.use_ml and request.feature_set_version_id is None:
            raise InvalidBindingError("Rule-based execution requires feature_set_version_id")

        dataset_version = await self._resolve_dataset_version(request.dataset_version_id)
        feature_set_version = await self._resolve_feature_set_version(request.feature_set_version_id)
        if feature_set_version is not None:
            dataset_version = await self._resolve_feature_dataset(feature_set_version, dataset_version)

        feature_config, feature_lookback = await self._resolve_feature_context(feature_set_version, models)
        fill_sim_config = self._resolve_fill_sim_config(request, risk)
        run_settings = self._build_run_settings(request, strategy, risk, fill_sim_config, feature_config)

        ids = VersionBindings(
            strategy_version_id=_uuid_or_none(strategy.id, field_name="strategy_version_id"),
            model_version_ids=[_uuid_required(model.id, field_name="model_version_id") for model in models],
            dataset_version_id=_uuid_or_none(
                getattr(dataset_version, "id", None),
                field_name="dataset_version_id",
            ),
            feature_set_version_id=_uuid_or_none(
                getattr(feature_set_version, "id", None),
                field_name="feature_set_version_id",
            ),
            risk_profile_id=_uuid_or_none(getattr(risk, "id", None), field_name="risk_profile_id"),
        )

        resolved = ResolvedBindings(
            ids=ids,
            strategy_version=strategy,
            model_versions=models,
            risk_profile=risk,
            fill_sim_config=fill_sim_config,
            parameter_timeline=parameter_timeline,
            initial_cash=initial_cash,
            dataset_version=dataset_version,
            feature_set_version=feature_set_version,
            feature_config=feature_config,
            feature_lookback=feature_lookback,
            risk_profile_snapshot=run_settings.risk_profile_snapshot,
            fill_sim_config_snapshot=run_settings.fill_sim_config,
            run_settings=run_settings,
        )

        if request.promotion_grade:
            await self._validate_bindings_strict(resolved)

        return resolved

    async def _check_dataset(self, request: ExecutionConfig, bindings: ResolvedBindings) -> None:
        """Reject a mismatched promotion request before launching the child."""

        dataset_version = bindings.dataset_version
        if dataset_version is None:
            raise InvalidBindingError("Promotion-grade runs require a bound dataset version")
        family = await self.registry.dataset.get_dataset(str(dataset_version.dataset_id))
        if request.symbol != family.symbol or request.interval != family.interval:
            raise InvalidBindingError(
                f"Promotion-grade request {request.symbol} {request.interval} does not match the bound dataset "
                f"{family.symbol} {family.interval}"
            )
        if request.start_date is None or request.end_date is None:
            raise InvalidBindingError("Promotion-grade runs require start_date and end_date")

    async def _resolve_risk_profile(
        self,
        request: ExecutionConfig,
        strategy: StrategyVersion,
    ) -> RiskProfile:
        """Resolve risk profile with request, strategy, then registry-default precedence."""
        if request.risk_profile_id is not None:
            with _reference_lookup():
                return cast("RiskProfile", await self.registry.risk.get(str(request.risk_profile_id)))
        strategy_risk_profile_id = getattr(strategy, "risk_profile_id", None)
        if strategy_risk_profile_id is not None:
            return cast("RiskProfile", await self.registry.risk.get(str(strategy_risk_profile_id)))
        default_name = str(getattr(self.settings.execution, "default_risk_profile_name", "default"))
        return cast("RiskProfile", await self.registry.risk.get_active(default_name))

    def _resolve_initial_cash(
        self,
        request: ExecutionConfig,
        strategy: StrategyVersion,
        risk: RiskProfile,
    ) -> float:
        """Resolve initial cash with request, strategy, then platform-default precedence."""
        if request.initial_cash is not None:
            return float(request.initial_cash)
        strategy_cash = getattr(strategy, "initial_cash", None)
        if strategy_cash is not None:
            return float(strategy_cash)
        risk_cash = getattr(risk, "initial_cash", None)
        if risk_cash is not None:
            return float(risk_cash)
        return float(self.settings.execution.default_initial_cash)

    def _build_parameter_timeline(self, strategy: StrategyVersion) -> ParameterTimeline:
        """Build the timeline consumed by strategy adapters."""
        return create_parameter_timeline(getattr(strategy, "selected_params", None))

    def _default_fill_sim_config(self) -> FillSimConfig:
        """Return the platform default fill simulation settings."""
        return FillSimConfig(spread_bps=10.0, commission_per_lot=7.0, slippage_bps=5.0)

    async def _validate_bindings_strict(self, bindings: ResolvedBindings) -> None:
        """Apply promotion-grade binding status and schema guards."""
        if bindings.feature_set_version is None:
            raise InvalidBindingError("Promotion-grade runs require a materialized feature set")
        if getattr(bindings.feature_set_version, "status", None) != "MATERIALIZED":
            raise InvalidBindingError("Promotion-grade runs require feature_set_version status MATERIALIZED")

        if bindings.dataset_version is None:
            bindings.dataset_version = cast(
                "DatasetVersion",
                await self.registry.dataset.resolve_version(str(bindings.feature_set_version.dataset_version_id)),
            )
        elif str(bindings.feature_set_version.dataset_version_id) != str(bindings.dataset_version.id):
            raise BindingMismatchError(
                "dataset_version_id mismatch: feature_set_version links to "
                f"{bindings.feature_set_version.dataset_version_id} but dataset_version_id "
                f"{bindings.dataset_version.id} was provided"
            )

        if getattr(bindings.dataset_version, "status", None) != "FROZEN":
            raise InvalidBindingError("Promotion-grade runs require dataset_version status FROZEN")


        family = await self.registry.dataset.get_dataset(str(bindings.dataset_version.dataset_id))
        symbol_refusal = data_symbol_refusal(bindings.strategy_version, family.symbol)
        if symbol_refusal is not None:
            raise InvalidBindingError(f"Promotion-grade run refused: {symbol_refusal}")

        if not bindings.model_versions:
            if not bindings.ids.is_rule_bound():
                raise InvalidBindingError(
                    "Rule-based promotion-grade runs require strategy_version_id, "
                    "feature_set_version_id, and risk_profile_id"
                )
        else:
            if not bindings.ids.is_fully_bound():
                raise InvalidBindingError(
                    "ML promotion-grade runs require complete strategy/model/dataset/feature/risk bindings"
                )

            for model in bindings.model_versions:
                if not getattr(model, "has_signature", False):
                    raise InvalidBindingError(f"Model {model.version_tag} has no registered signature")
                self._validate_feature_compatibility(model, bindings.feature_set_version)
                self._validate_output_schema_compatibility(model, bindings.strategy_version)

        await self._verify_artifact_hashes(bindings)

    @staticmethod
    async def _verify_artifact_hashes(bindings: ResolvedBindings) -> None:
        """Hash the bound files off the event loop and record the verified hashes on the bindings."""

        verified = await asyncio.to_thread(
            verify_artifact_files,
            bindings.dataset_version,
            bindings.feature_set_version,
            list(bindings.model_versions),
        )
        bindings.ids = bindings.ids.model_copy(
            update={
                "dataset_hash": verified.dataset_hash,
                "feature_hash": verified.feature_hash,
                "model_hashes": dict(verified.model_hashes),
            }
        )

    def _validate_request(self, request: ExecutionConfig) -> None:
        if request.mode not in _VALID_MODES:
            raise ValueError(f"Unknown execution mode '{request.mode}'. Valid modes: {sorted(_VALID_MODES)}")
        if getattr(request, "run_id", None) is not None or request.sweep_parent_run_id is not None:
            raise ValueError(
                "Public backtest requests must not include run_id or sweep_parent_run_id; "
                "execution persistence assigns identities."
            )
        if request.promotion_grade and (request.mode != "simulation" or not request.use_platform_portfolio):
            raise InvalidRequestError("promotion_grade=True requires mode='simulation' and use_platform_portfolio=True")
        check_interval(request.interval)

    @staticmethod
    def _validate_snapshot_args(
        request: ExecutionConfig,
        snapshot_bars: list[OHLCVBar] | None,
        snapshot_features: dict[datetime, dict[str, Any]] | None,
    ) -> None:
        has_bars = snapshot_bars is not None
        has_features = snapshot_features is not None
        if has_bars != has_features:
            raise ValueError("snapshot_bars and snapshot_features must be provided together")
        if not has_bars:
            return
        if request.mode != "simulation":
            raise ValueError("snapshot replay is only supported for mode='simulation'")
        if not isinstance(snapshot_bars, list):
            raise ValueError("snapshot_bars must be a materialized list")
        if not isinstance(snapshot_features, dict):
            raise ValueError("snapshot_features must be a dictionary keyed by timestamp")

    async def _acquire_capacity(self) -> None:
        async with self._capacity_lock:
            if self._active_backtests >= self._max_concurrent_backtests:
                raise BacktestCapacityError("Backtest capacity exhausted; retry after an active run finishes.")
            self._active_backtests += 1

    async def _release_capacity(self) -> None:
        async with self._capacity_lock:
            self._active_backtests -= 1

    async def _explicit_model_tags(self, request: ExecutionConfig) -> list[str]:
        explicit_tags = list(request.model_version_ids)
        if request.model_version_id is not None:
            with _reference_lookup():
                explicit_model = cast("ModelArtifact", await self.registry.model.get(str(request.model_version_id)))
            explicit_tags.append(explicit_model.version_tag)
        return explicit_tags

    def _resolve_model_tags(
        self,
        request: ExecutionConfig,
        strategy: StrategyVersion,
        explicit_tags: list[str],
    ) -> list[str]:
        if not request.use_ml:
            if explicit_tags:
                raise InvalidBindingError("use_ml=False rejects explicit model selectors")
            return []

        strategy_tags = list(getattr(strategy, "model_versions", []))
        if explicit_tags and strategy_tags and set(explicit_tags) != set(strategy_tags):
            raise InvalidBindingError("Explicit model_version_ids must match strategy-bound model_versions")
        return explicit_tags or strategy_tags

    async def _resolve_models(self, model_tags: list[str]) -> list[ModelArtifact]:
        models: list[ModelArtifact] = []
        for tag in model_tags:
            model = cast("ModelArtifact | None", await self.registry.model.get_by_version_tag(tag))
            if model is None:
                raise InvalidBindingError(f"Model version_tag '{tag}' not found")
            if model.status == "RETIRED":
                raise InvalidBindingError(f"Model '{model.version_tag}' is RETIRED and cannot be used")
            if model.status == "REGISTERED":
                log.warning("model_not_validated", extra={"model": model.version_tag, "status": model.status})
            models.append(model)
        return models

    @staticmethod
    def _validate_model_statuses(models: list[ModelArtifact], promotion_grade: bool) -> None:
        for model in models:
            if promotion_grade and model.status not in ("VALIDATED", "DEPLOYED"):
                raise InvalidBindingError(
                    "Promotion-grade runs require model status >= VALIDATED, "
                    f"but '{model.version_tag}' is '{model.status}'"
                )

    async def _resolve_dataset_version(self, dataset_version_id: UUID | None) -> DatasetVersion | None:
        if dataset_version_id is None:
            return None
        with _reference_lookup():
            return cast("DatasetVersion", await self.registry.dataset.resolve_version(str(dataset_version_id)))

    async def _resolve_feature_set_version(self, feature_set_version_id: UUID | None) -> FeatureSetVersion | None:
        if feature_set_version_id is None:
            return None
        with _reference_lookup():
            return cast("FeatureSetVersion", await self.registry.feature.resolve_version(str(feature_set_version_id)))

    async def _resolve_feature_dataset(
        self,
        feature_set_version: FeatureSetVersion,
        dataset_version: DatasetVersion | None,
    ) -> DatasetVersion:
        linked_dataset_id = str(feature_set_version.dataset_version_id)
        if dataset_version is None:
            return cast("DatasetVersion", await self.registry.dataset.resolve_version(linked_dataset_id))
        if str(dataset_version.id) != linked_dataset_id:
            raise BindingMismatchError(
                "dataset_version_id mismatch: feature_set_version links to "
                f"{linked_dataset_id} but dataset_version_id {dataset_version.id} was provided"
            )
        return dataset_version

    async def _resolve_feature_context(
        self,
        feature_set_version: FeatureSetVersion | None,
        models: list[ModelArtifact],
    ) -> tuple[dict[str, Any] | None, int]:
        if feature_set_version is not None:
            definition = cast(
                "FeatureSetDefinition",
                await self.registry.feature.get_definition(str(feature_set_version.definition_id)),
            )
            return dict(definition.feature_config), int(definition.feature_lookback)

        feature_config: dict[str, Any] | None = None
        feature_lookback = 0
        for model in models:
            for training_feature_set_id in _training_feature_set_ids(model):
                training_version = await self._resolve_feature_set_version(UUID(str(training_feature_set_id)))
                assert training_version is not None
                definition = cast(
                    "FeatureSetDefinition",
                    await self.registry.feature.get_definition(str(training_version.definition_id)),
                )
                if feature_config is None:
                    feature_config = dict(definition.feature_config)
                feature_lookback = max(feature_lookback, int(definition.feature_lookback))
                break
        return feature_config, feature_lookback

    def _build_run_settings(
        self,
        request: ExecutionConfig,
        strategy: StrategyVersion,
        risk: RiskProfile,
        fill_sim_config: FillSimConfig,
        feature_config: dict[str, Any] | None,
    ) -> RunSettings:
        """Build the record saved with the run, refusing a value that cannot be stored."""
        strategy_config = resolve_strategy_config(strategy, feature_config)
        platform_stack = request.mode != "backtrader" and request.use_platform_portfolio


        parameters = normalize_parameters(getattr(strategy, "selected_params", None))
        try:
            # A sweep's combos become row parameters, so an unstorable one must fail here too.
            _json_ready(request.parameter_search_space)
            return RunSettings(
                schema_version=RUN_SETTINGS_SCHEMA_VERSION,
                parameters=_json_ready(parameters),
                parameter_source="strategy_version",
                strategy_config=_json_ready(strategy_config),
                bar_source="data_query",
                fill_sim_config=_json_ready(fill_sim_config),
                fill_sim_source=_fill_sim_source(request, risk),
                fill_applied=platform_stack,
                use_fill_simulator=request.use_fill_simulator,
                use_ml=request.use_ml,
                risk_profile_snapshot=_json_ready(_object_snapshot(risk)),
                risk_applied=platform_stack,
            )
        except (TypeError, ValueError) as exc:
            raise InvalidBindingError(f"Run settings cannot be stored: {exc}") from exc

    def _resolve_fill_sim_config(self, request: ExecutionConfig, risk: RiskProfile) -> FillSimConfig:
        if request.fill_sim_config is not None:
            return request.fill_sim_config
        risk_fill_config = getattr(risk, "fill_sim_config", None)
        if isinstance(risk_fill_config, FillSimConfig):
            return risk_fill_config
        if isinstance(risk_fill_config, dict) and risk_fill_config:
            try:
                return FillSimConfig.model_validate(risk_fill_config)
            except ValidationError as exc:
                raise InvalidBindingError(f"risk profile {risk.id} holds an invalid fill_sim_config: {exc}") from exc
        return self._default_fill_sim_config()

    def _validate_feature_compatibility(
        self,
        model: ModelArtifact,
        feature_set_version: FeatureSetVersion,
    ) -> None:
        model_features = _model_input_features(model)
        feature_columns = _feature_schema_columns(feature_set_version.feature_schema)
        result = check_schema_compatibility(model_features, feature_columns)
        if not result.compatible:
            raise SchemaIncompatibleError(result.summary)

    @staticmethod
    def _validate_output_schema_compatibility(model: ModelArtifact, strategy: StrategyVersion) -> None:
        result = check_output_schema_compatibility(
            _model_output_schema(model),
            getattr(strategy, "expected_output_schema", None),
        )
        if not result.compatible:
            raise SchemaIncompatibleError(result.summary)


def _uuid_required(value: object, *, field_name: str) -> UUID:
    parsed = _uuid_or_none(value, field_name=field_name)
    if parsed is None:
        raise InvalidBindingError(f"{field_name} is required")
    return parsed


def _uuid_or_none(value: object | None, *, field_name: str) -> UUID | None:
    if value is None:
        return None
    if isinstance(value, UUID):
        return value
    try:
        return UUID(str(value))
    except ValueError as exc:
        raise InvalidBindingError(f"{field_name} must be a UUID") from exc


def _fill_sim_source(
    request: ExecutionConfig, risk: RiskProfile
) -> Literal["request", "risk_profile", "platform_default"]:
    """Name the source that `_resolve_fill_sim_config` takes the config from."""
    if request.fill_sim_config is not None:
        return "request"
    risk_fill_config = getattr(risk, "fill_sim_config", None)
    if isinstance(risk_fill_config, FillSimConfig) or (isinstance(risk_fill_config, dict) and risk_fill_config):
        return "risk_profile"
    return "platform_default"


def _sweep_row_settings(settings: RunSettings, row: BacktestResult) -> RunSettings:
    """Return the settings for one sweep row, whose combo replaced ``selected_params``."""
    parameters = (row.sweep_metadata or {}).get("parameters")
    if parameters is None:
        raise ValueError("Sweep result sweep_metadata.parameters is required")
    return settings.model_copy(
        update={"parameters": _json_ready(normalize_parameters(parameters)), "parameter_source": "sweep_combo"}
    )


def _json_default(value: object) -> object:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, BaseModel):
        # JSON mode would turn NaN into null, hiding a value that must refuse the run.
        return value.model_dump()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def _json_ready(value: Any) -> Any:
    """Return ``value`` as plain JSON types, raising on anything JSON cannot hold, including NaN."""
    return json.loads(json.dumps(value, default=_json_default, allow_nan=False))


def _object_snapshot(value: object) -> dict[str, Any] | None:
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="json")
        return cast("dict[str, Any]", dumped)
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return None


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


def _training_feature_set_ids(model: ModelArtifact) -> list[Any]:
    config = _model_config(model)
    raw_ids = config.get("training_feature_set_version_ids", [])
    if isinstance(raw_ids, list):
        return raw_ids
    return []


def _model_input_features(model: ModelArtifact) -> list[str]:
    config = _model_config(model)
    for key in ("feature_list", "feature_names"):
        raw = config.get(key)
        if isinstance(raw, list):
            return [str(item) for item in raw]
    input_schema = config.get("input_schema")
    if isinstance(input_schema, dict):
        raw = input_schema.get("feature_names") or input_schema.get("feature_list")
        if isinstance(raw, list):
            return [str(item) for item in raw]
    return []


def _model_output_schema(model: ModelArtifact) -> dict[str, Any] | None:
    config = _model_config(model)
    output_schema = config.get("output_schema")
    if isinstance(output_schema, dict):
        return dict(output_schema)
    if "output_dims" in config:
        return {"output_dims": config.get("output_dims")}
    return None


def _feature_schema_columns(feature_schema: dict[str, Any] | None) -> list[str]:
    if feature_schema is None:
        return []

    columns = feature_schema.get("columns")
    if isinstance(columns, dict):
        return [str(key) for key in columns]
    if isinstance(columns, list):
        names = []
        for item in columns:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, dict) and "name" in item:
                names.append(str(item["name"]))
        return names

    features = feature_schema.get("features")
    if isinstance(features, list):
        return [str(item) for item in features]

    return [str(key) for key in feature_schema]


def prepare_replay(request: ExecutionConfig, bindings: ResolvedBindings) -> None:
    if not request.promotion_grade or bindings.snapshot_bars is not None:
        return
    dataset = bindings.dataset_version
    assert dataset is not None and request.start_date is not None and request.end_date is not None
    bindings.snapshot_bars = load_replay_bars(
        dataset_file(dataset.storage_uri),
        symbol=request.symbol,
        interval=request.interval,
        start=request.start_date,
        end=request.end_date,
        frozen_start=dataset.start_date,
        frozen_end=dataset.end_date,
        warmup=warmup_bar_count(bindings.feature_lookback, [_model_config(model) for model in bindings.model_versions]),
        feature_lookback=bindings.feature_lookback,
    )


@contextlib.contextmanager
def execution_scratch(
    service: DataService, shaper: InputShaper | None, inputs: tuple[Any, ...]
) -> Iterator[dict[str, Any]]:
    """Send connection credentials via stdin only. Only the child reads the pickle."""
    from cadlag_ce.pipeline.stages.trainer_execution import OwnedFolder, _shaper_spec

    scratch = OwnedFolder.made(Path(tempfile.mkdtemp(prefix="cadlag-execution-")), "scratch folder")
    try:
        with (scratch.path / "inputs").open("xb") as handle:
            pickle.dump(inputs, handle, protocol=pickle.HIGHEST_PROTOCOL)
        yield {
            "scratch": str(scratch.path),
            "shaper": _shaper_spec(shaper),
            "questdb": service.query.questdb_config,
            "postgres": service.pg_config,
            "root": service.parquet_root,
            "hot_days": service.query._hot_days,
        }
    finally:
        scratch.discard()


def execution_inputs(payload: dict[str, Any]) -> tuple[DataService, Any]:
    from cadlag_ce.core.config import RetentionSettings
    from cadlag_ce.data.data_service import DataService

    service = DataService(
        payload["questdb"],
        payload["root"],
        None,
        pg_config=payload["postgres"],
        retention=RetentionSettings(questdb_hot_days=payload["hot_days"]),
    )
    with (Path(payload["scratch"]) / "inputs").open("rb") as handle:
        return service, pickle.load(handle)


def _result_json(row: BacktestResult) -> str:
    # Python mode preserves non-finite numbers which the default JSON serializer maps to null.
    return json.dumps(row.model_dump(), default=_json_default, separators=(",", ":"))


def _simulate(payload: dict[str, Any]) -> dict[str, Any]:
    service, (request, bindings) = execution_inputs(payload)
    prepare_replay(request, bindings)
    optimizer = BasicSequentialOptimizer
    if request.mode == "sweep" and payload.get("optimizer"):
        module, name = payload["optimizer"]
        optimizer = getattr(importlib.import_module(module), name)
    model = SimulationEngine._select_single_model(bindings) if request.use_ml else None
    with model_environment(model, payload["shaper"]) as shaper:
        engine = SimulationEngine(None, service, optimizer, shaper)
        result = engine.run(request, bindings)
    if isinstance(result, list):
        with (Path(payload["scratch"]) / "sweep.jsonl").open("x", encoding="utf-8") as output:
            for row in result:
                output.write(_result_json(row) + "\n")
        return {"grid": engine.sweep_grid, "count": len(result)}
    source_hash = strategy_source_hash(bindings.strategy_version.adapter_class) if request.promotion_grade else None
    return {"result": _result_json(result), "strategy_source_hash": source_hash}


def run_simulation(
    engine: SimulationEngine, request: ExecutionConfig, bindings: ResolvedBindings
) -> BacktestResult | list[BacktestResult]:
    """Run one request in a fresh child and verify its complete reply before returning."""
    with execution_scratch(engine.data_service, engine._input_shaper, (request, bindings)) as payload:
        optimizer = engine._optimizer_class
        if optimizer is not None and optimizer is not BasicSequentialOptimizer:
            payload["optimizer"] = [optimizer.__module__, optimizer.__name__]
        reply = run_checked_child("cadlag_ce.execution.router:_simulate", payload, timeout=None)
        if request.mode != "sweep":
            return _read_simulation_reply(reply, request, bindings)
        return _read_sweep(Path(payload["scratch"]) / "sweep.jsonl", reply, request, bindings)


def _is_platform_adapter_name(adapter_class_name: str) -> bool:
    if is_builtin_adapter(adapter_class_name):
        return True
    module_name, sep, _ = adapter_class_name.rpartition(".")
    return bool(sep) and user_code.is_platform_module(module_name)


def _read_simulation_reply(reply: Any, request: ExecutionConfig, bindings: ResolvedBindings) -> BacktestResult:
    if not isinstance(reply, dict) or reply.keys() != {"result", "strategy_source_hash"}:
        raise ValueError("Invalid backtest reply")
    source_hash = reply["strategy_source_hash"]
    if not request.promotion_grade or _is_platform_adapter_name(bindings.strategy_version.adapter_class):
        if source_hash is not None:
            raise ValueError("Invalid backtest reply")
    elif source_hash is not None and not is_sha256_hex(source_hash):
        raise ValueError("Invalid backtest reply")
    row = _read_result(reply["result"], request, bindings)
    if request.promotion_grade and source_hash is not None:
        return row.model_copy(
            update={"bindings": row.bindings.model_copy(update={"strategy_source_hash": source_hash})}
        )
    return row


def _read_result(data: Any, request: ExecutionConfig, bindings: ResolvedBindings) -> BacktestResult:
    if not isinstance(data, str):
        raise ValueError("Invalid backtest reply")
    row = BacktestResult.model_validate_json(data, strict=True)
    if (
        row.model_fields_set != BacktestResult.model_fields.keys()
        or row.run_id is not None
        or row.mode != request.mode
        or row.bindings != bindings.ids
        or row.promotion_grade != request.promotion_grade
        or row.symbol != request.symbol
        or row.interval != request.interval
    ):
        raise ValueError("Backtest reply does not match the request")
    return row


def _read_sweep(path: Path, reply: Any, request: ExecutionConfig, bindings: ResolvedBindings) -> list[BacktestResult]:
    if not isinstance(reply, dict) or reply.keys() != {"grid", "count"}:
        raise ValueError("Invalid sweep reply")
    grid, count = reply["grid"], reply["count"]
    if (
        not isinstance(grid, dict)
        or not grid
        or any(not isinstance(v, list) or not v for v in grid.values())
        or type(count) is not int
        or count != math.prod(len(v) for v in grid.values())
        or (
            request.parameter_search_space
            and json.dumps(grid, sort_keys=True) != json.dumps(request.parameter_search_space, sort_keys=True)
        )
    ):
        raise ValueError("Invalid sweep grid or count")
    allowed = {name: {json.dumps(v, sort_keys=True) for v in values} for name, values in grid.items()}
    seen: set[str] = set()
    rows = []
    with path.open(encoding="utf-8") as source:
        for rank, line in enumerate(source, 1):
            if rank > count or not line.endswith("\n"):
                raise ValueError("Extra or truncated sweep data")
            row = _read_result(line, request, bindings)
            metadata = row.sweep_metadata or {}
            params = metadata.get("parameters")
            if (
                metadata.get("parent_run_id") != str(request.sweep_parent_run_id)
                or type(metadata.get("rank")) is not int
                or metadata["rank"] != rank
                or not isinstance(params, dict)
                or params.keys() != grid.keys()
                or any(json.dumps(v, sort_keys=True) not in allowed[k] for k, v in params.items())
            ):
                raise ValueError("Invalid sweep row")
            combo = _stable_combo_id(params)
            if combo != metadata.get("combo_id") or combo in seen:
                raise ValueError("Invalid or repeated sweep combination")
            seen.add(combo)
            rows.append(row)
    if len(rows) != count:
        raise ValueError("Incomplete sweep reply")
    return rows
