# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Neutral SDK-driven ML flow scenario records."""

from __future__ import annotations

import os
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, TypeGuard

from pydantic import BaseModel, ConfigDict, Field, field_validator

from cadlag_starter.data import load_sample_ohlcv, write_sample_ohlcv
from cadlag_starter.features.sma_rsi import feature_config_payload

if TYPE_CHECKING:
    from typing import TypedDict

    from cadlag_sdk import CadlagClient

    class _DatasetTarget(TypedDict, total=False):
        dataset_id: str
        dataset_name: str


ACCEPTANCE_BASE_URL_ENV = "CADLAG_ACCEPTANCE_BASE_URL"
_DEFAULT_BASE_URL = "http://localhost:8000"
_DEFAULT_FRAMEWORKS = ("tensorflow", "pytorch")
_TERMINAL_PIPELINE_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})
_TIMEFRAME_MINUTES_BY_INTERVAL = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
}
_FRAMEWORK_TRAINERS = {
    "tensorflow": "cadlag_starter.trainers.tensorflow_basic",
    "pytorch": "cadlag_starter.trainers.pytorch_basic",
}

HttpMethod: TypeAlias = Literal["GET", "POST", "PATCH", "PUT", "DELETE"]
JsonScalar: TypeAlias = str | int | float | bool | None


def _default_run_label() -> str:
    return datetime.now(tz=UTC).strftime("acceptance-%Y%m%d%H%M%S")


class AcceptanceScenarioConfig(BaseModel):
    """Runtime settings for the SDK-driven ML flow."""

    model_config = ConfigDict(frozen=True)

    base_url: str
    # A paper deployment starts only on a symbol its broker lists; the default broker, Phantom, lists this one.
    symbol: str = "PHANTOM_EURUSD"
    interval: str = "H1"
    data_source: str = "synthetic"
    dataset_name: str = "starter-acceptance-ohlcv"
    feature_set_name: str = "starter-acceptance-sma-rsi"
    rule_strategy_name: str = "starter-acceptance-sma-crossover"
    model_strategy_prefix: str = "starter-acceptance-threshold"
    run_label: str = Field(default_factory=_default_run_label)
    frameworks: tuple[str, ...] = _DEFAULT_FRAMEWORKS
    poll_interval_seconds: float = Field(default=0.5, gt=0.0)
    timeout_seconds: float = Field(default=180.0, gt=0.0)
    paper_mode: bool = True

    @field_validator("base_url")
    @classmethod
    def _base_url_must_be_configured(cls, value: str) -> str:
        normalized = value.rstrip("/")
        if not normalized:
            raise ValueError(f"{ACCEPTANCE_BASE_URL_ENV} is required")
        if not normalized.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return normalized

    @field_validator("frameworks")
    @classmethod
    def _frameworks_must_be_trainable(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value:
            raise ValueError("at least one trainable framework is required")
        unsupported = sorted(set(value) - set(_DEFAULT_FRAMEWORKS))
        if unsupported:
            joined = ", ".join(unsupported)
            raise ValueError(f"unsupported trainable frameworks: {joined}")
        return value


class AcceptanceRouteStep(BaseModel):
    """One SDK client method planned for the ML flow."""

    model_config = ConfigDict(frozen=True)

    name: str
    client: str
    method: str
    http_method: HttpMethod
    api_path: str
    purpose: str
    requires: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    starter_assets: tuple[str, ...] = ()

    @property
    def sdk_call(self) -> str:
        """Return the dotted SDK call label for assertions and result summaries."""
        return f"{self.client}.{self.method}"


class AcceptanceStepResult(BaseModel):
    """Result metadata captured after one acceptance step runs."""

    model_config = ConfigDict(frozen=True)

    step_name: str
    sdk_call: str
    ok: bool
    artifact_ids: dict[str, str] = Field(default_factory=dict)
    summary: dict[str, JsonScalar] = Field(default_factory=dict)
    message: str | None = None


class AcceptanceScenarioResult(BaseModel):
    """Aggregated result for the complete SDK-driven ML flow."""

    model_config = ConfigDict(frozen=True)

    config: AcceptanceScenarioConfig
    started_at: datetime
    finished_at: datetime | None = None
    steps: list[AcceptanceStepResult] = Field(default_factory=list)
    artifact_ids: dict[str, str] = Field(default_factory=dict)

    @property
    def succeeded(self) -> bool:
        """Return true only when all recorded steps succeeded."""
        return bool(self.steps) and all(step.ok for step in self.steps)


def load_acceptance_config(
    *,
    base_url: str | None = None,
    frameworks: Iterable[str] | None = None,
) -> AcceptanceScenarioConfig:
    """Load acceptance scenario settings from explicit values or environment."""
    configured_base_url = base_url if base_url is not None else os.environ.get(ACCEPTANCE_BASE_URL_ENV)
    if configured_base_url is None or configured_base_url.strip() == "":
        raise ValueError(f"{ACCEPTANCE_BASE_URL_ENV} is required to run acceptance scenarios")

    payload: dict[str, Any] = {"base_url": configured_base_url}
    if frameworks is not None:
        payload["frameworks"] = tuple(frameworks)
    return AcceptanceScenarioConfig.model_validate(payload)


def build_full_ml_flow_route_plan(
    config: AcceptanceScenarioConfig | None = None,
) -> tuple[AcceptanceRouteStep, ...]:
    """Return the ordered SDK route plan for the ML flow."""
    frameworks = config.frameworks if config is not None else _DEFAULT_FRAMEWORKS
    steps: list[AcceptanceRouteStep] = [
        _step("probe_platform", "client", "health", "GET", "/api/v1/health", "Confirm platform API readiness"),
        _step(
            "prepare_market_data",
            "data",
            "ingest",
            "POST",
            "/api/v1/data/ingest",
            "Load public synthetic OHLCV bars",
            produces=("dataset_id", "dataset_name"),
            starter_assets=("sample_ohlcv",),
        ),
        _step(
            "read_market_data",
            "data",
            "query_ohlcv",
            "GET",
            "/api/v1/data/ohlcv",
            "Read bars back through the SDK",
            requires=("dataset_name",),
        ),
        _step("inspect_data_catalog", "data", "get_catalog", "GET", "/api/v1/data/catalog", "Read data catalog"),
        _step(
            "freeze_dataset",
            "datasets",
            "freeze",
            "POST",
            "/api/v1/datasets/{id}/freeze",
            "Create immutable dataset version",
            requires=("dataset_id",),
            produces=("dataset_version_id",),
        ),
        _step(
            "resolve_dataset_version",
            "datasets",
            "resolve_version",
            "GET",
            "/api/v1/datasets/versions/{version_id}",
            "Read immutable dataset version",
            requires=("dataset_version_id",),
        ),
        _step(
            "register_feature_set",
            "feature_sets",
            "register",
            "POST",
            "/api/v1/feature-sets/",
            "Register public SMA and RSI feature recipe",
            produces=("feature_set_definition_id",),
            starter_assets=("sma_rsi",),
        ),
        _step(
            "list_risk_profiles",
            "risk",
            "list_profiles",
            "GET",
            "/api/v1/risk/profiles",
            "Find platform risk settings for paper execution",
        ),
        _step(
            "create_risk_profile",
            "risk",
            "create_profile",
            "POST",
            "/api/v1/risk/profiles",
            "Create a dedicated acceptance risk profile",
            produces=("risk_profile_id",),
        ),
        _step(
            "register_rule_strategy",
            "strategies",
            "register",
            "POST",
            "/api/v1/strategies/",
            "Register public rule strategy",
            requires=("risk_profile_id",),
            produces=("rule_strategy_id",),
            starter_assets=("sma_crossover",),
        ),
    ]

    for framework in frameworks:
        model_name = f"{framework}_basic_lstm"
        trainer_name = f"{framework}_basic"
        strategy_name = f"threshold_ml:{framework}"
        steps.extend(
            [
                _step(
                    f"train_{framework}_model",
                    "pipeline",
                    "start_training",
                    "POST",
                    "/api/v1/pipeline/training",
                    f"Start {framework} training pipeline",
                    requires=("dataset_id", "dataset_version_id", "feature_set_definition_id"),
                    produces=(f"{framework}_pipeline_run_id",),
                    starter_assets=(model_name, trainer_name),
                ),
                _step(
                    f"read_{framework}_pipeline_run",
                    "pipeline",
                    "get_run",
                    "GET",
                    "/api/v1/pipeline/runs/{id}",
                    f"Read {framework} training status",
                    requires=(f"{framework}_pipeline_run_id",),
                    produces=(f"{framework}_model_version_id", f"{framework}_feature_set_version_id"),
                ),
                _step(
                    f"read_{framework}_model",
                    "models",
                    "get",
                    "GET",
                    "/api/v1/models/{id}",
                    f"Read {framework} model artifact",
                    requires=(f"{framework}_model_version_id",),
                    produces=(f"{framework}_model_version_tag",),
                    starter_assets=(model_name,),
                ),
                _step(
                    f"resolve_{framework}_feature_version",
                    "feature_sets",
                    "resolve_version",
                    "GET",
                    "/api/v1/feature-sets/versions/{id}",
                    f"Read {framework} feature-set version",
                    requires=(f"{framework}_feature_set_version_id",),
                ),
                _step(
                    f"register_{framework}_strategy",
                    "strategies",
                    "register",
                    "POST",
                    "/api/v1/strategies/",
                    f"Register {framework} prediction strategy",
                    requires=(f"{framework}_model_version_tag", "risk_profile_id"),
                    produces=(f"{framework}_strategy_id",),
                    starter_assets=(strategy_name,),
                ),
                _step(
                    f"run_{framework}_research_backtest",
                    "backtest",
                    "run",
                    "POST",
                    "/api/v1/backtest/run",
                    f"Run {framework} research backtest",
                    requires=(
                        f"{framework}_strategy_id",
                        "dataset_version_id",
                        f"{framework}_feature_set_version_id",
                        "risk_profile_id",
                    ),
                    produces=(f"{framework}_research_backtest_id",),
                ),
                _step(
                    f"run_{framework}_promotion_backtest",
                    "backtest",
                    "run",
                    "POST",
                    "/api/v1/backtest/run",
                    f"Run {framework} promotion-grade backtest",
                    requires=(
                        f"{framework}_strategy_id",
                        "dataset_version_id",
                        f"{framework}_feature_set_version_id",
                        "risk_profile_id",
                    ),
                    produces=(f"{framework}_promotion_backtest_id",),
                ),
                _step(
                    f"read_{framework}_backtest",
                    "backtest",
                    "get_result",
                    "GET",
                    "/api/v1/backtest/results/{run_id}",
                    f"Read {framework} backtest result",
                    requires=(f"{framework}_promotion_backtest_id",),
                ),
                _step(
                    f"list_{framework}_backtests",
                    "backtest",
                    "list_results",
                    "GET",
                    "/api/v1/backtest/results",
                    f"List {framework} backtest results",
                    requires=(f"{framework}_strategy_id",),
                ),
                _step(
                    f"register_{framework}_validation_report",
                    "validation",
                    "register_report",
                    "POST",
                    "/api/v1/validation/reports",
                    f"Record {framework} validation result",
                    requires=(
                        f"{framework}_strategy_id",
                        f"{framework}_model_version_id",
                        "dataset_version_id",
                        f"{framework}_feature_set_version_id",
                        f"{framework}_promotion_backtest_id",
                    ),
                    produces=(f"{framework}_validation_report_id",),
                ),
                _step(
                    f"check_{framework}_promotion",
                    "validation",
                    "get_promotion_eligibility",
                    "GET",
                    "/api/v1/validation/promotion/{strategy_version_id}",
                    f"Read {framework} promotion status",
                    requires=(f"{framework}_strategy_id",),
                ),
                _step(
                    f"promote_{framework}_strategy",
                    "strategies",
                    "update_status",
                    "PATCH",
                    "/api/v1/strategies/{strategy_id}/status",
                    f"Promote {framework} strategy lifecycle",
                    requires=(f"{framework}_strategy_id", f"{framework}_validation_report_id"),
                ),
            ]
        )

    deployment_strategy_key = f"{frameworks[0]}_strategy_id"
    steps.extend(
        [
            _step(
                "create_paper_deployment",
                "deployments",
                "create",
                "POST",
                "/api/v1/deployments/",
                "Create single-chain paper deployment",
                requires=(deployment_strategy_key,),
                produces=("deployment_id", "session_id"),
            ),
            _step(
                "read_deployment",
                "deployments",
                "get",
                "GET",
                "/api/v1/deployments/{id}",
                "Read deployment detail",
                requires=("deployment_id",),
            ),
            _step("list_deployments", "deployments", "list", "GET", "/api/v1/deployments/", "List deployments"),
            _step(
                "list_live_sessions",
                "live",
                "list_sessions",
                "GET",
                "/api/v1/live/sessions",
                "List paper sessions",
                requires=("deployment_id",),
            ),
            _step(
                "read_live_session",
                "live",
                "get_session",
                "GET",
                "/api/v1/live/sessions/{id}",
                "Read session detail",
                requires=("session_id",),
            ),
            _step(
                "read_live_metrics",
                "live",
                "get_metrics",
                "GET",
                "/api/v1/live/sessions/{id}/metrics",
                "Read session metrics",
                requires=("session_id",),
            ),
            _step(
                "read_live_orders",
                "live",
                "get_orders",
                "GET",
                "/api/v1/live/sessions/{id}/orders",
                "Read session orders",
                requires=("session_id",),
            ),
            _step(
                "read_live_fills",
                "live",
                "get_fills",
                "GET",
                "/api/v1/live/sessions/{id}/fills",
                "Read session fills",
                requires=("session_id",),
            ),
            _step(
                "read_live_positions",
                "live",
                "get_positions",
                "GET",
                "/api/v1/live/sessions/{id}/positions",
                "Read session positions",
                requires=("session_id",),
            ),
            _step(
                "query_audit_events",
                "audit",
                "query",
                "GET",
                "/api/v1/audit",
                "Read audit events produced by the flow",
                requires=("deployment_id",),
            ),
            _step(
                "stop_paper_deployment",
                "deployments",
                "stop",
                "POST",
                "/api/v1/deployments/{id}/stop",
                "Stop the paper deployment after inspection",
                requires=("deployment_id",),
            ),
        ]
    )
    return tuple(steps)


def describe_public_starter_assets() -> dict[str, tuple[str, ...]]:
    """Return public Starter assets without importing optional ML frameworks."""
    from cadlag_starter.data import sample_asset_path
    from cadlag_starter.models import list_models
    from cadlag_starter.strategies import list_strategies

    model_metadata = list_models()
    strategy_metadata = list_strategies()
    sample_asset_path("sample_ohlcv")
    return {
        "data": ("sample_ohlcv",),
        "feature_recipes": ("sma_rsi",),
        "model_frameworks": tuple(sorted(str(model["framework"]) for model in model_metadata)),
        "models": tuple(sorted(str(model["name"]) for model in model_metadata)),
        "strategies": tuple(sorted(str(strategy["name"]) for strategy in strategy_metadata)),
        "trainers": ("pytorch_basic", "tensorflow_basic"),
    }


def summarize_response_fields(response: object, fields: Sequence[str]) -> dict[str, JsonScalar]:
    """Extract simple fields from an SDK response model or mapping."""
    data = _response_mapping(response)
    summary: dict[str, JsonScalar] = {}
    for field in fields:
        value = data.get(field)
        if _is_json_scalar(value):
            summary[field] = value
    return summary


def summarize_collection_count(values: Sequence[object], *, field: str = "count") -> dict[str, JsonScalar]:
    """Summarize a collection returned by an SDK list method."""
    return {field: len(values)}


def new_scenario_result(config: AcceptanceScenarioConfig) -> AcceptanceScenarioResult:
    """Create an empty result container for a live scenario run."""
    return AcceptanceScenarioResult(config=config, started_at=datetime.now(tz=UTC))


class FullMlFlowScenario:
    """Executable SDK flow over public Starter assets."""

    def __init__(self, client: CadlagClient, config: AcceptanceScenarioConfig) -> None:
        self.client = client
        self.config = config
        self.started_at = datetime.now(tz=UTC)
        self.steps: list[AcceptanceStepResult] = []
        self.artifact_ids: dict[str, str] = {}
        self.run_suffix = _safe_label(config.run_label)
        self.version_tag = f"starter-acceptance-{self.run_suffix}"
        self.symbol = config.symbol.upper()
        self.interval = config.interval
        self.dataset_name = f"{config.dataset_name}-{self.run_suffix}"
        self.feature_set_name = f"{config.feature_set_name}-{self.run_suffix}"
        self.rule_strategy_name = f"{config.rule_strategy_name}-{self.run_suffix}"
        self.risk_profile_name = f"starter-acceptance-risk-{self.run_suffix}"
        self.start_date = ""
        self.end_date = ""
        self.ingest_file_path: Path | None = None

    def run(self) -> AcceptanceScenarioResult:
        """Run the complete SDK-driven ML flow and return captured artifacts."""
        self.stage_probe_platform()
        self.stage_prepare_market_data()
        self.stage_freeze_dataset()
        self.stage_register_feature_set()
        self.stage_register_rule_strategy()

        promoted_strategy_ids: list[str] = []
        for framework in self.config.frameworks:
            self.stage_train_model(framework)
            strategy_id = self.stage_register_model_strategy(framework)
            self.stage_run_backtests(framework)
            self.stage_register_validation_report(framework)
            self.stage_promote_strategy(strategy_id, framework=framework)
            promoted_strategy_ids.append(strategy_id)

        deployment_strategy_id = promoted_strategy_ids[0]
        deployment_id = self.stage_create_paper_deployment(deployment_strategy_id)
        self.stage_inspect_live_session(deployment_id)

        return AcceptanceScenarioResult(
            config=self.config,
            started_at=self.started_at,
            finished_at=datetime.now(tz=UTC),
            steps=self.steps,
            artifact_ids=dict(self.artifact_ids),
        )

    def stage_probe_platform(self) -> None:
        """Verify the platform API is ready."""
        health = self.client.health()
        _record_step(
            self.steps,
            step_name="probe_platform",
            sdk_call="client.health",
            summary=summarize_response_fields(health, ["status", "version"]),
        )

    def _resolve_dataset_target(self) -> _DatasetTarget:
        """Return the stored dataset of the symbol and interval when there is one, else the name to create it under."""
        for dataset in self.client.datasets.list(symbol=self.symbol, data_type="ohlcv", limit=100):
            if dataset.interval == self.interval:
                return {"dataset_id": str(dataset.id)}
        return {"dataset_name": self.dataset_name}

    def stage_prepare_market_data(self) -> None:
        """Load public synthetic bars into the platform and read them back."""
        sample_frame = load_sample_ohlcv()
        self.start_date = str(sample_frame["timestamp"].min().date())
        self.end_date = str(sample_frame["timestamp"].max().date())
        self.ingest_file_path = self._write_ingest_csv(sample_frame)

        ingest_result = self.client.data.ingest(
            source="csv",
            source_id=f"starter-acceptance-csv-{self.run_suffix}",
            symbol=self.symbol,
            interval=self.interval,
            start_date=self.start_date,
            end_date=self.end_date,
            file_path=str(self.ingest_file_path),
            **self._resolve_dataset_target(),
        )
        dataset_id = _require_attr(ingest_result, "dataset_id")
        self.artifact_ids["dataset_id"] = dataset_id
        self.artifact_ids["dataset_name"] = _require_attr(ingest_result, "dataset_name")
        _record_step(
            self.steps,
            step_name="prepare_market_data",
            sdk_call="data.ingest",
            artifact_ids={"dataset_id": dataset_id},
            summary=summarize_response_fields(ingest_result, ["rows_ingested", "questdb_rows", "parquet_rows"]),
        )

        bars = self.client.data.query_ohlcv(
            self.symbol,
            self.interval,
            f"{self.start_date}T00:00:00+00:00",
            f"{self.end_date}T23:59:59+00:00",
            source="auto",
        )
        _record_step(
            self.steps,
            step_name="read_market_data",
            sdk_call="data.query_ohlcv",
            summary=summarize_collection_count(bars, field="bar_count"),
        )

        catalog = self.client.data.get_catalog()
        _record_step(
            self.steps,
            step_name="inspect_data_catalog",
            sdk_call="data.get_catalog",
            summary={"symbol_count": len(catalog.symbols)},
        )

    def stage_freeze_dataset(self) -> None:
        """Create an immutable dataset version for the ingested bars."""
        dataset_id = self.artifact_ids["dataset_id"]
        version = self.client.datasets.freeze(
            dataset_id,
            version_tag=self.version_tag,
            start_date=self.start_date,
            end_date=self.end_date,
            metadata={"source": self.version_tag},
        )
        dataset_version_id = _require_attr(version, "id")
        self.artifact_ids["dataset_version_id"] = dataset_version_id
        _record_step(
            self.steps,
            step_name="freeze_dataset",
            sdk_call="datasets.freeze",
            artifact_ids={"dataset_version_id": dataset_version_id},
            summary=summarize_response_fields(version, ["status", "row_count"]),
        )
        resolved = self.client.datasets.resolve_version(dataset_version_id)
        _record_step(
            self.steps,
            step_name="resolve_dataset_version",
            sdk_call="datasets.resolve_version",
            summary=summarize_response_fields(resolved, ["status", "version_tag"]),
        )

    def stage_register_feature_set(self) -> None:
        """Register the public SMA/RSI feature recipe."""
        feature_payload = feature_config_payload(
            name=self.feature_set_name, fast_window=10, slow_window=30, rsi_window=14
        )
        feature_payload["feature_lookback"] = 29
        feature_definition = self.client.feature_sets.register(**feature_payload)
        feature_set_definition_id = _require_attr(feature_definition, "id")
        self.artifact_ids["feature_set_definition_id"] = feature_set_definition_id
        _record_step(
            self.steps,
            step_name="register_feature_set",
            sdk_call="feature_sets.register",
            artifact_ids={"feature_set_definition_id": feature_set_definition_id},
            summary=summarize_response_fields(feature_definition, ["feature_lookback"]),
        )

    def stage_register_rule_strategy(self) -> str:
        """Register the public rule strategy metadata as a non-ML comparison asset."""
        risk_profile_id = self._resolve_risk_profile_id()
        strategy = self.client.strategies.register(
            strategy_name=self.rule_strategy_name,
            version_tag=f"{self.version_tag}-rule",
            model_versions=[],
            symbol=self.symbol,
            timeframes=[_timeframe_minutes(self.interval)],
            risk_profile_id=risk_profile_id,
            adapter_class="ThresholdStrategyAdapter",
            metadata={
                "starter_strategy": "cadlag_starter.strategies.sma_crossover.SMACrossoverStrategy",
                "source": self.version_tag,
            },
        )
        strategy_id = _require_attr(strategy, "id")
        self.artifact_ids["rule_strategy_id"] = strategy_id
        _record_step(
            self.steps,
            step_name="register_rule_strategy",
            sdk_call="strategies.register",
            artifact_ids={"rule_strategy_id": strategy_id},
            summary=summarize_response_fields(strategy, ["status", "adapter_class"]),
        )
        return strategy_id

    def stage_train_model(self, framework: str) -> None:
        """Start a training pipeline for one public Starter model framework."""
        payload = self._training_payload(framework)
        started_run = self.client.pipeline.start_training(**payload)
        started_run_id = _require_attr(started_run, "id")
        completed_run = _wait_for_pipeline_run(
            self.client,
            started_run_id,
            timeout_seconds=self.config.timeout_seconds,
            poll_interval_seconds=self.config.poll_interval_seconds,
        )
        model_version_id = _require_pipeline_output(completed_run, "model_version_id")
        feature_set_version_id = _require_pipeline_output(completed_run, "feature_set_version_id")
        model = self.client.models.get(model_version_id)
        feature_version = self.client.feature_sets.resolve_version(feature_set_version_id)
        model_version_tag = _require_attr(model, "version_tag")

        self.artifact_ids[f"{framework}_pipeline_run_id"] = _require_attr(completed_run, "id")
        self.artifact_ids[f"{framework}_model_version_id"] = model_version_id
        self.artifact_ids[f"{framework}_feature_set_version_id"] = feature_set_version_id
        self.artifact_ids[f"{framework}_model_version_tag"] = model_version_tag
        self.artifact_ids.setdefault("feature_set_version_id", feature_set_version_id)
        _record_step(
            self.steps,
            step_name=f"train_{framework}_model",
            sdk_call="pipeline.start_training",
            artifact_ids={
                f"{framework}_pipeline_run_id": _require_attr(completed_run, "id"),
            },
            summary=summarize_response_fields(completed_run, ["status", "pipeline_type"]),
        )
        _record_step(
            self.steps,
            step_name=f"read_{framework}_pipeline_run",
            sdk_call="pipeline.get_run",
            artifact_ids={
                f"{framework}_model_version_id": model_version_id,
                f"{framework}_feature_set_version_id": feature_set_version_id,
            },
            summary=summarize_response_fields(completed_run, ["status", "pipeline_type"]),
        )
        _record_step(
            self.steps,
            step_name=f"read_{framework}_model",
            sdk_call="models.get",
            summary=summarize_response_fields(model, ["framework", "status", "version_tag"]),
        )
        _record_step(
            self.steps,
            step_name=f"resolve_{framework}_feature_version",
            sdk_call="feature_sets.resolve_version",
            summary=summarize_response_fields(feature_version, ["status", "version_tag", "row_count"]),
        )

    def stage_register_model_strategy(self, framework: str) -> str:
        """Register a prediction strategy bound to a model version tag."""
        risk_profile_id = self.artifact_ids["risk_profile_id"]
        model_version_tag = self.artifact_ids[f"{framework}_model_version_tag"]
        strategy = self.client.strategies.register(
            strategy_name=f"{self.config.model_strategy_prefix}-{framework}-{self.run_suffix}",
            version_tag=f"{self.version_tag}-{framework}",
            model_versions=[model_version_tag],
            symbol=self.symbol,
            timeframes=[_timeframe_minutes(self.interval)],
            risk_profile_id=risk_profile_id,
            adapter_class="ThresholdStrategyAdapter",
            selected_params={"buy_threshold": 0.01, "sell_threshold": -0.01},
            expected_output_schema={"output_type": "regression", "expected_dims": [1]},
            metadata={"adapter_module": "cadlag_starter.strategies.threshold_ml", "source": self.version_tag},
        )
        strategy_id = _require_attr(strategy, "id")
        self.artifact_ids[f"{framework}_strategy_id"] = strategy_id
        _record_step(
            self.steps,
            step_name=f"register_{framework}_strategy",
            sdk_call="strategies.register",
            artifact_ids={f"{framework}_strategy_id": strategy_id},
            summary=summarize_response_fields(strategy, ["status", "adapter_class"]),
        )
        return strategy_id

    def stage_run_backtests(self, framework: str) -> None:
        """Run research and promotion-grade backtests for one framework."""
        base_payload = self._backtest_payload(framework)
        research = self.client.backtest.run(**base_payload)
        research_run_id = _require_attr(research, "run_id")
        self.artifact_ids[f"{framework}_research_backtest_id"] = research_run_id
        _record_step(
            self.steps,
            step_name=f"run_{framework}_research_backtest",
            sdk_call="backtest.run",
            artifact_ids={f"{framework}_research_backtest_id": research_run_id},
            summary=summarize_response_fields(research, ["mode", "promotion_grade", "sharpe_ratio"]),
        )

        promotion = self.client.backtest.run(
            **{
                **base_payload,
                "mode": "simulation",
                "promotion_grade": True,
                "use_platform_portfolio": True,
            }
        )
        promotion_run_id = _require_attr(promotion, "run_id")
        self.artifact_ids[f"{framework}_promotion_backtest_id"] = promotion_run_id
        _record_step(
            self.steps,
            step_name=f"run_{framework}_promotion_backtest",
            sdk_call="backtest.run",
            artifact_ids={f"{framework}_promotion_backtest_id": promotion_run_id},
            summary=summarize_response_fields(promotion, ["mode", "promotion_grade", "sharpe_ratio"]),
        )

        fetched = self.client.backtest.get_result(promotion_run_id)
        listed = self.client.backtest.list_results(strategy_version_id=self.artifact_ids[f"{framework}_strategy_id"])
        _record_step(
            self.steps,
            step_name=f"read_{framework}_backtest",
            sdk_call="backtest.get_result",
            summary=summarize_response_fields(fetched, ["mode", "total_trades"]),
        )
        _record_step(
            self.steps,
            step_name=f"list_{framework}_backtests",
            sdk_call="backtest.list_results",
            summary=summarize_collection_count(listed, field="result_count"),
        )

    def stage_register_validation_report(self, framework: str) -> str:
        """Register a passing trading report for one promoted backtest."""
        backtest = self.client.backtest.get_result(self.artifact_ids[f"{framework}_promotion_backtest_id"])
        report = self.client.validation.register_report(
            report_type="TRADING",
            report_subtype="ACCEPTANCE",
            pass_fail="PASS",
            promotion_eligible=True,
            model_version_id=self.artifact_ids[f"{framework}_model_version_id"],
            strategy_version_id=self.artifact_ids[f"{framework}_strategy_id"],
            dataset_version_id=self.artifact_ids["dataset_version_id"],
            feature_set_version_id=self.artifact_ids[f"{framework}_feature_set_version_id"],
            backtest_run_id=self.artifact_ids[f"{framework}_promotion_backtest_id"],
            sharpe_ratio=getattr(backtest, "sharpe_ratio", None),
            max_drawdown=getattr(backtest, "max_drawdown", None),
            win_rate=getattr(backtest, "win_rate", None),
            profit_factor=getattr(backtest, "profit_factor", None),
            total_trades=getattr(backtest, "total_trades", None),
            metadata={"source": self.version_tag, "framework": framework},
        )
        report_id = _require_attr(report, "id")
        self.artifact_ids[f"{framework}_validation_report_id"] = report_id
        _record_step(
            self.steps,
            step_name=f"register_{framework}_validation_report",
            sdk_call="validation.register_report",
            artifact_ids={f"{framework}_validation_report_id": report_id},
            summary=summarize_response_fields(report, ["pass_fail", "promotion_eligible"]),
        )
        eligibility = self.client.validation.get_promotion_eligibility(self.artifact_ids[f"{framework}_strategy_id"])
        _record_step(
            self.steps,
            step_name=f"check_{framework}_promotion",
            sdk_call="validation.get_promotion_eligibility",
            summary=summarize_response_fields(eligibility, ["eligible", "reason"]),
        )
        return report_id

    def stage_promote_strategy(self, strategy_id: str, *, framework: str) -> None:
        """Promote one strategy through the paper-trading lifecycle stage."""
        testing = self.client.strategies.update_status(strategy_id, "TESTING", reason=self.version_tag)
        validated = self.client.strategies.update_status(
            strategy_id,
            "VALIDATED",
            reason=self.version_tag,
            validated_bindings_id=self.artifact_ids[f"{framework}_promotion_backtest_id"],
        )
        paper = self.client.strategies.update_status(strategy_id, "PAPER_TRADING", reason=self.version_tag)
        _record_step(
            self.steps,
            step_name=f"promote_{framework}_strategy",
            sdk_call="strategies.update_status",
            summary={
                "testing_status": str(getattr(testing, "status", "")),
                "validated_status": str(getattr(validated, "status", "")),
                "paper_status": str(getattr(paper, "status", "")),
            },
        )

    def stage_create_paper_deployment(self, strategy_id: str) -> str:
        """Create a single-chain paper deployment for a promoted strategy."""
        deployment = self.client.deployments.create(strategy_version_id=strategy_id, mode="paper", initial_cash=5000.0)
        deployment_id = _require_attr(deployment, "id")
        session_id = _first_chain_session_id(deployment)
        self.artifact_ids["deployment_id"] = deployment_id
        self.artifact_ids["session_id"] = session_id
        _record_step(
            self.steps,
            step_name="create_paper_deployment",
            sdk_call="deployments.create",
            artifact_ids={"deployment_id": deployment_id, "session_id": session_id},
            summary=summarize_response_fields(deployment, ["mode", "status", "chain_count"]),
        )
        return deployment_id

    def stage_inspect_live_session(self, deployment_id: str) -> None:
        """Read paper-session state and stop the deployment."""
        deployment = self.client.deployments.get(deployment_id)
        sessions = _wait_for_live_sessions(
            self.client,
            deployment_id,
            timeout_seconds=min(self.config.timeout_seconds, 60.0),
            poll_interval_seconds=self.config.poll_interval_seconds,
        )
        session_id = _require_attr(sessions[0], "id")
        session = self.client.live.get_session(session_id)
        metrics = self.client.live.get_metrics(session_id)
        orders = self.client.live.get_orders(session_id)
        fills = self.client.live.get_fills(session_id)
        positions = self.client.live.get_positions(session_id)
        deployments = self.client.deployments.list(limit=25)
        audit_events = self.client.audit.query(entity_id=deployment_id, limit=25)
        stopped = self.client.deployments.stop(deployment_id)

        self.artifact_ids["session_id"] = session_id
        _record_step(
            self.steps,
            step_name="read_deployment",
            sdk_call="deployments.get",
            summary=summarize_response_fields(deployment, ["mode", "status", "chain_count"]),
        )
        _record_step(
            self.steps,
            step_name="read_live_session",
            sdk_call="live.get_session",
            artifact_ids={"session_id": session_id},
            summary=summarize_response_fields(session, ["mode", "status"]),
        )
        _record_step(
            self.steps,
            step_name="list_live_sessions",
            sdk_call="live.list_sessions",
            summary=summarize_collection_count(sessions, field="session_count"),
        )
        _record_step(
            self.steps, step_name="read_live_metrics", sdk_call="live.get_metrics", summary={"equity": metrics.equity}
        )
        _record_step(
            self.steps,
            step_name="list_deployments",
            sdk_call="deployments.list",
            summary=summarize_collection_count(deployments, field="deployment_count"),
        )
        _record_step(
            self.steps,
            step_name="read_live_orders",
            sdk_call="live.get_orders",
            summary=summarize_collection_count(orders, field="order_count"),
        )
        _record_step(
            self.steps,
            step_name="read_live_fills",
            sdk_call="live.get_fills",
            summary=summarize_collection_count(fills, field="fill_count"),
        )
        _record_step(
            self.steps,
            step_name="read_live_positions",
            sdk_call="live.get_positions",
            summary=summarize_collection_count(positions, field="position_count"),
        )
        _record_step(
            self.steps,
            step_name="query_audit_events",
            sdk_call="audit.query",
            summary=summarize_collection_count(audit_events, field="audit_event_count"),
        )
        _record_step(
            self.steps,
            step_name="stop_paper_deployment",
            sdk_call="deployments.stop",
            summary=summarize_response_fields(stopped, ["status"]),
        )

    def _resolve_risk_profile_id(self) -> str:
        existing = self.artifact_ids.get("risk_profile_id")
        if existing is not None:
            return existing
        profiles = self.client.risk.list_profiles(active_only=True)
        _record_step(
            self.steps,
            step_name="list_risk_profiles",
            sdk_call="risk.list_profiles",
            summary=summarize_collection_count(profiles, field="profile_count"),
        )
        for profile in profiles:
            if str(getattr(profile, "name", "")) == self.risk_profile_name:
                risk_profile_id = _require_attr(profile, "id")
                self.artifact_ids["risk_profile_id"] = risk_profile_id
                return risk_profile_id
        created = self.client.risk.create_profile(name=self.risk_profile_name, metadata={"source": self.version_tag})
        risk_profile_id = _require_attr(created, "id")
        self.artifact_ids["risk_profile_id"] = risk_profile_id
        _record_step(
            self.steps,
            step_name="create_risk_profile",
            sdk_call="risk.create_profile",
            artifact_ids={"risk_profile_id": risk_profile_id},
            summary=summarize_response_fields(created, ["name", "is_active"]),
        )
        return risk_profile_id

    def _training_payload(self, framework: str) -> dict[str, Any]:
        if framework not in _FRAMEWORK_TRAINERS:
            raise ValueError(f"unsupported framework: {framework}")
        return {
            "model_name": f"starter_{framework}_basic_lstm_{self.run_suffix}",
            "framework": framework,
            "feature_set_definition_id": self.artifact_ids["feature_set_definition_id"],
            "dataset_id": self.artifact_ids["dataset_id"],
            "dataset_version_id": self.artifact_ids["dataset_version_id"],
            "trainer_module_path": _FRAMEWORK_TRAINERS[framework],
            "label": {
                "name": "starter_acceptance_next_return",
                "builder": "cadlag_sdk.labels:ForwardReturn",
                "params": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "next_return"},
            },
            "label_check_rows": 5,
            "symbol": self.symbol,
            "interval": self.interval,
            "run_label": f"starter-acceptance-{framework}-{self.run_suffix}",
            "validation_split": 0.5,
            "trainer_val_fraction": 0.2,
            # A model trained on the synthetic sample need not beat a naive forecast.
            "validation_config": {"beat_naive_forecast": None},
            # Every training default is named, so the run reports none and raises no warning.
            "hyperparameters": {
                "epochs": 3,
                "batch_size": 16,
                "learning_rate": 0.001,
                "window_size": 16,
                "device": "cpu",
                "feature_columns": ["sma_fast", "sma_slow", "rsi"],
                "output_type": "regression",
                "output_dims": [1],
            },
        }

    def _backtest_payload(self, framework: str) -> dict[str, Any]:
        return {
            "mode": "research",
            "promotion_grade": False,
            "use_ml": True,
            "strategy_version_id": self.artifact_ids[f"{framework}_strategy_id"],
            "symbol": self.symbol,
            "interval": self.interval,
            "start_date": f"{self.start_date}T00:00:00+00:00",
            "end_date": f"{self.end_date}T23:59:59+00:00",
            "dataset_version_id": self.artifact_ids["dataset_version_id"],
            "feature_set_version_id": self.artifact_ids[f"{framework}_feature_set_version_id"],
            "risk_profile_id": self.artifact_ids["risk_profile_id"],
            "initial_cash": 5000.0,
        }

    def _write_ingest_csv(self, sample_frame: Any) -> Path:
        output_path = Path(tempfile.gettempdir()) / f"cadlag_acceptance_{self.run_suffix}.csv"
        if self.config.run_label:
            parquet_path = Path(tempfile.gettempdir()) / f"cadlag_acceptance_{self.run_suffix}.parquet"
            write_sample_ohlcv(parquet_path, rows=max(len(sample_frame), 240))
            sample_frame = load_sample_ohlcv(parquet_path)
        export_frame = sample_frame.copy()
        export_frame["datetime"] = export_frame["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
        export_frame.loc[:, ["datetime", "open", "high", "low", "close", "volume"]].to_csv(output_path, index=False)
        return output_path


def run_full_ml_flow(
    client: CadlagClient,
    config: AcceptanceScenarioConfig | None = None,
) -> AcceptanceScenarioResult:
    """Run the full ML acceptance scenario with the supplied SDK client."""
    scenario = FullMlFlowScenario(client, config or load_acceptance_config())
    return scenario.run()


def _step(
    name: str,
    client: str,
    method: str,
    http_method: HttpMethod,
    api_path: str,
    purpose: str,
    *,
    requires: tuple[str, ...] = (),
    produces: tuple[str, ...] = (),
    starter_assets: tuple[str, ...] = (),
) -> AcceptanceRouteStep:
    return AcceptanceRouteStep(
        name=name,
        client=client,
        method=method,
        http_method=http_method,
        api_path=api_path,
        purpose=purpose,
        requires=requires,
        produces=produces,
        starter_assets=starter_assets,
    )


def _response_mapping(response: object) -> Mapping[str, object]:
    if isinstance(response, Mapping):
        return response
    model_dump = getattr(response, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="json")
        if isinstance(dumped, Mapping):
            return dumped
    return {}


def _is_json_scalar(value: object) -> TypeGuard[JsonScalar]:
    return value is None or isinstance(value, (str, int, float, bool))


def _record_step(
    steps: list[AcceptanceStepResult],
    *,
    step_name: str,
    sdk_call: str,
    ok: bool = True,
    artifact_ids: Mapping[str, str] | None = None,
    summary: Mapping[str, JsonScalar] | None = None,
    message: str | None = None,
) -> None:
    steps.append(
        AcceptanceStepResult(
            step_name=step_name,
            sdk_call=sdk_call,
            ok=ok,
            artifact_ids=dict(artifact_ids or {}),
            summary=dict(summary or {}),
            message=message,
        )
    )


def _require_attr(response: object, field: str) -> str:
    data = _response_mapping(response)
    value = data.get(field) if data else getattr(response, field, None)
    if value is None or value == "":
        raise AssertionError(f"SDK response did not include required field: {field}")
    return str(value)


def _require_pipeline_output(run: object, field: str) -> str:
    result = getattr(run, "result", None)
    if isinstance(result, Mapping):
        output = result.get("output")
        if isinstance(output, Mapping):
            value = output.get(field)
            if value is not None and value != "":
                return str(value)
    raise AssertionError(f"pipeline run did not produce required output: {field}")


def _wait_for_pipeline_run(
    client: CadlagClient,
    run_id: str,
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
) -> object:
    deadline = time.monotonic() + timeout_seconds
    last_run: object | None = None
    while time.monotonic() <= deadline:
        last_run = client.pipeline.get_run(run_id)
        status = str(getattr(last_run, "status", ""))
        if status in _TERMINAL_PIPELINE_STATUSES:
            if status != "COMPLETED":
                raise AssertionError(f"pipeline run {run_id} ended with status {status}: {_pipeline_error(last_run)}")
            return last_run
        time.sleep(poll_interval_seconds)
    raise TimeoutError(f"pipeline run {run_id} did not complete in {timeout_seconds:.1f}s")


def _pipeline_error(run: object) -> object:
    error = getattr(run, "error", None)
    if error is not None:
        return error
    result = getattr(run, "result", None)
    if isinstance(result, Mapping):
        return result.get("error")
    return None


def _wait_for_live_sessions(
    client: CadlagClient,
    deployment_id: str,
    *,
    timeout_seconds: float,
    poll_interval_seconds: float,
) -> Sequence[object]:
    deadline = time.monotonic() + timeout_seconds
    sessions: Sequence[object] = []
    while time.monotonic() <= deadline:
        sessions = client.live.list_sessions(deployment_id=deployment_id)
        if sessions:
            return sessions
        time.sleep(poll_interval_seconds)
    raise TimeoutError(f"deployment {deployment_id} did not expose a live session in {timeout_seconds:.1f}s")


def _first_chain_session_id(deployment: object) -> str:
    chains = getattr(deployment, "chains", None)
    if not isinstance(chains, Sequence) or not chains:
        raise AssertionError("deployment response did not include a chain session")
    return _require_attr(chains[0], "session_id")


def _timeframe_minutes(interval: str) -> int:
    try:
        return _TIMEFRAME_MINUTES_BY_INTERVAL[interval]
    except KeyError as exc:
        raise ValueError(f"unsupported interval: {interval}") from exc


def _safe_label(value: str) -> str:
    safe = "".join(char.lower() if char.isalnum() else "-" for char in value).strip("-")
    return safe or _default_run_label()
