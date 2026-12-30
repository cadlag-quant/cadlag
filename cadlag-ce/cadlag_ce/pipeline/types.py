# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Pipeline-scoped data types and request objects."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.config import PipelineSettings
from cadlag_ce.core.validation_criteria import FLOAT_CRITERIA, PREDICTIVE_CRITERIA, TRADING_CRITERIA

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from cadlag_ce.core.domain import FillSimConfig
    from cadlag_sdk.labels import LabelSpec


EMPTY_STAGE_ERROR = "Training stage failed"
"""The error recorded for a training stage or a feature build that failed with an empty error text."""


class PipelineError(Exception):
    """Base exception for pipeline failures."""


@dataclass
class PipelineRunStatus:
    """Combined run metadata and per-stage execution status."""

    run: Any
    stages: list[Any]
    progress: float = 0.0
    current_stage: str | None = None


@dataclass
class StageResult:
    """Outcome of a single pipeline stage."""

    status: str
    output: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class PipelineResult:
    """Outcome of a full pipeline run."""

    status: str
    stage: str | None = None
    output: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class PredictiveMetrics:
    """Predictive validation metrics populated according to output type."""

    output_type: str
    accuracy: float | None = None
    f1_score: float | None = None
    precision: float | None = None
    recall: float | None = None
    majority_class: int | None = None
    majority_class_accuracy: float | None = None
    mae: float | None = None
    rmse: float | None = None
    r_squared: float | None = None
    naive_forecast_rmse: float | None = None
    per_output_metrics: dict[str, dict[str, float]] | None = None
    leakage_findings: dict[str, Any] | None = None
    leakage_detected: bool = False
    # None means the overlap was not measured, which differs from a measured 0.
    overlap_bars: int | None = None


@dataclass
class TradingMetrics:
    """Trading validation metrics computed by validation stages."""

    sharpe_ratio: float
    max_drawdown: float
    profit_factor: float | None
    win_rate: float
    total_pnl: float
    total_trades: int
    total_return: float = 0.0
    # The net quantity of the run's symbol held after the last bar: positive long, negative short, 0.0 flat.
    ending_position: float = 0.0


@dataclass
class TrainingConfig:
    """Typed form of the ``pipeline.training_defaults`` setting; it has no default of its own."""

    epochs: int
    batch_size: int
    learning_rate: float
    window_size: int
    device: str


def default_training_config() -> TrainingConfig:
    """Return the training defaults the platform settings hold."""

    # Read as the server's settings read them, so a run uses the values that settings loading checked.
    settings = PipelineSettings().training_defaults
    return TrainingConfig(
        epochs=settings.epochs,
        batch_size=settings.batch_size,
        learning_rate=settings.learning_rate,
        window_size=settings.window_size,
        device=settings.device,
    )


def training_default_warning(key: str, value: Any) -> str:
    """Return the run warning for one training default the platform filled.

    A string value is written as is, any other value as JSON.
    """

    rendered = value if isinstance(value, str) else json.dumps(value, default=str)
    return f"Training default applied: {key}={rendered}"



@dataclass
class ValidationConfig:
    """Validation criteria a gate applies; ``None`` switches a criterion off."""

    min_sharpe: float | None
    max_drawdown: float | None
    min_profit_factor: float | None
    min_total_trades: int | None
    min_win_rate: float | None
    min_total_return: float | None
    min_accuracy: float | None
    min_f1: float | None
    min_precision: float | None
    min_recall: float | None
    beat_majority_class: bool | None
    max_accuracy: float | None
    min_r_squared: float | None
    max_mae: float | None
    max_rmse: float | None
    beat_naive_forecast: bool | None
    max_r_squared: float | None
    max_overlap_bars: int | None
    extras: dict[str, Any] = field(default_factory=dict)


def validation_defaults(policy: str) -> ValidationConfig:
    """Return the default criteria the platform settings hold for *policy*, ``standard`` or ``holding``.

    The policy decides the trading criteria only; the predictive criteria are the same under both.

    Raises:
        ValueError: If *policy* is neither ``standard`` nor ``holding``.
    """
    if policy not in ("standard", "holding"):
        raise ValueError(f"the validation policy must be 'standard' or 'holding', got {policy!r}")
    # Read as the server's settings read them, so a gate judges by the values that settings loading checked.
    settings = PipelineSettings().validation_defaults
    return ValidationConfig(**settings.predictive, **(settings.standard if policy == "standard" else settings.holding))


def applied_criteria(requested: Mapping[str, Any] | None, policy: str = "standard") -> ValidationConfig:
    """Return the default criteria with the request's own keys over them, a key set to ``None`` included."""
    return replace(validation_defaults(policy), **dict(requested or {}))


def criteria_record(criteria: ValidationConfig, names: Sequence[str]) -> dict[str, Any]:
    """Return the applied value of each named criterion, ``None`` for one that is off."""
    return {name: getattr(criteria, name) for name in names}



# The metric each criterion reads, then the baseline each baseline switch compares it with.
_JUDGED_METRIC: dict[str, str] = {
    "min_accuracy": "accuracy",
    "min_f1": "f1_score",
    "min_precision": "precision",
    "min_recall": "recall",
    "beat_majority_class": "accuracy",
    "max_accuracy": "accuracy",
    "min_r_squared": "r_squared",
    "max_mae": "mae",
    "max_rmse": "rmse",
    "beat_naive_forecast": "rmse",
    "max_r_squared": "r_squared",
    "max_overlap_bars": "overlap_bars",
    "min_sharpe": "sharpe_ratio",
    "max_drawdown": "drawdown size",
    "min_profit_factor": "profit_factor",
    "min_total_trades": "total_trades",
    "min_win_rate": "win_rate",
    "min_total_return": "total_return",
}
_BASELINE_METRIC: dict[str, str] = {
    "beat_majority_class": "majority_class_accuracy",
    "beat_naive_forecast": "naive_forecast_rmse",
}


def _criterion_miss(name: str, limit: Any, values: Mapping[str, Any], output: str | None = None) -> str | None:
    """Return why *values* miss the criterion *name*, or ``None`` when they meet it or it is off."""
    # A baseline switch set to false is off, as null is.
    if limit is None or limit is False:
        return None
    label = f"{name} ({output})" if output is not None else name
    metric = _JUDGED_METRIC[name]
    value = values.get(metric)
    if value is None:
        return f"{label}: {metric} was not measured"
    baseline = _BASELINE_METRIC.get(name)
    if baseline is not None:
        reference = values.get(baseline)
        if reference is None:
            return f"{label}: {baseline} was not measured"
        better = value > reference if name == "beat_majority_class" else value < reference
        return None if better else f"{label}: {metric} {value} does not beat {baseline} {reference}"
    # Written as what passes, so a value that is not a number fails.
    if name.startswith("min_"):
        return None if value >= limit else f"{label}: {metric} {value} is not at least {limit}"
    return None if value <= limit else f"{label}: {metric} {value} is not at most {limit}"


def predictive_misses(metrics: PredictiveMetrics, criteria: ValidationConfig, outputs: Sequence[str]) -> list[str]:
    """Return each reason *metrics* fail the predictive gate; an empty list is a pass.

    Args:
        metrics: The measured values, with the output type that decides which criteria apply.
        criteria: The criteria applied.
        outputs: The outputs a multi-output model must have, each judged on its own; read for that type only.

    Raises:
        PipelineError: If the output type is unknown.
    """
    names = PREDICTIVE_CRITERIA.get(metrics.output_type)
    if names is None:
        raise PipelineError(f"Unknown output_type: {metrics.output_type}")
    misses: list[str | None] = ["leakage_detected: the metrics report leakage"] if metrics.leakage_detected else []
    per_output = metrics.per_output_metrics or {}
    for name in names:
        limit = getattr(criteria, name)
        if metrics.output_type != "multi_output" or name not in FLOAT_CRITERIA:
            misses.append(_criterion_miss(name, limit, vars(metrics)))
        elif outputs:
            misses.extend(_criterion_miss(name, limit, per_output.get(output, {}), output) for output in outputs)
        else:
            # With no output to judge, a criterion that is on has no metric to read.
            misses.append(_criterion_miss(name, limit, {}))
    return [miss for miss in misses if miss is not None]


def trading_misses(metrics: TradingMetrics, criteria: ValidationConfig) -> list[str]:
    """Return each reason *metrics* fail the trading gate; an empty list is a pass.

    The drawdown is judged by its size. A run with closed trades and no losing one has no profit factor and passes
    ``min_profit_factor``; a run with no closed trade fails it.
    """
    # The stored drawdown is negative and the cap is not.
    values = {**vars(metrics), _JUDGED_METRIC["max_drawdown"]: abs(metrics.max_drawdown)}
    misses: list[str | None] = []
    for name in TRADING_CRITERIA:
        limit = getattr(criteria, name)
        if name == "min_profit_factor" and limit is not None and metrics.total_trades == 0:
            misses.append(f"{name}: the run closed no trade")
        elif name != "min_profit_factor" or metrics.profit_factor is not None:
            misses.append(_criterion_miss(name, limit, values))
    return [miss for miss in misses if miss is not None]



def validation_policy(ending_position: float, closed_trades: int, standard_min_total_trades: int | None) -> str:
    """Return the policy whose defaults judge a run's trading report, ``standard`` or ``holding``.

    Args:
        ending_position: The net quantity the run still held after its last bar.
        closed_trades: The trades the run closed.
        standard_min_total_trades: The ``min_total_trades`` default of the ``standard`` policy; ``None`` when it is off.
    """
    if standard_min_total_trades is None or ending_position == 0 or closed_trades >= standard_min_total_trades:
        return "standard"
    return "holding"


@dataclass
class ValidationContext:
    """Context threaded through validation pipeline stages."""

    run_id: str
    model_version_id: str | None
    strategy_version_id: str
    dataset_version_id: str
    feature_set_version_id: str
    requested_criteria: dict[str, Any]
    predictive_metrics: PredictiveMetrics | None = None
    chained_label_set_version_id: str | None = None
    risk_profile_id: str | None = None
    chained_experiment_id: str | None = None
    # The request's costs; None leaves the choice to the risk profile, then the platform default.
    fill_sim_config: FillSimConfig | None = None
    window_start: datetime | None = None
    window_end: datetime | None = None
    # Whether a training run started this one on its own validation partition.
    chained: bool = False
    # The version tags of the models whose training range was not known when the run was admitted.
    unchecked_models: list[str] = field(default_factory=list)
    _services: dict[str, Any] = field(default_factory=dict, repr=False)
    policy: str | None = None
    config: ValidationConfig | None = None
    ohlcv: Any = None
    features: Any = None
    symbol: str | None = None
    interval: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    backtest_result: Any = None
    trading_metrics: TradingMetrics | None = None
    baseline_comparison: dict[str, Any] | None = None

    def to_result_dict(self) -> dict[str, Any]:
        return {
            "trading_metrics": self.trading_metrics.__dict__ if self.trading_metrics else None,
            "baseline_comparison": self.baseline_comparison,
            "predictive_metrics": self.predictive_metrics.__dict__ if self.predictive_metrics else None,
        }


@dataclass
class TrainingContext:
    """Context threaded through training pipeline stages."""

    run_id: str
    feature_set_definition_id: str
    model_name: str
    framework: str
    trainer_module: str
    symbol: str | None = None
    interval: str | None = None
    dataset_id: str | None = None
    training_config: dict[str, Any] = field(default_factory=dict)
    chain_validation: bool = False
    strategy_version_id: str | None = None
    strategy_name: str | None = None
    adapter_class: str = "ThresholdStrategyAdapter"
    selected_params: dict[str, Any] | None = None
    timeframes: list[int] | None = None
    risk_profile_id: str | None = None
    fill_sim_config: FillSimConfig | None = None
    experiment_id: str | None = None
    label: LabelSpec | None = None
    label_check_rows: int | None = None
    class_mapping: dict[int, str] | None = None
    train_start: datetime | None = None
    train_end: datetime | None = None
    val_start: datetime | None = None
    val_end: datetime | None = None
    validation_split: float = 0.2
    trainer_val_fraction: float = 0.1
    dataset_split_mode: str = "auto_ratio"
    ingestion_ref: str | None = None
    purge_gap_bars: int = 0
    dataset_version_id: str | None = None
    val_dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    val_feature_set_version_id: str | None = None
    materialized_feature_path: str | None = None
    val_materialized_feature_path: str | None = None
    val_window_start: datetime | None = None
    val_window_end: datetime | None = None
    train_data: Any = None
    val_data: Any = None
    model_version_id: str | None = None
    predictive_metrics: PredictiveMetrics | None = None
    predictive_pass: bool = False
    chained_validation_run_id: str | None = None
    schema_validation: dict[str, Any] | None = None
    feature_lookback_override: int | None = None
    label_schema: dict[str, Any] | None = None
    label_columns: list[str] | None = None
    label_set_definition_id: str | None = None
    label_set_version_id: str | None = None
    val_label_set_version_id: str | None = None
    label_path: str | None = None
    val_label_path: str | None = None
    training_defaults_applied: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    validation_config: dict[str, Any] = field(default_factory=dict)

    def to_result_dict(self) -> dict[str, Any]:
        return {
            "model_version_id": self.model_version_id,
            "dataset_version_id": self.dataset_version_id,
            "feature_set_version_id": self.feature_set_version_id,
            "val_feature_set_version_id": self.val_feature_set_version_id,
            "label_set_version_id": self.label_set_version_id,
            "val_label_set_version_id": self.val_label_set_version_id,
            "predictive_metrics": self.predictive_metrics.__dict__ if self.predictive_metrics else None,
            "predictive_pass": self.predictive_pass,
            "chained_validation_run_id": self.chained_validation_run_id,
        }


@dataclass
class TrainingPipelineRequest:
    """Request to run the training pipeline."""

    model_name: str
    framework: str
    feature_set_definition_id: str
    trainer_module_path: str
    label: LabelSpec
    label_check_rows: int | None = None
    class_mapping: dict[int, str] | None = None
    dataset_id: str | None = None
    symbol: str | None = None
    interval: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    dataset_split_mode: str = "auto_ratio"
    train_start: datetime | None = None
    train_end: datetime | None = None
    val_start: datetime | None = None
    val_end: datetime | None = None
    validation_split: float = 0.2
    trainer_val_fraction: float = 0.1
    val_dataset_version_id: str | None = None
    val_feature_set_version_id: str | None = None
    ingestion_ref: str | None = None
    purge_gap_bars: int = 0
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    chain_validation: bool = False
    strategy_name: str | None = None
    adapter_class: str = "ThresholdStrategyAdapter"
    selected_params: dict[str, Any] | None = None
    timeframes: list[int] | None = None
    risk_profile_id: str | None = None
    # The costs of the chained validation run, passed to it unchanged.
    fill_sim_config: FillSimConfig | None = None
    run_label: str | None = None
    experiment_id: str | None = None
    validation_config: dict[str, Any] | None = None


@dataclass(kw_only=True)
class ValidationPipelineRequest:
    """Request to run the validation pipeline."""

    model_version_id: str | None = None
    strategy_version_id: str | None = None
    strategy_name: str | None = None
    adapter_class: str | None = None
    selected_params: dict[str, Any] | None = None
    timeframes: list[int] | None = None
    dataset_version_id: str
    feature_set_version_id: str
    window_start: datetime | None = None
    window_end: datetime | None = None
    risk_profile_id: str | None = None
    fill_sim_config: FillSimConfig | None = None
    chained_predictive_metrics: PredictiveMetrics | None = None
    chained_label_set_version_id: str | None = None
    chained_experiment_id: str | None = None
    validation_config: dict[str, Any] | None = None
    run_label: str | None = None
