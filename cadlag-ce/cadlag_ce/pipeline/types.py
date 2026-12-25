# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Pipeline-scoped data types and request objects."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Annotated, Any

from pydantic import Field, SkipValidation, TypeAdapter

from cadlag_ce.core.config import TrainingDefaultsSettings

if TYPE_CHECKING:
    from datetime import datetime

    from cadlag_sdk.labels import LabelSpec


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
    mae: float | None = None
    rmse: float | None = None
    r_squared: float | None = None
    per_output_metrics: dict[str, dict[str, float]] | None = None
    leakage_findings: dict[str, Any] | None = None
    leakage_detected: bool = False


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

    settings = TrainingDefaultsSettings()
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


_Threshold = Annotated[float, Field(strict=True, allow_inf_nan=False)]
_CountThreshold = Annotated[int, Field(strict=True, ge=0)]



@dataclass
class ValidationConfig:
    """Validation gate thresholds, each with the range a request may set."""

    min_sharpe: _Threshold = 0.5
    max_drawdown: Annotated[_Threshold, Field(ge=0, lt=1)] = 0.25
    min_profit_factor: Annotated[_Threshold, Field(ge=0)] = 1.1
    min_accuracy: Annotated[_Threshold, Field(ge=0, le=1)] = 0.5
    min_r_squared: Annotated[_Threshold, Field(le=1)] = 0.3
    min_total_trades: _CountThreshold = 30
    max_overlap_bars: _CountThreshold = 500
    extras: SkipValidation[dict[str, Any]] = field(default_factory=dict)


_VALIDATION_CONFIG = TypeAdapter(ValidationConfig)


def check_validation_thresholds(values: dict[str, Any]) -> None:
    """Raise a pydantic ``ValidationError`` that names each threshold outside its range."""

    _VALIDATION_CONFIG.validate_python(values)


def default_validation_config() -> ValidationConfig:
    """Return the default validation thresholds."""

    return ValidationConfig(
        min_sharpe=0.5,
        max_drawdown=0.25,
        min_profit_factor=1.1,
        min_accuracy=0.5,
        min_r_squared=0.3,
        min_total_trades=30,
    )


@dataclass
class ValidationContext:
    """Context threaded through validation pipeline stages."""

    run_id: str
    model_version_id: str | None
    strategy_version_id: str
    dataset_version_id: str
    feature_set_version_id: str
    config: ValidationConfig
    predictive_metrics: PredictiveMetrics | None = None
    chained_label_set_version_id: str | None = None
    risk_profile_id: str | None = None
    chained_experiment_id: str | None = None
    window_start: datetime | None = None
    window_end: datetime | None = None
    _services: dict[str, Any] = field(default_factory=dict, repr=False)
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
    experiment_id: str | None = None
    label: LabelSpec | None = None
    label_check_rows: int | None = None
    class_mapping: dict[int, str] | None = None
    train_start: datetime | None = None
    train_end: datetime | None = None
    val_start: datetime | None = None
    val_end: datetime | None = None
    validation_split: float = 0.2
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
    validation_config: ValidationConfig = field(default_factory=default_validation_config)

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
    chained_predictive_metrics: PredictiveMetrics | None = None
    chained_label_set_version_id: str | None = None
    chained_experiment_id: str | None = None
    validation_config: dict[str, Any] | None = None
    run_label: str | None = None
