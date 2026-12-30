# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Snapshot-backed backtest stage for validation pipelines."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from uuid import UUID

from cadlag_ce.core.domain import ExecutionConfig
from cadlag_ce.core.snapshot_validation import validate_snapshot_coverage
from cadlag_ce.execution.dataset_bars import iter_frame_rows as _iter_rows
from cadlag_ce.execution.dataset_bars import ohlcv_to_snapshot_bars as _ohlcv_to_snapshot_bars
from cadlag_ce.execution.dataset_bars import to_utc_datetime as _to_utc_datetime
from cadlag_ce.pipeline.types import PipelineError, StageResult, ValidationContext

if TYPE_CHECKING:
    from datetime import datetime

_RESERVED_FEATURE_COLUMNS = frozenset({"timestamp", "symbol", "interval", "split"})


async def stage_run_backtest(context: ValidationContext) -> StageResult:
    """Run promotion-grade validation using frozen OHLCV and feature snapshots."""

    execution_router = _require_execution_router(context)
    registry = _require_registry(context)

    if context.ohlcv is None:
        return StageResult(status="FAILED", error="RunBacktest requires context.ohlcv from LoadDataset")
    if context.features is None:
        return StageResult(status="FAILED", error="RunBacktest requires context.features from LoadDataset")
    if context.symbol is None or context.interval is None:
        return StageResult(status="FAILED", error="RunBacktest requires resolved symbol and interval")

    try:
        feature_columns, feature_lookback = await _resolve_feature_snapshot_metadata(context, registry)
        snapshot_bars = _ohlcv_to_snapshot_bars(context.ohlcv, context.symbol, context.interval)
        snapshot_features = _features_to_snapshot_dict(context.features, feature_columns)
        validate_snapshot_coverage(snapshot_bars, snapshot_features, feature_lookback)
        start_date, end_date = _execution_window(context)
        request = ExecutionConfig(
            mode="simulation",
            promotion_grade=True,
            use_platform_portfolio=True,
            use_ml=context.model_version_id is not None,
            strategy_version_id=_parse_uuid(context.strategy_version_id),
            model_version_id=_parse_optional_uuid(context.model_version_id),
            dataset_version_id=_parse_uuid(context.dataset_version_id),
            feature_set_version_id=_parse_uuid(context.feature_set_version_id),
            symbol=context.symbol,
            interval=context.interval,
            start_date=start_date,
            end_date=end_date,
            risk_profile_id=_parse_optional_uuid(context.risk_profile_id),
            fill_sim_config=context.fill_sim_config,
        )
        context.backtest_result = await execution_router.run_backtest(
            request,
            snapshot_bars=snapshot_bars,
            snapshot_features=snapshot_features,
        )
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc))

    return StageResult(
        status="COMPLETED",
        output={
            "backtest_run_id": str(getattr(context.backtest_result, "run_id", "")),
            "snapshot_bars": len(snapshot_bars),
            "snapshot_features": len(snapshot_features),
            "feature_lookback": feature_lookback,
        },
    )


async def _resolve_feature_snapshot_metadata(context: ValidationContext, registry: Any) -> tuple[list[str], int]:
    feature_version = await registry.feature.resolve_version(context.feature_set_version_id)
    definition = await registry.feature.get_definition(str(feature_version.definition_id))
    feature_config = dict(definition.feature_config)
    return _feature_columns_from_config(feature_config, context.features), int(definition.feature_lookback)


def _features_to_snapshot_dict(features_df: Any, feature_columns: list[str]) -> dict[datetime, dict[str, Any]]:
    """Convert a materialized feature frame to UTC-datetime keyed snapshot rows."""

    snapshot: dict[datetime, dict[str, Any]] = {}
    for row in _iter_rows(features_df):
        if "timestamp" not in row:
            raise ValueError("materialized features must include a timestamp column")
        timestamp = _to_utc_datetime(row["timestamp"])
        if timestamp in snapshot:
            raise ValueError(f"duplicate feature timestamp {timestamp.isoformat()}")
        missing_columns = [column for column in feature_columns if column not in row]
        if missing_columns:
            raise ValueError(f"materialized features missing columns: {missing_columns}")
        snapshot[timestamp] = {column: row[column] for column in feature_columns}
    return snapshot


def _require_execution_router(context: ValidationContext) -> Any:
    execution_router = context._services.get("execution_router")
    if execution_router is None:
        raise PipelineError("ValidationContext._services['execution_router'] is required for RunBacktest")
    return execution_router


def _require_registry(context: ValidationContext) -> Any:
    registry = context._services.get("registry")
    if registry is None:
        raise PipelineError("ValidationContext._services['registry'] is required for RunBacktest")
    return registry


def _execution_window(context: ValidationContext) -> tuple[datetime | None, datetime | None]:
    return _parse_datetime(context.start_date), _parse_datetime(context.end_date)


def _feature_columns_from_config(feature_config: dict[str, Any], features_df: Any) -> list[str]:
    configured = _configured_feature_columns(feature_config)
    available = _columns(features_df)
    if not configured:
        return [column for column in available if column not in _RESERVED_FEATURE_COLUMNS]
    return [column for column in configured if column not in _RESERVED_FEATURE_COLUMNS]


def _configured_feature_columns(feature_config: dict[str, Any]) -> list[str]:
    for key in ("features", "feature_names", "feature_list"):
        raw = feature_config.get(key)
        if isinstance(raw, list):
            return [str(item) for item in raw]
    groups = feature_config.get("groups")
    if isinstance(groups, Mapping):
        columns: list[str] = []
        for value in groups.values():
            if isinstance(value, Mapping):
                for key in ("features", "feature_names", "feature_list", "columns"):
                    raw = value.get(key)
                    if isinstance(raw, list):
                        columns.extend(str(item) for item in raw)
        return columns
    return []


def _columns(frame: Any) -> list[str]:
    columns = getattr(frame, "columns", None)
    if isinstance(columns, list):
        return [str(column) for column in columns]
    if isinstance(frame, list) and frame:
        return [str(column) for column in frame[0]]
    return []


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    return _to_utc_datetime(value)


def _parse_uuid(value: str) -> UUID:
    return UUID(value)


def _parse_optional_uuid(value: str | None) -> UUID | None:
    if value is None:
        return None
    return _parse_uuid(value)
