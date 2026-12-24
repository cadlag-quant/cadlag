# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Dataset and feature snapshot loading stage for validation pipelines."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl

from cadlag_ce.execution.dataset_bars import to_utc_datetime
from cadlag_ce.pipeline.types import PipelineError, StageResult, ValidationContext

if TYPE_CHECKING:
    from datetime import datetime


async def stage_load_dataset(context: ValidationContext) -> StageResult:
    """Load frozen OHLCV and materialized features into the validation context."""

    registry = _require_registry(context)
    data_service = _require_data_service(context)

    try:
        dataset_version = await registry.dataset.resolve_version(context.dataset_version_id)
        dataset = await registry.dataset.get_dataset(str(dataset_version.dataset_id))
        if not dataset_version.storage_uri:
            return StageResult(status="FAILED", error="DatasetVersion.storage_uri is required for validation")
        context.ohlcv = _restrict_to_window(
            pl.read_parquet(str(dataset_version.storage_uri)), context.window_start, context.window_end
        )

        context.symbol = dataset.symbol
        context.interval = dataset.interval
        context.start_date = str(dataset_version.start_date) if dataset_version.start_date is not None else None
        context.end_date = _last_instant(dataset_version.end_date)
        if context.window_start is not None and context.window_end is not None:
            context.start_date = to_utc_datetime(context.window_start).isoformat()
            context.end_date = to_utc_datetime(context.window_end).isoformat()

        feature_version = await registry.feature.resolve_version(context.feature_set_version_id)
        if not feature_version.storage_uri:
            return StageResult(status="FAILED", error="FeatureSetVersion.storage_uri is required for validation")
        context.features = _load_features(
            data_service, context.feature_set_version_id, str(feature_version.storage_uri)
        )
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc))

    return StageResult(
        status="COMPLETED",
        output={
            "dataset_version_id": context.dataset_version_id,
            "feature_set_version_id": context.feature_set_version_id,
            "symbol": context.symbol,
            "interval": context.interval,
            "ohlcv_rows": _height(context.ohlcv),
            "feature_rows": _height(context.features),
        },
    )


def _require_registry(context: ValidationContext) -> Any:
    registry = context._services.get("registry")
    if registry is None:
        raise PipelineError("ValidationContext._services['registry'] is required for LoadDataset")
    return registry


def _require_data_service(context: ValidationContext) -> Any:
    data_service = context._services.get("data_service")
    if data_service is None:
        raise PipelineError("ValidationContext._services['data_service'] is required for LoadDataset")
    return data_service


def _restrict_to_window(ohlcv: pl.DataFrame, start: datetime | None, end: datetime | None) -> pl.DataFrame:
    """Keep the bars from ``start`` to ``end`` inclusive; no window keeps every bar."""

    if start is None or end is None:
        return ohlcv
    first, last = to_utc_datetime(start), to_utc_datetime(end)
    keep = [first <= to_utc_datetime(value) <= last for value in ohlcv["timestamp"].to_list()]
    return ohlcv.filter(pl.Series(keep, dtype=pl.Boolean))



def _last_instant(end_date: Any) -> str | None:
    """Return the last second of an inclusive end date, so a result window keeps the whole last day."""

    if end_date is None:
        return None
    return to_utc_datetime(str(end_date)).replace(hour=23, minute=59, second=59).isoformat()


def _load_features(data_service: Any, feature_set_version_id: str, storage_uri: str) -> Any:
    feature_store = getattr(data_service, "feature_store", None)
    load_materialized = getattr(feature_store, "load_materialized", None)
    if callable(load_materialized):
        return load_materialized(feature_set_version_id, storage_uri=storage_uri)
    return pl.read_parquet(storage_uri)


def _height(frame: Any) -> int:
    height = getattr(frame, "height", None)
    if isinstance(height, int):
        return height
    try:
        return len(frame)
    except TypeError:
        return 0
