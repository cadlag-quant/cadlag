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

    result = await _load_snapshots(context, _require_registry(context), _require_data_service(context))
    result.warnings.extend(
        f"Training range unknown for model {version_tag}: the window was not checked against the bars it trained on"
        for version_tag in context.unchecked_models
    )
    return result


async def _load_snapshots(context: ValidationContext, registry: Any, data_service: Any) -> StageResult:
    try:
        dataset_version = await registry.dataset.resolve_version(context.dataset_version_id)
        dataset = await registry.dataset.get_dataset(str(dataset_version.dataset_id))
        if not dataset_version.storage_uri:
            return StageResult(status="FAILED", error="DatasetVersion.storage_uri is required for validation")
        ohlcv = pl.read_parquet(str(dataset_version.storage_uri))

        context.symbol = dataset.symbol
        context.interval = dataset.interval
        context.start_date = str(dataset_version.start_date) if dataset_version.start_date is not None else None
        context.end_date = _last_instant(dataset_version.end_date)

        feature_version = await registry.feature.resolve_version(context.feature_set_version_id)
        if not feature_version.storage_uri:
            return StageResult(status="FAILED", error="FeatureSetVersion.storage_uri is required for validation")
        features = _load_features(data_service, context.feature_set_version_id, str(feature_version.storage_uri))
        if context.window_start is not None and context.window_end is not None:
            first, last = to_utc_datetime(context.window_start), to_utc_datetime(context.window_end)
            context.start_date, context.end_date = first.isoformat(), last.isoformat()
            # A chained window is a whole partition, whose first bars are its own warmup.
            bars_before = 0
            if not context.chained:
                definition = await registry.feature.get_definition(str(feature_version.definition_id))
                bars_before = int(definition.feature_lookback)
            pair = _replay_pair(ohlcv, features, first, last, bars_before)
            if pair is None:
                return StageResult(
                    status="FAILED",
                    error=f"The window {context.start_date} to {context.end_date} holds no stored bar of dataset "
                    f"version {context.dataset_version_id}",
                )
            ohlcv, features = pair
        context.ohlcv, context.features = ohlcv, features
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


def _replay_pair(
    ohlcv: pl.DataFrame, features: pl.DataFrame, first: datetime, last: datetime, bars_before: int
) -> tuple[pl.DataFrame, pl.DataFrame] | None:
    """Return the bars and feature rows that replay the window *first* to *last*, or ``None`` if it holds no bar.

    The bars are the window's and up to *bars_before* stored bars right before its first one; the feature rows are the
    window's, none included. The bars never depend on the feature rows, so a row that is missing is found later.
    """
    keep = _inside(ohlcv, first, last)
    if True not in keep:
        return None
    opening = keep.index(True)
    before = min(bars_before, opening)
    keep[opening - before : opening] = [True] * before
    return (
        ohlcv.filter(pl.Series(keep, dtype=pl.Boolean)),
        features.filter(pl.Series(_inside(features, first, last), dtype=pl.Boolean)),
    )


def _inside(frame: pl.DataFrame, first: datetime, last: datetime) -> list[bool]:
    return [first <= to_utc_datetime(value) <= last for value in frame["timestamp"].to_list()]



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
