# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Dataset freeze stage for training pipelines."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from cadlag_ce.pipeline.types import PipelineError, StageResult, TrainingContext
from cadlag_ce.registry import FreezeDatasetRequest


async def stage_dataset_freeze(context: TrainingContext) -> StageResult:
    """Resolve or freeze dataset versions for the training run."""

    registry = _require_registry(context)
    dataset_registry = registry.dataset

    if context.dataset_split_mode == "separate_versions":
        return await _resolve_separate_versions(context, dataset_registry)

    if context.dataset_version_id:
        await dataset_registry.resolve_version(context.dataset_version_id)
        return StageResult(
            status="COMPLETED",
            output={
                "skipped": True,
                "reason": "dataset_version_id provided",
                "version_id": context.dataset_version_id,
            },
        )

    validation_error = _validate_freeze_request(context)
    if validation_error is not None:
        return StageResult(status="FAILED", error=validation_error)

    version = await dataset_registry.freeze_dataset(
        FreezeDatasetRequest(
            dataset_id=context.dataset_id or "",
            start_date=_as_date(context.train_start),
            end_date=_as_date(context.val_end or context.train_end),
            version_tag=f"snap-{context.run_id}",
            ingestion_ref=context.ingestion_ref,
        )
    )
    context.dataset_version_id = str(version.id)

    return StageResult(
        status="COMPLETED",
        output={
            "dataset_version_id": str(version.id),
            "row_count": version.row_count,
            "storage_uri": version.storage_uri,
        },
    )


async def _resolve_separate_versions(context: TrainingContext, dataset_registry: Any) -> StageResult:
    if not context.dataset_version_id or not context.val_dataset_version_id:
        return StageResult(
            status="FAILED",
            error="separate_versions mode requires both dataset_version_id and val_dataset_version_id",
        )

    train_dsv = await dataset_registry.resolve_version(context.dataset_version_id)
    val_dsv = await dataset_registry.resolve_version(context.val_dataset_version_id)
    if train_dsv.status != "FROZEN" or val_dsv.status != "FROZEN":
        return StageResult(status="FAILED", error="separate_versions: both versions must be in FROZEN status")

    train_ds = await dataset_registry.get_dataset(str(train_dsv.dataset_id))
    val_ds = await dataset_registry.get_dataset(str(val_dsv.dataset_id))
    compatibility_error = _validate_separate_version_compatibility(context, train_dsv, val_dsv, train_ds, val_ds)
    if compatibility_error is not None:
        return StageResult(status="FAILED", error=compatibility_error)

    context.dataset_id = str(train_ds.id)
    context.symbol = train_ds.symbol
    context.interval = train_ds.interval
    return StageResult(
        status="COMPLETED",
        output={
            "train_dataset_version_id": context.dataset_version_id,
            "val_dataset_version_id": context.val_dataset_version_id,
        },
    )


def _validate_separate_version_compatibility(
    context: TrainingContext,
    train_dsv: Any,
    val_dsv: Any,
    train_ds: Any,
    val_ds: Any,
) -> str | None:
    if train_ds.symbol != val_ds.symbol:
        return f"separate_versions: symbol mismatch: train={train_ds.symbol}, val={val_ds.symbol}"
    if train_ds.interval != val_ds.interval:
        return f"separate_versions: interval mismatch: train={train_ds.interval}, val={val_ds.interval}"
    if train_dsv.dataset_type != val_dsv.dataset_type:
        return f"separate_versions: dataset_type mismatch: train={train_dsv.dataset_type}, val={val_dsv.dataset_type}"

    train_end = _parse_datetime(train_dsv.end_date)
    val_start = _parse_datetime(val_dsv.start_date)
    if train_end is not None and val_start is not None and train_end >= val_start:
        return f"separate_versions: temporal overlap: train ends {train_dsv.end_date}, val starts {val_dsv.start_date}"

    if context.dataset_id and context.dataset_id != str(train_ds.id):
        return f"separate_versions: dataset_id does not match train dataset family {train_ds.id}"
    if context.symbol and context.symbol != train_ds.symbol:
        return f"separate_versions: symbol does not match resolved dataset symbol {train_ds.symbol}"
    if context.interval and context.interval != train_ds.interval:
        return f"separate_versions: interval does not match resolved dataset interval {train_ds.interval}"
    return None


def _validate_freeze_request(context: TrainingContext) -> str | None:
    if not context.dataset_id:
        return "DatasetFreeze requires dataset_id when dataset_version_id is not provided"
    if context.train_start is None:
        return "DatasetFreeze requires train_start when dataset_version_id is not provided"
    if context.train_end is None and context.val_end is None:
        return "DatasetFreeze requires train_end or val_end when dataset_version_id is not provided"
    return None


def _require_registry(context: TrainingContext) -> Any:
    registry = context.config.get("registry")
    if registry is None:
        raise PipelineError("TrainingContext.config['registry'] is required for DatasetFreeze")
    return registry


def _as_date(value: datetime | date | None) -> date:
    if value is None:
        raise PipelineError("DatasetFreeze date value is required")
    if isinstance(value, datetime):
        return value.date()
    return value


def _parse_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime.combine(value, datetime.min.time())
    if isinstance(value, str):
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    return None
