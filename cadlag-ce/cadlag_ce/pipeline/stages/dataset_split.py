# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Dataset split stage for training pipelines."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from cadlag_ce.execution.dataset_bars import to_utc_datetime
from cadlag_ce.pipeline.types import PipelineError, StageResult, TrainingContext

if TYPE_CHECKING:
    from datetime import datetime


async def stage_dataset_split(context: TrainingContext) -> StageResult:
    """Split a frozen dataset into training and validation partitions."""

    if context.dataset_split_mode == "separate_versions":
        return StageResult(
            status="COMPLETED",
            output={"skipped": True, "reason": "separate_versions mode: no split needed"},
        )


    if context.purge_gap_bars < 0:
        return StageResult(status="FAILED", error=f"purge_gap_bars must be at least 0, got {context.purge_gap_bars}")

    registry = _require_registry(context)
    if not context.dataset_version_id:
        return StageResult(status="FAILED", error="DatasetSplit requires dataset_version_id")

    dataset_version = await registry.dataset.resolve_version(context.dataset_version_id)
    full_df = pl.read_parquet(dataset_version.storage_uri)

    split_result = _split_frame(context, full_df)
    if isinstance(split_result, StageResult):
        return split_result

    train_df, val_df = split_result
    empty_error = _validate_non_empty(context, train_df, val_df)
    if empty_error is not None:
        return StageResult(status="FAILED", error=empty_error)

    train_path, val_path = _write_split_artifacts(context, train_df, val_df)
    context.val_window_start = val_df.select(pl.col("timestamp").min()).item()
    context.val_window_end = val_df.select(pl.col("timestamp").max()).item()
    context.__dict__["_train_split_path"] = train_path
    context.__dict__["_val_split_path"] = val_path
    context.config["train_split_path"] = train_path
    context.config["val_split_path"] = val_path

    return StageResult(
        status="COMPLETED",
        output={
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "split_mode": context.dataset_split_mode,
            "purge_gap_bars": context.purge_gap_bars,
            "train_split_path": train_path,
            "val_split_path": val_path,
        },
    )


def _split_frame(context: TrainingContext, full_df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame] | StageResult:
    if context.dataset_split_mode == "date_range":
        validation_error = _validate_date_range_request(context)
        if validation_error is not None:
            return StageResult(status="FAILED", error=validation_error)

        train_end = context.train_end
        val_start = context.val_start
        if train_end is None or val_start is None:
            return StageResult(status="FAILED", error="date_range mode requires train_end and val_start")

        train_end, val_start = to_utc_datetime(train_end), to_utc_datetime(val_start)

        purge_error = _purge_gap_error(context.purge_gap_bars, full_df, train_end, val_start)
        if purge_error is not None:
            return StageResult(status="FAILED", error=purge_error)

        return (
            full_df.filter(pl.col("timestamp") <= train_end),
            full_df.filter(pl.col("timestamp") >= val_start),
        )

    if context.dataset_split_mode != "auto_ratio":
        return StageResult(status="FAILED", error=f"Unsupported dataset_split_mode '{context.dataset_split_mode}'")
    if not 0 < context.validation_split < 1:
        return StageResult(status="FAILED", error="validation_split must be between 0 and 1")

    split_idx = int(len(full_df) * (1 - context.validation_split))
    return full_df[:split_idx], full_df[split_idx + context.purge_gap_bars :]


def _purge_gap_error(
    purge_gap_bars: int, full_df: pl.DataFrame, train_end: datetime, val_start: datetime
) -> str | None:
    """Return the refusal unless val_start follows train_end with enough stored bars between them."""

    found = 0
    if val_start > train_end:
        found = full_df.filter((pl.col("timestamp") > train_end) & (pl.col("timestamp") < val_start)).height
        if found >= purge_gap_bars:
            return None
    return (
        f"date_range mode requires val_start after train_end with at least {purge_gap_bars} stored bars "
        f"between them (purge_gap_bars={purge_gap_bars}). "
        f"Got train_end={train_end}, val_start={val_start}, stored bars between them={found}"
    )


def _validate_date_range_request(context: TrainingContext) -> str | None:
    if context.train_end is None or context.val_start is None:
        return "date_range mode requires both train_end and val_start"
    if context.interval is None:
        return "date_range mode requires interval"
    return None


def _validate_non_empty(context: TrainingContext, train_df: pl.DataFrame, val_df: pl.DataFrame) -> str | None:
    if len(train_df) == 0:
        return f"Train partition is empty after split (mode={context.dataset_split_mode}, purge_gap_bars={context.purge_gap_bars})"
    if len(val_df) == 0:
        return f"Val partition is empty after split (mode={context.dataset_split_mode}, purge_gap_bars={context.purge_gap_bars})"
    return None


def _write_split_artifacts(
    context: TrainingContext,
    train_df: pl.DataFrame,
    val_df: pl.DataFrame,
) -> tuple[str, str]:
    lakehouse_root = Path(str(context.config.get("lakehouse_root", "lakehouse")))
    split_dir = lakehouse_root / "splits" / str(context.dataset_version_id) / context.run_id
    split_dir.mkdir(parents=True, exist_ok=True)
    train_path = split_dir / "train.parquet"
    val_path = split_dir / "val.parquet"
    train_df.write_parquet(train_path)
    val_df.write_parquet(val_path)
    return str(train_path), str(val_path)


def _require_registry(context: TrainingContext) -> Any:
    registry = context.config.get("registry")
    if registry is None:
        raise PipelineError("TrainingContext.config['registry'] is required for DatasetSplit")
    return registry
