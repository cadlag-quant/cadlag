# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Schema validation stage for training pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import polars as pl

from cadlag_ce.pipeline.types import StageResult, TrainingContext


@dataclass(frozen=True)
class _FeatureArtifact:
    label: str
    path: str
    frame: pl.DataFrame


async def stage_schema_validation(context: TrainingContext) -> StageResult:
    """Validate materialized feature columns before trainer execution."""

    artifacts_or_error = _load_feature_artifacts(context)
    if isinstance(artifacts_or_error, StageResult):
        return artifacts_or_error
    artifacts = artifacts_or_error

    expected_features = _expected_features(context)
    if not expected_features:
        return StageResult(
            status="COMPLETED",
            output={"skipped": True, "reason": "No feature_columns or feature_list configured"},
        )

    missing = _missing_columns(artifacts, expected_features)
    if missing:
        return StageResult(status="FAILED", error=f"Missing features in materialized data: {missing}")

    type_mismatches = _type_mismatches(artifacts, _expected_schema(context))
    if type_mismatches:
        return StageResult(status="FAILED", error=f"Feature type mismatches: {type_mismatches}")

    nan_warnings = _nan_warnings(artifacts, expected_features, _max_nan_ratio(context))
    extra = _extra_columns(artifacts[0].frame, expected_features)
    context.schema_validation = {"missing": [], "extra": extra, "nan_warnings": nan_warnings}

    return StageResult(status="COMPLETED", output=context.schema_validation)


def _load_feature_artifacts(context: TrainingContext) -> list[_FeatureArtifact] | StageResult:
    if not context.materialized_feature_path:
        return StageResult(status="FAILED", error="SchemaValidation requires materialized_feature_path")

    paths = [("train", context.materialized_feature_path)]
    if context.val_materialized_feature_path:
        paths.append(("val", context.val_materialized_feature_path))

    return [_FeatureArtifact(label=label, path=path, frame=pl.read_parquet(path)) for label, path in paths]


def _expected_features(context: TrainingContext) -> list[str]:
    raw = context.training_config.get("feature_columns") or context.training_config.get("feature_list")
    if raw is None:
        return []
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list | tuple | set):
        return [str(item) for item in raw]
    return []


def _expected_schema(context: TrainingContext) -> dict[str, str]:
    raw = context.training_config.get("feature_schema") or context.training_config.get("feature_dtypes") or {}
    if not isinstance(raw, dict):
        return {}
    return {str(key): str(value) for key, value in raw.items()}


def _missing_columns(artifacts: list[_FeatureArtifact], expected_features: list[str]) -> dict[str, list[str]]:
    missing: dict[str, list[str]] = {}
    expected = set(expected_features)
    for artifact in artifacts:
        missing_columns = sorted(expected - set(artifact.frame.columns))
        if missing_columns:
            missing[artifact.label] = missing_columns
    return missing


def _type_mismatches(artifacts: list[_FeatureArtifact], expected_schema: dict[str, str]) -> dict[str, dict[str, str]]:
    mismatches: dict[str, dict[str, str]] = {}
    if not expected_schema:
        return mismatches

    for artifact in artifacts:
        artifact_mismatches: dict[str, str] = {}
        for feature, expected_dtype in expected_schema.items():
            if feature not in artifact.frame.schema:
                continue
            actual_dtype = str(artifact.frame.schema[feature])
            if not _dtype_matches(actual_dtype, expected_dtype):
                artifact_mismatches[feature] = f"expected {expected_dtype}, got {actual_dtype}"
        if artifact_mismatches:
            mismatches[artifact.label] = artifact_mismatches
    return mismatches


def _nan_warnings(
    artifacts: list[_FeatureArtifact],
    expected_features: list[str],
    max_nan_ratio: float,
) -> list[dict[str, Any]]:
    warnings: list[dict[str, Any]] = []
    for artifact in artifacts:
        if artifact.frame.height == 0:
            continue
        for feature in expected_features:
            if feature not in artifact.frame.schema:
                continue
            ratio = _null_nan_ratio(artifact.frame[feature])
            if ratio > max_nan_ratio:
                warnings.append(
                    {
                        "partition": artifact.label,
                        "feature": feature,
                        "nan_ratio": ratio,
                        "threshold": max_nan_ratio,
                    }
                )
    return warnings


def _extra_columns(frame: pl.DataFrame, expected_features: list[str]) -> list[str]:
    ignored = {"timestamp"}
    return sorted(set(frame.columns) - set(expected_features) - ignored)


def _null_nan_ratio(series: pl.Series) -> float:
    null_count = series.null_count()
    nan_count = 0
    if str(series.dtype) in {"Float32", "Float64"}:
        nan_count = int(series.is_nan().sum() or 0)
    return (null_count + nan_count) / len(series) if len(series) else 0.0


def _dtype_matches(actual_dtype: str, expected_dtype: str) -> bool:
    if actual_dtype == expected_dtype:
        return True
    aliases = {
        "float": {"Float32", "Float64"},
        "int": {"Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"},
        "str": {"String", "Utf8"},
        "string": {"String", "Utf8"},
        "bool": {"Boolean"},
    }
    return actual_dtype in aliases.get(expected_dtype.lower(), set())


def _max_nan_ratio(context: TrainingContext) -> float:
    raw = context.training_config.get("max_nan_ratio", 0.5)
    if isinstance(raw, int | float):
        return float(raw)
    return 0.5
