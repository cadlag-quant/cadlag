# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Feature materialization stage for training pipelines."""



from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from cadlag_ce.core.user_code import UserCodeStartError
from cadlag_ce.data.feature_store import materialize_features
from cadlag_ce.pipeline.types import PipelineError, StageResult, TrainingContext
from cadlag_ce.registry import CreateFeatureSetVersionRequest, FeatureSetVersion

if TYPE_CHECKING:
    from collections.abc import Callable

    from cadlag_ce.data.types import MaterializationResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _MaterializedPartition:
    version_id: str
    feature_path: str


@dataclass(frozen=True)
class MaterializedFeatureVersion:
    """A MATERIALIZED feature set version and the features file it names."""

    version: FeatureSetVersion
    feature_path: str


def build_in_child(
    feature_store: Any, ohlcv_path: str, feature_config: dict[str, Any], output_path: str
) -> MaterializationResult:
    """Build one feature file in a new child process, with the feature builders as they are on disk.

    *feature_store* is not used: the child builds with a feature store of its own.
    """
    del feature_store
    return materialize_features(ohlcv_path, feature_config, output_path)


def build_in_process(
    feature_store: Any, ohlcv_path: str, feature_config: dict[str, Any], output_path: str
) -> MaterializationResult:
    """Build one feature file in this process with *feature_store*, for tests."""
    return feature_store.materialize(pl.read_parquet(ohlcv_path), feature_config, output_path)  # type: ignore[no-any-return]


build_features: Callable[[Any, str, dict[str, Any], str], MaterializationResult] = build_in_child
"""How each feature file is built; tests may set it to :func:`build_in_process`."""


class FeatureMaterializationError(PipelineError):
    """Materialization failed; the version row is FAILED. ``__cause__`` is the original error, if any."""

    def __init__(self, message: str, version: FeatureSetVersion) -> None:
        super().__init__(message)
        self.version = version


async def materialize_feature_version(
    *,
    feature_registry: Any,
    feature_store: Any,
    definition_id: str,
    feature_config: dict[str, Any],
    dataset_version_id: str,
    ohlcv_path: str,
    output_dir: Path,
    version_tag: str | None,
    metadata: dict[str, Any] | None = None,
    feature_lookback_override: int | None = None,
    label: str = "feature",
) -> MaterializedFeatureVersion:
    """Create a feature set version and materialize it; the one path Stage 3 and the route share.

    PENDING, then MATERIALIZING, then the build in a new child process, awaited on a worker thread, then
    MATERIALIZED. A failure after MATERIALIZING sets FAILED. Zero usable rows raises
    ``FeatureMaterializationError``; a child process that cannot be started raises ``UserCodeStartError``;
    any other error is wrapped in ``FeatureMaterializationError``, with the original as ``__cause__``.
    """

    fsv = await feature_registry.create_version(
        CreateFeatureSetVersionRequest(
            definition_id=definition_id,
            dataset_version_id=dataset_version_id,
            version_tag=version_tag,
            metadata=metadata,
        )
    )
    fsv = await feature_registry.update_status(str(fsv.id), "MATERIALIZING")

    try:
        mat_result = await asyncio.to_thread(build_features, feature_store, ohlcv_path, feature_config, str(output_dir))
        if mat_result.usable_rows == 0:
            failed = await _mark_failed(feature_registry, fsv)
            raise FeatureMaterializationError(
                (
                    f"{label} partition has 0 usable rows "
                    f"(feature_lookback={mat_result.feature_lookback}, row_count={mat_result.row_count})"
                ),
                failed,
            )
        feature_lookback = (
            feature_lookback_override if feature_lookback_override is not None else mat_result.feature_lookback
        )
        await feature_registry.update_definition_lookback(definition_id, feature_lookback)
        feature_path = str(Path(str(mat_result.storage_uri)) / "features.parquet")
        materialized = await feature_registry.update_status(
            str(fsv.id),
            "MATERIALIZED",
            feature_schema=mat_result.feature_schema,
            storage_uri=feature_path,
            row_count=mat_result.row_count,
            content_hash=mat_result.content_hash,
            metadata={"feature_lookback": feature_lookback},
        )
    except FeatureMaterializationError:
        raise
    except UserCodeStartError:
        await _mark_failed(feature_registry, fsv)
        raise
    except Exception as exc:
        failed = await _mark_failed(feature_registry, fsv)
        raise FeatureMaterializationError(f"{label} feature materialization failed: {exc}", failed) from exc
    return MaterializedFeatureVersion(version=materialized, feature_path=feature_path)


async def _mark_failed(feature_registry: Any, fsv: FeatureSetVersion) -> FeatureSetVersion:
    """Set FAILED; a failure of that update is logged and the MATERIALIZING row is returned."""

    try:
        return await feature_registry.update_status(str(fsv.id), "FAILED")  # type: ignore[no-any-return]
    except Exception:
        logger.exception("could not set feature set version %s to FAILED", fsv.id)
        return fsv


async def stage_feature_materialize(context: TrainingContext) -> StageResult:
    """Materialize train and validation feature partitions."""

    registry = _require_dependency(context, "registry")
    data_service = _require_dependency(context, "data_service")
    feature_store = getattr(data_service, "feature_store", None)
    if feature_store is None:
        raise PipelineError("data_service.feature_store is required for FeatureMaterialize")

    feature_def = await registry.feature.get_definition(context.feature_set_definition_id)
    skipped = await _resolve_preprovided_versions(context, registry)
    if skipped:
        return StageResult(status="COMPLETED", output={"skipped": True})

    train_ohlcv_path = await _partition_source_path(
        context=context,
        registry=registry,
        partition_label="train",
        dataset_version_id=context.dataset_version_id,
        existing_version_id=context.feature_set_version_id,
    )
    if isinstance(train_ohlcv_path, StageResult):
        return train_ohlcv_path
    train_result = await _materialize_or_resolve_partition(
        context=context,
        registry=registry,
        feature_store=feature_store,
        feature_def=feature_def,
        dataset_version_id=context.dataset_version_id,
        ohlcv_path=train_ohlcv_path,
        partition_label="train",
        existing_version_id=context.feature_set_version_id,
    )
    if isinstance(train_result, StageResult):
        return train_result

    val_dataset_version_id = (
        context.val_dataset_version_id
        if context.dataset_split_mode == "separate_versions"
        else context.val_dataset_version_id or context.dataset_version_id
    )
    val_ohlcv_path = await _partition_source_path(
        context=context,
        registry=registry,
        partition_label="val",
        dataset_version_id=val_dataset_version_id,
        existing_version_id=context.val_feature_set_version_id,
    )
    if isinstance(val_ohlcv_path, StageResult):
        return val_ohlcv_path
    val_result = await _materialize_or_resolve_partition(
        context=context,
        registry=registry,
        feature_store=feature_store,
        feature_def=feature_def,
        dataset_version_id=val_dataset_version_id,
        ohlcv_path=val_ohlcv_path,
        partition_label="val",
        existing_version_id=context.val_feature_set_version_id,
    )
    if isinstance(val_result, StageResult):
        return val_result

    context.feature_set_version_id = train_result.version_id
    context.val_feature_set_version_id = val_result.version_id
    context.materialized_feature_path = train_result.feature_path
    context.val_materialized_feature_path = val_result.feature_path

    return StageResult(
        status="COMPLETED",
        output={
            "train_feature_set_version_id": train_result.version_id,
            "val_feature_set_version_id": val_result.version_id,
            "train_feature_path": train_result.feature_path,
            "val_feature_path": val_result.feature_path,
        },
    )


async def _resolve_preprovided_versions(context: TrainingContext, registry: Any) -> bool:
    if not context.feature_set_version_id or not context.val_feature_set_version_id:
        return False

    train_fsv = await registry.feature.resolve_version(context.feature_set_version_id)
    val_fsv = await registry.feature.resolve_version(context.val_feature_set_version_id)
    if not train_fsv.storage_uri or not val_fsv.storage_uri:
        raise PipelineError("Preprovided feature set versions must have storage_uri")

    context.materialized_feature_path = train_fsv.storage_uri
    context.val_materialized_feature_path = val_fsv.storage_uri
    return True


async def _materialize_or_resolve_partition(
    *,
    context: TrainingContext,
    registry: Any,
    feature_store: Any,
    feature_def: Any,
    dataset_version_id: str | None,
    ohlcv_path: str | None,
    partition_label: str,
    existing_version_id: str | None,
) -> _MaterializedPartition | StageResult:
    if existing_version_id:
        existing = await registry.feature.resolve_version(existing_version_id)
        if not existing.storage_uri:
            return StageResult(status="FAILED", error=f"{partition_label} feature version has no storage_uri")
        return _MaterializedPartition(version_id=existing_version_id, feature_path=existing.storage_uri)

    if dataset_version_id is None:
        return StageResult(status="FAILED", error=f"{partition_label} partition requires dataset_version_id")
    if ohlcv_path is None:
        return StageResult(status="FAILED", error=f"{partition_label} partition requires a source parquet path")

    try:
        materialized = await materialize_feature_version(
            feature_registry=registry.feature,
            feature_store=feature_store,
            definition_id=context.feature_set_definition_id,
            feature_config=feature_def.feature_config,
            dataset_version_id=dataset_version_id,
            ohlcv_path=ohlcv_path,
            output_dir=_feature_output_dir(context, dataset_version_id, partition_label),
            version_tag=f"{feature_def.name}_{partition_label}_{_run_storage_tag(context)}",
            feature_lookback_override=context.feature_lookback_override,
            label=partition_label,
        )
    except FeatureMaterializationError as exc:
        if exc.__cause__ is not None:
            raise exc.__cause__ from None
        return StageResult(status="FAILED", error=str(exc))
    return _MaterializedPartition(version_id=str(materialized.version.id), feature_path=materialized.feature_path)


def _partition_path(context: TrainingContext, partition_label: str) -> str | None:
    if context.dataset_split_mode == "separate_versions":
        return None
    config_key = f"{partition_label}_split_path"
    path = context.config.get(config_key) or context.__dict__.get(f"_{partition_label}_split_path")
    return str(path) if path is not None else None


async def _partition_source_path(
    *,
    context: TrainingContext,
    registry: Any,
    partition_label: str,
    dataset_version_id: str | None,
    existing_version_id: str | None,
) -> str | StageResult | None:
    if existing_version_id:
        return None
    if context.dataset_split_mode != "separate_versions":
        return _partition_path(context, partition_label)
    if dataset_version_id is None:
        return StageResult(status="FAILED", error=f"{partition_label} partition requires dataset_version_id")

    dataset_version = await registry.dataset.resolve_version(dataset_version_id)
    storage_uri = getattr(dataset_version, "storage_uri", None)
    if not storage_uri:
        return StageResult(status="FAILED", error=f"{partition_label} dataset version has no storage_uri")
    return str(storage_uri)


def _feature_output_dir(context: TrainingContext, dataset_version_id: str, partition_label: str) -> Path:
    lakehouse_root = Path(str(context.config.get("lakehouse_root", "lakehouse")))
    return (
        lakehouse_root
        / "features"
        / context.feature_set_definition_id
        / dataset_version_id
        / _run_storage_tag(context)
        / partition_label
    )


def _run_storage_tag(context: TrainingContext) -> str:
    return context.run_id.replace("-", "")


def _require_dependency(context: TrainingContext, key: str) -> Any:
    value = context.config.get(key)
    if value is None:
        raise PipelineError(f"TrainingContext.config['{key}'] is required for FeatureMaterialize")
    return value
