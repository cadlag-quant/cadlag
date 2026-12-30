# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Feature materialization stage for training pipelines."""






from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import zip_longest
from pathlib import Path
from typing import TYPE_CHECKING, Any

import polars as pl

from cadlag_ce.core.artifact_hash import feature_file
from cadlag_ce.core.user_code import UserCodeStartError
from cadlag_ce.data.feature_store import ChildFeatureBuildError, materialize_features
from cadlag_ce.pipeline.types import EMPTY_STAGE_ERROR, PipelineError, StageResult, TrainingContext
from cadlag_ce.registry import CreateFeatureSetVersionRequest, FeatureSetVersion

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from cadlag_ce.data.types import MaterializationResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _MaterializedPartition:
    version_id: str
    feature_path: str
    version: FeatureSetVersion | None = None
    """The version this stage built; ``None`` for a version the request supplied."""


@dataclass(frozen=True)
class MaterializedFeatureVersion:
    """A MATERIALIZED feature set version and the features file it names."""

    version: FeatureSetVersion
    feature_path: str


@dataclass(frozen=True)
class MaterializationRecord:
    """What the build of a feature set version used: its input's first and last bar and the rows it trimmed."""

    version_id: str
    input_start: datetime
    input_end: datetime
    warmup_rows_trimmed: int


def materialization_record(version: FeatureSetVersion) -> MaterializationRecord | None:
    """Return the version's materialization record, or ``None`` when it holds none that counts.

    A record counts only when it names this version's own ID and is well formed: two timezone-aware
    date-times in ISO 8601 text, the start not after the end, and a count of trimmed rows of at least 0.
    """
    record = version.metadata.get("materialization") if isinstance(version.metadata, Mapping) else None
    if not isinstance(record, Mapping) or record.get("version_id") != str(version.id):
        return None
    input_start = _aware_time(record.get("input_start"))
    input_end = _aware_time(record.get("input_end"))
    trimmed = record.get("warmup_rows_trimmed")
    if input_start is None or input_end is None or input_start > input_end:
        return None
    if isinstance(trimmed, bool) or not isinstance(trimmed, int) or trimmed < 0:
        return None
    return MaterializationRecord(str(version.id), input_start, input_end, trimmed)


def _aware_time(text: object) -> datetime | None:
    """Return the timezone-aware date-time that ISO 8601 *text* names, in UTC, or ``None``."""
    if not isinstance(text, str):
        return None
    try:
        value = datetime.fromisoformat(text)
        return value.astimezone(UTC) if value.utcoffset() is not None else None
    except (ValueError, OverflowError):
        return None


def _utc_timestamps(path: str | Path) -> pl.Series:
    """Return the timestamp column of a Parquet file in UTC, in file order, taking naive values as UTC."""
    timestamps = pl.read_parquet(path, columns=["timestamp"])["timestamp"]
    if not isinstance(timestamps.dtype, pl.Datetime):
        raise ValueError(f"the timestamp column of {path} holds no date-times")
    if timestamps.dtype.time_zone is None:
        return timestamps.dt.replace_time_zone("UTC")
    return timestamps.dt.convert_time_zone("UTC")


def _input_span(ohlcv_path: str) -> tuple[datetime, datetime]:
    """Return the first and last bar of the OHLCV file a build read, in UTC."""
    timestamps = _utc_timestamps(ohlcv_path)
    first, last = timestamps.min(), timestamps.max()
    if not isinstance(first, datetime) or not isinstance(last, datetime):
        raise ValueError(f"the timestamp column of {ohlcv_path} holds no date-times")
    return first, last


async def reusable_version(
    feature_registry: Any,
    *,
    definition_id: str,
    dataset_version_id: str,
    ohlcv_path: str,
    page_size: int = 50,
) -> FeatureSetVersion | None:
    """Return the definition's newest version built on the whole of a dataset version's stored file, if any.

    Such a version is MATERIALIZED, was built on the dataset version, and holds a materialization record
    that counts and names the first and last bar of the file at *ohlcv_path*. A file that cannot be read raises.
    """
    span = await asyncio.to_thread(_input_span, ohlcv_path)
    offset = 0
    while True:
        page = await feature_registry.list_versions(
            definition_id=definition_id,
            dataset_version_id=dataset_version_id,
            status="MATERIALIZED",
            limit=page_size,
            offset=offset,
        )
        for version in page:
            record = materialization_record(version)
            if record is not None and (record.input_start, record.input_end) == span:
                return version  # type: ignore[no-any-return]
        if len(page) < page_size:
            return None
        offset += page_size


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
    """Materialization failed; the version row is FAILED. ``__cause__`` is the original error, if any.

    Attributes:
        version: The failed version.
        stopped_at_shutdown: Whether the server's shutdown stopped the build.
    """

    def __init__(self, message: str, version: FeatureSetVersion, *, stopped_at_shutdown: bool = False) -> None:
        super().__init__(message)
        self.version = version
        self.stopped_at_shutdown = stopped_at_shutdown



def build_stopped_at_shutdown(exc: BaseException) -> bool:
    """Whether *exc*, raised by :func:`materialize_feature_version`, records a build stopped at server shutdown."""
    if isinstance(exc, FeatureMaterializationError):
        return exc.stopped_at_shutdown
    return isinstance(exc, UserCodeStartError) and exc.shutting_down



def build_failure_reason(exc: FeatureMaterializationError | UserCodeStartError) -> str:
    """Return the reason :func:`materialize_feature_version` stored, or tried to store, when it raised *exc*."""
    if isinstance(exc, FeatureMaterializationError):
        return exc.version.status_reason or _failure_reason(exc.__cause__ or exc)
    return _failure_reason(exc)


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
    on_version: Callable[[FeatureSetVersion], Awaitable[None]] | None = None,
) -> MaterializedFeatureVersion:
    """Create a feature set version and materialize it; the one path Stage 3 and the route share.

    PENDING, then MATERIALIZING, then the build in a new child process, awaited on a worker thread, then
    MATERIALIZED, with the build's materialization record merged into the version's metadata. A failure after MATERIALIZING sets FAILED and stores the error's text as the version's
    ``status_reason``, the text a training run records for the same failure. Zero usable rows raises
    ``FeatureMaterializationError``; a child process that cannot be started raises ``UserCodeStartError``;
    any other error is wrapped in ``FeatureMaterializationError``, with the original as ``__cause__``.

    *on_version*, when given, is awaited with the MATERIALIZING version before the build starts; if it raises,
    the version is set FAILED like a failed build, and nothing is built.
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
        if on_version is not None:
            await on_version(fsv)
        mat_result = await asyncio.to_thread(build_features, feature_store, ohlcv_path, feature_config, str(output_dir))
        if mat_result.usable_rows == 0:
            message = (
                f"{label} partition has 0 usable rows "
                f"(feature_lookback={mat_result.feature_lookback}, row_count={mat_result.row_count})"
            )
            raise FeatureMaterializationError(message, await _mark_failed(feature_registry, fsv, message))
        input_start, input_end = await asyncio.to_thread(_input_span, ohlcv_path)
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
            metadata={
                "materialization": {
                    "version_id": str(fsv.id),
                    "input_start": input_start.isoformat(),
                    "input_end": input_end.isoformat(),
                    "warmup_rows_trimmed": mat_result.feature_lookback,
                }
            },
        )
    except FeatureMaterializationError:
        raise
    except UserCodeStartError as exc:
        await _mark_failed(feature_registry, fsv, _failure_reason(exc))
        raise
    except Exception as exc:
        failed = await _mark_failed(feature_registry, fsv, _failure_reason(exc))
        stopped = isinstance(exc, ChildFeatureBuildError) and exc.stopped_at_shutdown
        raise FeatureMaterializationError(
            f"{label} feature materialization failed: {exc}", failed, stopped_at_shutdown=stopped
        ) from exc
    return MaterializedFeatureVersion(version=materialized, feature_path=feature_path)



def _failure_reason(error: BaseException | str) -> str:
    """Return the text of *error*, or the empty stage error's text when it has none."""
    return str(error) or EMPTY_STAGE_ERROR


async def _mark_failed(feature_registry: Any, fsv: FeatureSetVersion, reason: str) -> FeatureSetVersion:
    """Set FAILED with *reason*; a failure of that update is logged and the MATERIALIZING row is returned."""

    try:
        return await feature_registry.update_status(  # type: ignore[no-any-return]
            str(fsv.id), "FAILED", status_reason=reason
        )
    except Exception:
        logger.exception("could not set feature set version %s to FAILED", fsv.id)
        return fsv



_SUPPLIED_FIELDS = {"train": "feature_set_version_id", "val": "val_feature_set_version_id"}
_PARTITION_NAMES = {"train": "training", "val": "validation"}


def _partition_dataset_version_id(context: TrainingContext, partition: str) -> str | None:
    if partition == "train":
        return context.dataset_version_id
    if context.dataset_split_mode == "separate_versions":
        return context.val_dataset_version_id
    return context.val_dataset_version_id or context.dataset_version_id


async def _partition_bars(context: TrainingContext, registry: Any, partition: str) -> list[datetime]:
    """Return the partition's stored bars in UTC, in time order."""
    path = await _partition_source_path(
        context=context,
        registry=registry,
        partition_label=partition,
        dataset_version_id=_partition_dataset_version_id(context, partition),
        existing_version_id=None,
    )
    if isinstance(path, StageResult):
        raise PipelineError(str(path.error))
    if path is None:
        raise PipelineError(f"{partition} partition requires a source parquet path")
    bars: list[datetime] = (await asyncio.to_thread(_utc_timestamps, path)).drop_nulls().sort().to_list()
    return bars


def _feature_rows(version: FeatureSetVersion) -> list[datetime] | None:
    """Return the timestamps of a version's feature rows in UTC, in file order, or ``None`` when none can be read."""
    try:
        rows = _utc_timestamps(feature_file(version.storage_uri))
    except (OSError, ValueError, pl.exceptions.PolarsError):
        return None
    return rows.to_list() if rows.len() and not rows.null_count() else None


async def _supplied_version_problem(
    context: TrainingContext, registry: Any, partition: str, version: FeatureSetVersion, bars: list[datetime]
) -> str | None:
    """Return the error of a supplied version that was not built on its partition, or ``None``."""
    name = _PARTITION_NAMES[partition]
    rows = await asyncio.to_thread(_feature_rows, version)
    record = materialization_record(version)
    dataset_version_id = _partition_dataset_version_id(context, partition)
    whole = partition == "val"
    if record is None:
        cause = "has no materialization record"
    elif str(version.dataset_version_id) != str(dataset_version_id):
        cause = f"was built on dataset version {version.dataset_version_id}, not on {dataset_version_id}"
    elif not bars or record.input_start < bars[0] or record.input_end > bars[-1]:
        cause = f"was built on bars {_span(record.input_start, record.input_end)}, outside the {name} partition"
    elif whole and (record.input_start, record.input_end) != (bars[0], bars[-1]):
        cause = f"was built on bars {_span(record.input_start, record.input_end)}, not on the whole {name} partition"
    elif rows is None:
        cause = "has no usable feature file"
    elif whole and rows != bars[record.warmup_rows_trimmed :]:
        differs = _first_difference(rows, bars[record.warmup_rows_trimmed :])
        cause = (
            f"does not hold exactly the {name} partition's bars after its {record.warmup_rows_trimmed} trimmed rows; "
            f"the first timestamp that differs is {differs.isoformat()}"
        )
    elif whole:
        replay = await _replay_problem(registry, version, record)
        if replay is None:
            return None
        cause = replay
    else:
        return None

    field = _SUPPLIED_FIELDS[partition]
    held = f"its feature rows run {_span(rows[0], rows[-1])}" if rows else "no feature rows could be read"
    expected = f"bars run {_span(bars[0], bars[-1])}" if bars else "file holds no bars"
    return (
        f"Feature set version {version.id}, supplied as {field}, {cause}. For this version, {held}; the {name} "
        f"partition's {expected}. Omit {field} so the pipeline builds the {name} partition's features, or supply a "
        "version built on that partition."
    )


async def _replay_problem(registry: Any, version: FeatureSetVersion, record: MaterializationRecord) -> str | None:
    """Say how the rows a build trimmed differ from the ``feature_lookback`` its definition declares now, if they do."""
    definition = await registry.feature.get_definition(version.definition_id)
    trimmed, declared = record.warmup_rows_trimmed, definition.feature_lookback
    if trimmed == declared:
        return None
    return (
        f"trimmed {trimmed} rows, but its definition {version.definition_id} declares feature_lookback={declared}: a "
        f"chained run needs a definition whose feature_lookback is {trimmed}, or 0, which the first build sets, since "
        "a new build under the same definition would trim the same rows"
    )


def _span(first: datetime, last: datetime) -> str:
    return f"from {first.isoformat()} to {last.isoformat()}"


def _first_difference(rows: list[datetime], expected: list[datetime]) -> datetime:
    """Return the earliest timestamp at the first position where two different lists differ."""
    pairs = zip_longest(rows, expected)
    return min(value for value in next(pair for pair in pairs if pair[0] != pair[1]) if value is not None)


async def _check_supplied_versions(context: TrainingContext, registry: Any) -> str | None:
    """Return the error of the first version the request supplies that does not fit its partition, or ``None``."""
    for partition, field in _SUPPLIED_FIELDS.items():
        version_id = getattr(context, field)
        if version_id:
            version = await registry.feature.resolve_version(version_id)
            bars = await _partition_bars(context, registry, partition)
            problem = await _supplied_version_problem(context, registry, partition, version, bars)
            if problem is not None:
                return problem
    return None


async def _check_built_validation(context: TrainingContext, registry: Any, version: FeatureSetVersion) -> StageResult:
    """Compare the rows the validation build trimmed with the definition's ``feature_lookback`` after that build.

    A difference fails a run that chains a validation, whose replay would refuse the file, and adds one
    warning to a run that does not.
    """
    record = materialization_record(version)
    if record is None:
        raise PipelineError(f"feature set version {version.id} was built without a materialization record")
    definition = await registry.feature.get_definition(version.definition_id)
    trimmed, declared = record.warmup_rows_trimmed, definition.feature_lookback
    if trimmed == declared:
        return StageResult(status="COMPLETED")
    if context.chain_validation:
        return StageResult(
            status="FAILED",
            error=(
                f"The validation build of feature set version {version.id} trimmed {trimmed} rows, but feature set "
                f"definition {version.definition_id} declares feature_lookback={declared}. A chained run needs a "
                f"definition whose feature_lookback is {trimmed}, or 0, which the first build sets."
            ),
        )
    return StageResult(
        status="COMPLETED",
        warnings=[
            f"Feature lookback differs: feature set definition {version.definition_id} declares "
            f"feature_lookback={declared}, but the validation build of feature set version {version.id} trimmed "
            f"{trimmed} rows; a validation run of that version would fail its feature coverage check. Register a "
            f"feature set whose feature_lookback is {trimmed}, or 0, which the first build sets."
        ],
    )


async def stage_feature_materialize(context: TrainingContext) -> StageResult:
    """Materialize the train and validation feature partitions, or check the versions the request supplies."""

    registry = _require_dependency(context, "registry")
    data_service = _require_dependency(context, "data_service")
    feature_store = getattr(data_service, "feature_store", None)
    if feature_store is None:
        raise PipelineError("data_service.feature_store is required for FeatureMaterialize")

    feature_def = await registry.feature.get_definition(context.feature_set_definition_id)
    problem = await _check_supplied_versions(context, registry)
    if problem is not None:
        return StageResult(status="FAILED", error=problem)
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
    if context.val_feature_set_version_id:
        # The training build can have set a feature_lookback that was still 0 when the supplied version was checked.
        problem = await _check_supplied_versions(context, registry)
        if problem is not None:
            return StageResult(status="FAILED", error=problem)

    val_dataset_version_id = _partition_dataset_version_id(context, "val")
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
    warnings: list[str] = []
    if val_result.version is not None:
        comparison = await _check_built_validation(context, registry, val_result.version)
        if comparison.status == "FAILED":
            return comparison
        warnings = comparison.warnings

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
        warnings=warnings,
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
    return _MaterializedPartition(
        version_id=str(materialized.version.id), feature_path=materialized.feature_path, version=materialized.version
    )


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
