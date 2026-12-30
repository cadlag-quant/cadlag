# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.













"""Checks that refuse an invalid training or validation request before it reserves capacity or writes."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, get_args
from uuid import UUID

from cadlag_ce.core.domain import aware_datetime_or_none
from cadlag_ce.core.exceptions import InvalidRequestError, ResourceNotFoundError
from cadlag_ce.core.parameter_timeline import normalize_parameters
from cadlag_ce.core.user_code import UserCodeStartError
from cadlag_ce.core.validation_criteria import criteria_problems
from cadlag_ce.execution.dataset_bars import to_utc_datetime
from cadlag_ce.pipeline.stages.label_materialize import label_builder_identity, label_set_request
from cadlag_ce.pipeline.stages.trainer_execution import label_output_contract
from cadlag_ce.registry.dataset_registry import lookup_ingestion
from cadlag_sdk.labels import LabelSpec

if TYPE_CHECKING:
    from collections.abc import Awaitable, Mapping
    from datetime import datetime

    from cadlag_ce.pipeline.stages.label_materialize import LabelBuilderIdentity
    from cadlag_ce.pipeline.types import TrainingPipelineRequest, ValidationPipelineRequest

TrainingFramework = Literal["tensorflow", "pytorch"]
DatasetSplitMode = Literal["auto_ratio", "date_range", "separate_versions"]


async def admit_training_request(request: TrainingPipelineRequest, registry: Any) -> None:
    """Refuse a training request that would fail for a reason the request itself holds.

    The checks run in a fixed order and stop at the first refusal, so the order decides
    which refusal a request receives. A refusal names its field, column or module.
    Admission reads the registry but writes nothing. It checks ``selected_params`` against
    the parameter rules and keeps them on the request in normalized form.

    Raises:
        InvalidRequestError: For a malformed request, builder, schema, output setting,
            label column, validation criterion or ``selected_params`` (HTTP 422).
        ConflictError: For a label set name or builder source that conflicts with a stored
            definition or source snapshot (HTTP 409).
        RuntimeError: If the registry is composed without ``label`` or ``feature``, a wiring
            error and not a refusal.
    """
    label_registry = getattr(registry, "label", None)
    feature_registry = getattr(registry, "feature", None)
    if label_registry is None or feature_registry is None:
        raise RuntimeError("registry.label and registry.feature are required for training admission")

    spec = _check_request_fields(request)
    identity = await _resolve_builder(spec)
    try:
        await label_registry.check_definition(label_set_request(spec, identity))
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc
    label_columns = [column.name for column in identity.label_schema.columns]
    try:
        label_output_contract(
            identity.label_schema.model_dump(mode="json"), request.hyperparameters, request.class_mapping
        )
    except ValueError as exc:
        raise InvalidRequestError(str(exc)) from exc
    for field_name, version_id in (
        ("feature_set_version_id", request.feature_set_version_id),
        ("val_feature_set_version_id", request.val_feature_set_version_id),
    ):
        if version_id is not None:
            await _check_label_columns(feature_registry, field_name, version_id, label_columns)

    if request.framework not in get_args(TrainingFramework):
        raise InvalidRequestError(f"Unsupported framework: {request.framework!r}")
    if request.dataset_split_mode not in get_args(DatasetSplitMode):
        raise InvalidRequestError(f"Unsupported dataset_split_mode: {request.dataset_split_mode!r}")
    await _reference("feature_set_definition_id", feature_registry.get_definition(request.feature_set_definition_id))
    if request.dataset_id is not None:
        await _reference("dataset_id", registry.dataset.get_dataset(request.dataset_id))
    if request.dataset_version_id is not None:
        await _reference("dataset_version_id", registry.dataset.resolve_version(request.dataset_version_id))
    if request.val_dataset_version_id is not None:
        await _reference("val_dataset_version_id", registry.dataset.resolve_version(request.val_dataset_version_id))
    if request.ingestion_ref is not None:
        await _reference("ingestion_ref", lookup_ingestion(registry.pool, request.ingestion_ref))
    if request.experiment_id is not None:
        await _reference("experiment_id", registry.experiment.get_experiment(request.experiment_id))
    if request.risk_profile_id is not None:
        await _reference("risk_profile_id", registry.risk.get(request.risk_profile_id))


def _check_request_fields(request: TrainingPipelineRequest) -> LabelSpec:
    spec = request.label
    if not isinstance(spec, LabelSpec):
        raise InvalidRequestError("label must be a LabelSpec with name, builder and params")
    rows = request.label_check_rows
    if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 2):
        raise InvalidRequestError(f"label_check_rows must be an integer of at least 2, got {rows!r}")
    if "target_column" in request.hyperparameters:
        raise InvalidRequestError("hyperparameters must not contain 'target_column'; the label names the target")
    _check_split_fields(request)
    _check_criteria(request.validation_config)
    _admit_selected_params(request)
    return spec


def _check_split_fields(request: TrainingPipelineRequest) -> None:
    """Refuse a purge gap below 0 and a trainer validation fraction not above 0 and below 1."""
    gap = request.purge_gap_bars
    if isinstance(gap, bool) or not isinstance(gap, int) or gap < 0:
        raise InvalidRequestError(f"purge_gap_bars must be an integer of at least 0, got {gap!r}")
    fraction = request.trainer_val_fraction
    # NaN and the infinities fail the range comparison.
    if isinstance(fraction, bool) or not isinstance(fraction, int | float) or not 0 < fraction < 1:
        raise InvalidRequestError(f"trainer_val_fraction must be a number above 0 and below 1, got {fraction!r}")


def _check_criteria(values: Mapping[str, Any] | None) -> None:
    """Refuse a ``validation_config`` key that is not a criterion and a value outside its range, naming each key."""
    problems = criteria_problems(values or {})
    if problems:
        raise InvalidRequestError("; ".join(f"validation_config.{key}: {problem}" for key, problem in problems))


async def admit_validation_request(
    request: ValidationPipelineRequest, registry: Any, *, chained: bool = False
) -> list[str]:
    """Refuse a validation request that would fail for a reason the request itself holds.

    Admission checks the criteria and the bar window, keeps ``selected_params`` in normalized form and verifies the
    supplied references. It then compares the window, or the whole dataset version without one, with the bars the
    named model trained on. It reads the registry but writes nothing.

    Args:
        request: The validation request.
        registry: The composed registry.
        chained: Whether a training run starts this validation on its own validation partition, which is never compared.

    Returns:
        The version tags of the models whose training range is not fully known, so not fully checked.

    Raises:
        InvalidRequestError: For a malformed criterion, parameter or window, a window outside the dataset version's
            dates, a reference that does not exist, or an overlap with the model's training range (HTTP 422).
    """
    _check_criteria(request.validation_config)
    _admit_selected_params(request)
    window = _check_window(request)
    dataset_version = await _reference(
        "dataset_version_id", registry.dataset.resolve_version(request.dataset_version_id)
    )
    await _reference("feature_set_version_id", registry.feature.resolve_version(request.feature_set_version_id))
    if request.strategy_version_id is not None:
        await _reference("strategy_version_id", registry.strategy.get(request.strategy_version_id))
    model = None
    if request.model_version_id is not None:
        model = await _reference("model_version_id", registry.model.get(request.model_version_id))
    if request.risk_profile_id is not None:
        await _reference("risk_profile_id", registry.risk.get(request.risk_profile_id))
    if request.chained_label_set_version_id is not None:
        await _reference(
            "chained_label_set_version_id", registry.label.resolve_version(request.chained_label_set_version_id)
        )
    if request.chained_experiment_id is not None:
        await _reference("chained_experiment_id", registry.experiment.get_experiment(request.chained_experiment_id))
    if window is not None:
        _check_window_inside(window, dataset_version)
    if model is None or chained:
        return []
    return await _check_training_range(registry, model, window, dataset_version)


def _check_window(request: ValidationPipelineRequest) -> tuple[datetime, datetime] | None:
    """Return the request's window in UTC, ``None`` without one; refuse one bound alone, no zone or a reversed pair."""
    start, end = request.window_start, request.window_end
    if start is None and end is None:
        return None
    if start is None:
        raise InvalidRequestError("window_start: required with window_end; send both bounds or neither")
    if end is None:
        raise InvalidRequestError("window_end: required with window_start; send both bounds or neither")
    first, last = _utc_bound("window_start", start), _utc_bound("window_end", end)
    if first > last:
        raise InvalidRequestError(f"window_start: {first.isoformat()} is after window_end {last.isoformat()}")
    return first, last


def _utc_bound(name: str, bound: datetime) -> datetime:
    if bound.utcoffset() is None:
        raise InvalidRequestError(f"{name}: must be a date and time with a time zone, got {bound.isoformat()}")
    try:
        return to_utc_datetime(bound)
    except OverflowError as exc:
        raise InvalidRequestError(f"{name}: {bound.isoformat()} has no date and time in UTC") from exc


def _check_window_inside(window: tuple[datetime, datetime], dataset_version: Any) -> None:
    first, last = _version_span(dataset_version)
    if window[0] < first or window[1] > last:
        raise InvalidRequestError(
            f"window_start, window_end: the window {_span_text(window)} is not inside the dates of the dataset "
            f"version, {_span_text((first, last))}"
        )


def _version_span(dataset_version: Any) -> tuple[datetime, datetime]:
    """Return a dataset version's first and last instant in UTC; its end date includes that whole day."""
    first = to_utc_datetime(str(dataset_version.start_date))
    last = to_utc_datetime(str(dataset_version.end_date)).replace(hour=23, minute=59, second=59)
    return first, last


@dataclass(frozen=True)
class _TrainingRanges:
    """The spans a model trained on, each with both ends inside it."""

    ranges: tuple[tuple[datetime, datetime], ...]
    # Whether the model lists a training dataset version that could not be read, so its ranges may be incomplete.
    unreadable: bool = False


async def _check_training_range(
    registry: Any, model: Any, window: tuple[datetime, datetime] | None, dataset_version: Any
) -> list[str]:
    """Refuse an overlap with the bars *model* trained on; return its version tag when they are not fully known."""
    training = await _training_ranges(registry, model)
    if training.ranges:
        compared = window or _version_span(dataset_version)
        for trained in training.ranges:
            first, last = max(trained[0], compared[0]), min(trained[1], compared[1])
            if first <= last:
                name = "the window" if window is not None else "the dataset version"
                raise InvalidRequestError(
                    f"model_version_id: model {model.version_tag} trained on {_span_text(trained)}, and {name} "
                    f"{_span_text(compared)} overlaps it from {_span_text((first, last))}. "
                    "Choose a window that starts after the training range"
                )
    if training.unreadable or not training.ranges:
        return [str(model.version_tag)]
    return []


async def _training_ranges(registry: Any, model: Any) -> _TrainingRanges:
    config = model.config_json
    start = aware_datetime_or_none(config.get("training_range_start"))
    end = aware_datetime_or_none(config.get("training_range_end"))
    if start is not None and end is not None and start <= end and await _range_proven(registry.pool, str(model.id)):
        return _TrainingRanges(((to_utc_datetime(start), to_utc_datetime(end)),))

    listed = config.get("training_dataset_version_ids")
    ranges: list[tuple[datetime, datetime]] = []
    unreadable = False
    for entry in listed if isinstance(listed, list) else []:
        version = await _listed_version(registry, entry)
        if version is None:
            unreadable = True
        else:
            ranges.append(_version_span(version))
    return _TrainingRanges(tuple(ranges), unreadable)


async def _range_proven(pool: Any, model_id: str) -> bool:
    """Return whether a completed training stage logged that it recorded this model's training range."""
    # The range keys alone prove nothing: an earlier trainer or an outside registration can carry them.
    async with pool.acquire() as conn:
        return bool(
            await conn.fetchval(
                """
                SELECT EXISTS (
                    SELECT 1 FROM pipeline_stage_logs
                    WHERE stage_name = 'trainer_execution' AND status = 'COMPLETED'
                      AND output_json->>'model_version_id' = $1
                      AND output_json->'training_range_recorded' = 'true'::jsonb
                )
                """,
                model_id,
            )
        )


async def _listed_version(registry: Any, entry: object) -> Any | None:
    """Return the dataset version a model lists, or ``None`` when it is not an ID or the registry does not hold it."""
    if not isinstance(entry, str):
        return None
    try:
        # The registry parses the ID too, and its error for bad text does not say that nothing was found.
        UUID(entry)
    except ValueError:
        return None
    try:
        return await registry.dataset.resolve_version(entry)
    except (ResourceNotFoundError, ValueError) as exc:
        if not _is_missing(exc):
            raise
        return None


def _span_text(span: tuple[datetime, datetime]) -> str:
    return f"{span[0].isoformat()} to {span[1].isoformat()}"


async def _reference(field: str, lookup: Awaitable[Any]) -> Any:
    """Translate missing inputs only. A broken registry or unreadable row is a server failure."""
    try:
        return await lookup
    except (ResourceNotFoundError, ValueError) as exc:
        if not _is_missing(exc):
            raise
        raise InvalidRequestError(f"{field}: {exc}") from exc


def _is_missing(exc: ResourceNotFoundError | ValueError) -> bool:
    return not isinstance(exc, ValueError) or str(exc).rstrip(".").endswith(" not found")


def _admit_selected_params(request: TrainingPipelineRequest | ValidationPipelineRequest) -> None:
    # An absent field stays absent: the registry stores a missing parameter set as {}.
    if request.selected_params is None:
        return
    try:
        request.selected_params = normalize_parameters(request.selected_params)
    except InvalidRequestError as exc:
        raise InvalidRequestError(f"selected_params: {exc}") from exc


async def _resolve_builder(spec: LabelSpec) -> LabelBuilderIdentity:
    # The builder is user code: its import and schema() run off the event loop, and any
    # exception they raise is a refusal of the request, not a server error.
    try:
        return await asyncio.to_thread(label_builder_identity, spec)
    except UserCodeStartError:
        # The server could not start the process that runs the builder: a server error, not a refusal.
        raise
    except Exception as exc:
        text = str(exc)
        if not isinstance(exc, ValueError):
            text = f"{type(exc).__name__}: {text}"
        if spec.builder not in text:
            text = f"{text} (label builder {spec.builder!r})"
        raise InvalidRequestError(text) from exc


async def _check_label_columns(
    feature_registry: Any,
    field_name: str,
    version_id: str,
    label_columns: list[str],
) -> None:
    version = await _reference(field_name, feature_registry.resolve_version(version_id))
    feature_schema = getattr(version, "feature_schema", None)
    if not isinstance(feature_schema, dict):
        return
    for column in label_columns:
        if column in feature_schema:
            raise InvalidRequestError(f"label column {column!r} collides with a column of {field_name} {version_id!r}")
