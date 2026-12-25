# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.








"""Checks that refuse an invalid training or validation request before it reserves capacity or writes."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, Literal, get_args

from pydantic import ValidationError

from cadlag_ce.core.exceptions import InvalidRequestError, ResourceNotFoundError
from cadlag_ce.core.parameter_timeline import normalize_parameters
from cadlag_ce.core.user_code import UserCodeStartError
from cadlag_ce.pipeline.stages.label_materialize import label_builder_identity, label_set_request
from cadlag_ce.pipeline.stages.trainer_execution import label_output_contract
from cadlag_ce.pipeline.types import check_validation_thresholds
from cadlag_ce.registry.dataset_registry import lookup_ingestion
from cadlag_sdk.labels import LabelSpec

if TYPE_CHECKING:
    from collections.abc import Awaitable

    from cadlag_ce.pipeline.stages.label_materialize import LabelBuilderIdentity
    from cadlag_ce.pipeline.types import TrainingPipelineRequest, ValidationPipelineRequest

# The ValidationConfig thresholds the predictive validation stage reads.
_STAGE_THRESHOLD_KEYS = ("min_accuracy", "min_r_squared", "max_overlap_bars")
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
            label column, validation threshold or ``selected_params`` (HTTP 422).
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
    if request.validation_config is not None:
        refused = [key for key in request.validation_config if key not in _STAGE_THRESHOLD_KEYS]
        if refused:
            raise InvalidRequestError(
                f"validation_config refuses {', '.join(repr(key) for key in refused)}; "
                f"it overrides only {', '.join(_STAGE_THRESHOLD_KEYS)}"
            )
        try:
            check_validation_thresholds(request.validation_config)
        except ValidationError as exc:
            raise InvalidRequestError(
                "; ".join(f"validation_config.{error['loc'][0]}: {error['msg']}" for error in exc.errors())
            ) from exc
    _admit_selected_params(request)
    return spec


async def admit_validation_request(request: ValidationPipelineRequest, registry: Any) -> None:
    """Normalize parameters and verify supplied references before creating a validation run."""
    _admit_selected_params(request)
    await _reference("dataset_version_id", registry.dataset.resolve_version(request.dataset_version_id))
    await _reference("feature_set_version_id", registry.feature.resolve_version(request.feature_set_version_id))
    if request.strategy_version_id is not None:
        await _reference("strategy_version_id", registry.strategy.get(request.strategy_version_id))
    if request.model_version_id is not None:
        await _reference("model_version_id", registry.model.get(request.model_version_id))
    if request.risk_profile_id is not None:
        await _reference("risk_profile_id", registry.risk.get(request.risk_profile_id))
    if request.chained_label_set_version_id is not None:
        await _reference(
            "chained_label_set_version_id", registry.label.resolve_version(request.chained_label_set_version_id)
        )
    if request.chained_experiment_id is not None:
        await _reference("chained_experiment_id", registry.experiment.get_experiment(request.chained_experiment_id))


async def _reference(field: str, lookup: Awaitable[Any]) -> Any:
    """Translate missing inputs only. A broken registry or unreadable row is a server failure."""
    try:
        return await lookup
    except (ResourceNotFoundError, ValueError) as exc:
        if isinstance(exc, ValueError) and not str(exc).rstrip(".").endswith(" not found"):
            raise
        raise InvalidRequestError(f"{field}: {exc}") from exc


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
