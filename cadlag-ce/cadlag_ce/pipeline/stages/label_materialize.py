# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.



"""Label materialization stage and builder identity resolution for training pipelines."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import cadlag_sdk.labels as sdk_labels
from cadlag_ce.core.config import LabelsSettings
from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.data.label_store import (
    LABEL_IDENTITY_TIMEOUT_SECONDS,
    is_user_label_builder,
    loaded_builder_source,
    materialize_labels,
    resolve_label_builder,
    run_user_label_builder,
)
from cadlag_ce.pipeline.types import PipelineError, StageResult, TrainingContext, training_default_warning
from cadlag_ce.registry.label_registry import (
    CreateLabelSetVersionRequest,
    LabelSetVersion,
    RegisterLabelSetRequest,
)
from cadlag_sdk.labels import LabelBuildError, LabelSchema, LabelSpec

if TYPE_CHECKING:
    from cadlag_ce.data.label_store import LabelMaterializationResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LabelBuilderIdentity:
    """Resolved path, version, schema and optional source snapshot of a label builder.

    ``builder_path`` is the import path the label set is recorded under: the public path
    for a class that ``cadlag_sdk.labels`` exports, otherwise the requested path.
    """

    builder_path: str
    builder_version: str
    label_schema: LabelSchema
    source_text: str | None
    source_sha256: str | None


def _public_builder_path(builder_class: type) -> str | None:
    """Return ``cadlag_sdk.labels:Name`` when ``cadlag_sdk.labels`` exports exactly this class."""
    for name in sdk_labels.__all__:
        if getattr(sdk_labels, name, None) is builder_class:
            return f"cadlag_sdk.labels:{name}"
    return None


def label_builder_identity(spec: LabelSpec) -> LabelBuilderIdentity:
    """Resolve a label builder, read its schema and capture user-builder source text.

    A builder whose module is in a Cadlag platform package is resolved in this process and reads no
    source. Any other builder is user code: it is imported and its ``schema()`` called in a new child
    process, which compiles the module that defines the class from the bytes it reads, and returns
    them as UTF-8 text with their SHA-256. A class that ``cadlag_sdk.labels`` exports is a platform
    builder whatever path names it, and is recorded under its public path with no source.

    Raises:
        LabelBuildError: If the builder path is invalid, ``schema()`` does not return a ``LabelSchema``
            or the builder fails; for a user builder also if its child stops without a result or does
            not finish within the identity time limit. An error raised by a platform builder's
            ``schema()`` is passed through unchanged.
        ValueError: If a user builder's defining module source is unreadable or not UTF-8.
        UserCodeStartError: If the child process could not be started.
    """
    if not is_user_label_builder(spec.builder):
        return _identity(spec, read_source=False)
    reply = run_user_label_builder(
        spec.builder,
        "cadlag_ce.pipeline.stages.label_materialize:_identity_in_child",
        {"spec": spec.model_dump(mode="json")},
        timeout=LABEL_IDENTITY_TIMEOUT_SECONDS,
    )
    return LabelBuilderIdentity(
        builder_path=reply["builder_path"],
        builder_version=reply["builder_version"],
        label_schema=LabelSchema.model_validate(reply["label_schema"]),
        source_text=reply["source_text"],
        source_sha256=reply["source_sha256"],
    )


def _identity(spec: LabelSpec, *, read_source: bool) -> LabelBuilderIdentity:
    builder = resolve_label_builder(spec.builder)
    label_schema = builder.schema(spec.params)
    if not isinstance(label_schema, LabelSchema):
        raise LabelBuildError(
            f"label builder {spec.builder!r} schema() returned {type(label_schema).__name__}, not a LabelSchema"
        )
    public_path = _public_builder_path(type(builder))
    source_text: str | None = None
    source_sha256: str | None = None
    if read_source and public_path is None:
        source_text, source_sha256 = loaded_builder_source(type(builder))
    return LabelBuilderIdentity(
        builder_path=public_path or spec.builder,
        builder_version=builder.version,
        label_schema=label_schema,
        source_text=source_text,
        source_sha256=source_sha256,
    )


def _identity_in_child(payload: dict[str, Any]) -> dict[str, Any]:
    identity = _identity(LabelSpec.model_validate(payload["spec"]), read_source=True)
    return {
        "builder_path": identity.builder_path,
        "builder_version": identity.builder_version,
        "label_schema": identity.label_schema.model_dump(mode="json"),
        "source_text": identity.source_text,
        "source_sha256": identity.source_sha256,
    }


def label_set_request(spec: LabelSpec, identity: LabelBuilderIdentity) -> RegisterLabelSetRequest:
    """Build the label set request that both training admission and the stage send to the registry."""
    return RegisterLabelSetRequest(
        name=spec.name,
        label_config={"builder": identity.builder_path, "params": dict(spec.params)},
        builder_version=identity.builder_version,
        label_schema=identity.label_schema.model_dump(mode="json"),
        source_sha256=identity.source_sha256,
        source_text=identity.source_text,
    )


async def stage_label_materialize(context: TrainingContext) -> StageResult:
    """Resolve or register the label set definition and materialize train and validation labels."""
    registry = _require_dependency(context, "registry")
    label_registry = getattr(registry, "label", None)
    if label_registry is None:
        raise PipelineError("registry.label is required for LabelMaterialize")
    data_service = _require_dependency(context, "data_service")
    label_store = getattr(data_service, "label_store", None)
    if label_store is None:
        raise PipelineError("data_service.label_store is required for LabelMaterialize")

    spec = context.label
    if spec is None:
        return StageResult(status="FAILED", error="LabelMaterialize requires context.label")

    try:
        identity = await asyncio.to_thread(label_builder_identity, spec)
    except (LabelBuildError, ValueError) as exc:
        return StageResult(status="FAILED", error=str(exc))

    # The label files are made under the path the definition records, so their environment record names its distribution.
    spec = spec.model_copy(update={"builder": identity.builder_path})

    context.label = spec
    definition_request = label_set_request(spec, identity)
    schema_dict = definition_request.label_schema
    try:
        definition = await label_registry.register_or_resolve_definition(definition_request)
    except ConflictError as exc:
        return StageResult(status="FAILED", error=str(exc))

    context.label_set_definition_id = str(definition.id)
    context.label_schema = schema_dict
    context.label_columns = [column.name for column in identity.label_schema.columns]

    check_rows = _resolve_check_rows(context)
    warnings: list[str] = []
    if context.label_check_rows is None:
        context.training_defaults_applied["label_check_rows"] = check_rows
        warnings.append(training_default_warning("label_check_rows", check_rows))

    # From here on every outcome, an error included, is returned with the default this stage reported.
    try:
        result = await _materialize_partitions(
            context,
            label_registry=label_registry,
            label_store=label_store,
            spec=spec,
            definition_id=str(definition.id),
            check_rows=check_rows,
            source_sha256=identity.source_sha256,
        )
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc), warnings=warnings)
    result.warnings = warnings
    return result


async def _materialize_partitions(
    context: TrainingContext,
    *,
    label_registry: Any,
    label_store: Any,
    spec: LabelSpec,
    definition_id: str,
    check_rows: int,
    source_sha256: str | None,
) -> StageResult:
    run_tag = context.run_id.replace("-", "")

    train_outcome = await _materialize_partition(
        label_registry=label_registry,
        label_store=label_store,
        definition_id=definition_id,
        spec=spec,
        partition="train",
        run_tag=run_tag,
        feature_set_version_id=context.feature_set_version_id,
        feature_storage_uri=context.materialized_feature_path,
        check_rows=check_rows,
        source_sha256=source_sha256,
    )
    if isinstance(train_outcome, StageResult):
        return train_outcome
    train_version, train_result = train_outcome
    context.label_set_version_id = str(train_version.id)
    context.label_path = train_result.storage_uri

    val_outcome = await _materialize_partition(
        label_registry=label_registry,
        label_store=label_store,
        definition_id=definition_id,
        spec=spec,
        partition="val",
        run_tag=run_tag,
        feature_set_version_id=context.val_feature_set_version_id,
        feature_storage_uri=context.val_materialized_feature_path,
        check_rows=check_rows,
        source_sha256=source_sha256,
    )
    if isinstance(val_outcome, StageResult):
        return val_outcome
    val_version, val_result = val_outcome
    context.val_label_set_version_id = str(val_version.id)
    context.val_label_path = val_result.storage_uri

    return StageResult(
        status="COMPLETED",
        output={
            "label_set_definition_id": context.label_set_definition_id,
            "label_set_version_id": context.label_set_version_id,
            "val_label_set_version_id": context.val_label_set_version_id,
            "label_check_rows": check_rows,
            "train_sample_count": train_result.sample_count,
            "val_sample_count": val_result.sample_count,
        },
    )


async def _materialize_partition(
    *,
    label_registry: Any,
    label_store: Any,
    definition_id: str,
    spec: LabelSpec,
    partition: str,
    run_tag: str,
    feature_set_version_id: str | None,
    feature_storage_uri: str | None,
    check_rows: int,
    source_sha256: str | None,
) -> tuple[LabelSetVersion, LabelMaterializationResult] | StageResult:
    if not feature_set_version_id:
        return StageResult(status="FAILED", error=f"{partition} partition requires feature_set_version_id")
    if not feature_storage_uri:
        return StageResult(status="FAILED", error=f"{partition} partition requires materialized_feature_path")

    version_tag = f"{spec.name}_{partition}_{run_tag}"
    version: LabelSetVersion = await label_registry.create_version(
        CreateLabelSetVersionRequest(
            definition_id=definition_id,
            feature_set_version_id=feature_set_version_id,
            version_tag=version_tag,
        )
    )
    version = await label_registry.update_status(str(version.id), "MATERIALIZING")
    try:
        mat_result: LabelMaterializationResult = await asyncio.to_thread(
            materialize_labels,
            label_store,
            feature_storage_uri,
            spec,
            str(version.id),
            check_rows,
            source_sha256=source_sha256,
        )
        version = await label_registry.update_status(
            str(version.id),
            "MATERIALIZED",
            row_count=mat_result.row_count,
            sample_count=mat_result.sample_count,
            content_hash=mat_result.content_hash,
            storage_uri=mat_result.storage_uri,
            metadata={
                "class_counts": mat_result.class_counts,
                "checked_positions": mat_result.checked_positions,
                "environment": mat_result.environment,
            },
        )
    except Exception as exc:
        error = f"{partition} partition: {exc}"
        await _mark_failed(label_registry, version, error)
        return StageResult(status="FAILED", error=error)
    return version, mat_result


async def _mark_failed(label_registry: Any, version: LabelSetVersion, reason: str) -> None:
    try:
        await label_registry.update_status(str(version.id), "FAILED", status_reason=reason)
    except Exception:
        logger.exception("could not set label set version %s to FAILED", version.id)


def _resolve_check_rows(context: TrainingContext) -> int:
    if context.label_check_rows is not None:
        return context.label_check_rows
    if "label_check_rows_default" in context.config:
        return int(context.config["label_check_rows_default"])
    return LabelsSettings().conformance_check_rows


def _require_dependency(context: TrainingContext, key: str) -> Any:
    value = context.config.get(key)
    if value is None:
        raise PipelineError(f"TrainingContext.config['{key}'] is required for LabelMaterialize")
    return value
