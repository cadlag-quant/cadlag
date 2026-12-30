# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Feature set registry API routes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from cadlag_ce.api.routes import PageBound, RequestBody, ensure_module, nested_request_error, raise_registry_error
from cadlag_ce.core.artifact_hash import dataset_file
from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.pipeline.stages.feature_materialize import FeatureMaterializationError, materialize_feature_version
from cadlag_ce.registry.feature_registry import (
    FEATURE_TRANSITIONS,
    FeatureSetDefinition,
    FeatureSetVersion,
    RegisterFeatureSetRequest,
)
from cadlag_ce.registry.strategy_registry import InvalidTransitionError
from cadlag_sdk.features import FeatureGroupDef

logger = logging.getLogger(__name__)
router = APIRouter(tags=["Feature Sets"])

# The other lifecycle moves belong to feature materialization.
_API_TARGETS = frozenset({"STALE", "ARCHIVED"})


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterFeatureSetSchema(RequestBody):
    name: str
    feature_config: dict[str, Any]
    feature_lookback: int = Field(default=0, ge=0, le=2_147_483_647, strict=True)
    description: str | None = None
    metadata: dict[str, Any] | None = None

    @field_validator("feature_config")
    @classmethod
    def _check_group_keys(cls, value: dict[str, Any]) -> dict[str, Any]:
        # The SDK accepts builder-specific keys on settings, but group fields are fixed.
        groups = value.get("groups")
        if isinstance(groups, dict):
            cls._reject_unknown_keys(
                [
                    ("groups", name, key)
                    for name, group in groups.items()
                    if isinstance(group, dict)
                    for key in group
                    if key not in FeatureGroupDef.model_fields
                ]
            )
        return value

    def to_request(self) -> RegisterFeatureSetRequest:
        return RegisterFeatureSetRequest(**self.model_dump())


class CreateFeatureVersionSchema(RequestBody):
    dataset_version_id: UUID
    version_tag: str | None = None
    metadata: dict[str, Any] | None = None


class UpdateFeatureVersionStatusSchema(RequestBody):
    status: str
    reason: str = ""


class FeatureSetResponse(_RouteModel):
    id: str
    name: str
    feature_config: dict[str, Any]
    feature_lookback: int
    description: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class FeatureSetVersionResponse(_RouteModel):
    id: str
    definition_id: str
    dataset_version_id: str
    version_tag: str
    status: str
    feature_schema: dict[str, Any] | None = None
    row_count: int | None = None
    content_hash: str | None = None
    storage_uri: str | None = None
    materialized_at: str | None = None
    metadata: dict[str, Any] | None = None
    status_reason: str | None = None
    created_at: str | None = None


def _feature_registry(request: Request) -> Any:
    return ensure_module(request.app.state.registry.feature, "Feature registry")


def _api_targets(current: str) -> list[str]:
    """Return the statuses the API can move a version in ``current`` to, sorted."""
    return sorted(to for frm, to in FEATURE_TRANSITIONS if frm == current and to in _API_TARGETS)


@router.post("/", response_model=FeatureSetResponse, status_code=status.HTTP_201_CREATED)
async def register_feature_set(schema: RegisterFeatureSetSchema, request: Request) -> FeatureSetDefinition:
    try:
        return cast("FeatureSetDefinition", await _feature_registry(request).register_definition(schema.to_request()))
    except ValidationError as exc:
        raise nested_request_error("feature_config", exc) from exc
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("/", response_model=list[FeatureSetResponse])
async def list_feature_sets(
    request: Request, limit: PageBound = 50, offset: PageBound = 0
) -> list[FeatureSetDefinition]:
    return cast(
        "list[FeatureSetDefinition]", await _feature_registry(request).list_definitions(limit=limit, offset=offset)
    )


@router.get("/versions/", response_model=list[FeatureSetVersionResponse])
async def list_feature_versions(
    request: Request,
    definition_id: UUID | None = None,
    status: str | None = None,
    limit: PageBound = 50,
    offset: PageBound = 0,
) -> list[FeatureSetVersion]:
    return cast(
        "list[FeatureSetVersion]",
        await _feature_registry(request).list_versions(
            definition_id=str(definition_id) if definition_id is not None else None,
            status=status,
            limit=limit,
            offset=offset,
        ),
    )


@router.get("/versions/{version_id}", response_model=FeatureSetVersionResponse)
async def resolve_feature_version(version_id: UUID, request: Request) -> FeatureSetVersion:
    try:
        return cast("FeatureSetVersion", await _feature_registry(request).resolve_version(str(version_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.patch("/versions/{version_id}/status", response_model=FeatureSetVersionResponse)
async def update_feature_version_status(
    version_id: UUID,
    schema: UpdateFeatureVersionStatusSchema,
    request: Request,
) -> FeatureSetVersion:
    """Mark a materialized version stale, or archive a version that is materialized, stale or failed.

    The other lifecycle transitions belong to feature materialization and are refused with 409.
    Archiving is also refused while a prediction or a label version that is not archived references the version.
    """
    registry = _feature_registry(request)
    try:
        current = cast("FeatureSetVersion", await registry.resolve_version(str(version_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    allowed = _api_targets(current.status)
    if schema.status not in allowed:
        raise ConflictError(
            f"Feature set version '{version_id}' is '{current.status}', and the status patch cannot move it to "
            f"'{schema.status}'. From '{current.status}' the allowed targets are: {allowed}."
        )
    try:
        return cast("FeatureSetVersion", await registry.update_status(str(version_id), schema.status))
    except (InvalidTransitionError, ValueError) as exc:
        raise_registry_error(exc)


@router.get("/{definition_id}", response_model=FeatureSetResponse)
async def get_feature_set(definition_id: UUID, request: Request) -> FeatureSetDefinition:
    try:
        return cast("FeatureSetDefinition", await _feature_registry(request).get_definition(str(definition_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)



@router.post("/{definition_id}/versions", response_model=FeatureSetVersionResponse, status_code=status.HTTP_201_CREATED)
async def create_feature_version(
    definition_id: UUID,
    schema: CreateFeatureVersionSchema,
    request: Request,
) -> FeatureSetVersion:
    """Create a feature set version and materialize it; it ends MATERIALIZED, or FAILED on a materialization error."""
    registry = request.app.state.registry
    feature_registry = _feature_registry(request)
    try:
        definition = await feature_registry.get_definition(str(definition_id))
        dataset_version = await ensure_module(registry.dataset, "Dataset registry").resolve_version(
            str(schema.dataset_version_id)
        )
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    if not dataset_version.storage_uri:
        raise ConflictError(f"Dataset version '{schema.dataset_version_id}' has no storage_uri")
    feature_store = ensure_module(getattr(request.app.state, "data_service", None), "Data service").feature_store
    output_dir = (
        Path(feature_store.parquet_root)
        / "features"
        / str(definition_id)
        / str(schema.dataset_version_id)
        / uuid4().hex
    )
    try:
        materialized = await materialize_feature_version(
            feature_registry=feature_registry,
            feature_store=feature_store,
            definition_id=str(definition_id),
            feature_config=definition.feature_config,
            dataset_version_id=str(schema.dataset_version_id),
            ohlcv_path=str(dataset_file(dataset_version.storage_uri)),
            output_dir=output_dir,
            version_tag=schema.version_tag,
            metadata=schema.metadata,
            label="requested",
        )
    except FeatureMaterializationError as exc:
        logger.warning("feature set version %s is FAILED: %s", exc.version.id, exc)
        return exc.version
    except ValueError as exc:
        raise_registry_error(exc)
    return materialized.version
