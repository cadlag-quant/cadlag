# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Label set registry API routes: definitions, stored builder source, versions, status patch and verify."""

from __future__ import annotations

from typing import Any, cast
from uuid import UUID  # noqa: TC003

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from cadlag_ce.api.routes import PageBound, ensure_module, raise_registry_error
from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.registry.label_registry import (
    LABEL_TRANSITIONS,
    LabelSetDefinition,
    LabelSetVersion,
    SourceSnapshot,
)
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

router = APIRouter(tags=["Label Sets"])



_API_TARGETS = frozenset({"STALE", "ARCHIVED"})


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class UpdateLabelSetVersionStatusSchema(_RouteModel):
    model_config = ConfigDict(from_attributes=True, extra="forbid")

    status: str
    reason: str = ""


class LabelSetResponse(_RouteModel):
    id: str
    name: str
    label_config: dict[str, Any]
    builder_version: str
    label_schema: dict[str, Any]
    spec_hash: str
    source_snapshot_id: str | None = None
    created_at: str | None = None


class LabelSetVersionResponse(_RouteModel):
    id: str
    definition_id: str
    feature_set_version_id: str
    version_tag: str
    status: str
    row_count: int | None = None
    sample_count: int | None = None
    content_hash: str | None = None
    storage_uri: str | None = None
    materialized_at: str | None = None
    metadata: dict[str, Any] | None = None
    status_reason: str | None = None
    created_at: str | None = None


class LabelSetSourceResponse(_RouteModel):
    definition_id: str
    import_path: str
    version: str
    source_sha256: str | None = None
    source_text: str | None = None


class LabelVerifyColumnResponse(_RouteModel):
    differing_rows: int
    max_abs_diff: float | None = None


class LabelVerifyResponse(_RouteModel):
    match: bool
    columns: dict[str, LabelVerifyColumnResponse]


def _label_registry(request: Request) -> Any:
    return ensure_module(request.app.state.registry.label, "Label registry")


def _api_targets(current: str) -> list[str]:
    """Return the statuses the API can move a version in ``current`` to, sorted."""
    return sorted(to for frm, to in LABEL_TRANSITIONS if frm == current and to in _API_TARGETS)


@router.get("/", response_model=list[LabelSetResponse])
async def list_label_sets(request: Request, limit: PageBound = 50, offset: PageBound = 0) -> list[LabelSetDefinition]:
    """List label set definitions, newest first."""
    return cast("list[LabelSetDefinition]", await _label_registry(request).list_definitions(limit=limit, offset=offset))


@router.get("/versions/", response_model=list[LabelSetVersionResponse])
async def list_label_set_versions(
    request: Request,
    definition_id: UUID | None = None,
    feature_set_version_id: UUID | None = None,
    status: str | None = None,
    limit: PageBound = 50,
    offset: PageBound = 0,
) -> list[LabelSetVersion]:
    """List label set versions, newest first; archived versions only when ``status`` names ``ARCHIVED``."""
    return cast(
        "list[LabelSetVersion]",
        await _label_registry(request).list_versions(
            definition_id=str(definition_id) if definition_id is not None else None,
            feature_set_version_id=str(feature_set_version_id) if feature_set_version_id is not None else None,
            status=status,
            limit=limit,
            offset=offset,
        ),
    )


@router.get("/versions/{version_id}", response_model=LabelSetVersionResponse)
async def get_label_set_version(version_id: UUID, request: Request) -> LabelSetVersion:
    """Return one label set version."""
    try:
        return cast("LabelSetVersion", await _label_registry(request).resolve_version(str(version_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.patch("/versions/{version_id}/status", response_model=LabelSetVersionResponse)
async def update_label_set_version_status(
    version_id: UUID,
    schema: UpdateLabelSetVersionStatusSchema,
    request: Request,
) -> LabelSetVersion:
    """Mark a materialized version stale, or archive a version that is materialized, stale or failed.

    The other lifecycle transitions belong to the training pipeline and are refused with 409.
    Archiving is also refused while a model that is not retired lists the version.
    """
    registry = _label_registry(request)
    try:
        current = cast("LabelSetVersion", await registry.resolve_version(str(version_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    allowed = _api_targets(current.status)
    if schema.status not in allowed:
        raise ConflictError(
            f"Label set version '{version_id}' is '{current.status}', and the status patch cannot move it to "
            f"'{schema.status}'. From '{current.status}' the allowed targets are: {allowed}."
        )
    try:
        return cast("LabelSetVersion", await registry.update_status(str(version_id), schema.status))
    except (InvalidTransitionError, ValueError) as exc:
        raise_registry_error(exc)


@router.post("/versions/{version_id}/verify", response_model=LabelVerifyResponse)
async def verify_label_set_version(version_id: UUID, request: Request) -> dict[str, Any]:
    """Recompute a stored label version with the installed builder and compare it with the stored file.

    The response holds ``match`` and, per label column, the number of differing rows and the largest
    absolute difference (null for a class column). The call changes no status and writes one audit event.
    A version with no stored label file, and a replay that fails (for example, a builder that no longer
    imports), return 409 with the cause.
    """
    registry = _label_registry(request)
    try:
        await registry.resolve_version(str(version_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    try:
        return cast("dict[str, Any]", await registry.verify(str(version_id)))
    except ValueError as exc:
        # A "not found" inside verify() is not a missing version: the version resolved above.
        raise_registry_error(exc, not_found=False)


@router.get("/{definition_id}", response_model=LabelSetResponse)
async def get_label_set(definition_id: UUID, request: Request) -> LabelSetDefinition:
    """Return one label set definition."""
    try:
        return cast("LabelSetDefinition", await _label_registry(request).get_definition(str(definition_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.get("/{definition_id}/source", response_model=LabelSetSourceResponse)
async def get_label_set_source(definition_id: UUID, request: Request) -> LabelSetSourceResponse:
    """Return the builder import path and version of a definition, with its stored source text.

    A builder shipped with the platform has no stored source, so its ``source_sha256`` and
    ``source_text`` are null.
    """
    registry = _label_registry(request)
    try:
        definition = cast("LabelSetDefinition", await registry.get_definition(str(definition_id)))
        snapshot = cast("SourceSnapshot | None", await registry.get_source(str(definition_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    return LabelSetSourceResponse(
        definition_id=definition.id,
        import_path=definition.label_config["builder"],
        version=definition.builder_version,
        source_sha256=snapshot.source_sha256 if snapshot is not None else None,
        source_text=snapshot.source_text if snapshot is not None else None,
    )
