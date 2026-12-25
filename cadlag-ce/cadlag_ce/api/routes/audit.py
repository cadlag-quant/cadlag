# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Audit log API routes."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, cast
from uuid import UUID  # noqa: TC003 - resolved at runtime

from fastapi import APIRouter, Request
from pydantic import BaseModel, BeforeValidator, ConfigDict

from cadlag_ce.api.routes import AuditPageBound, raise_registry_error
from cadlag_ce.data.ohlcv_manifest import as_utc

router = APIRouter(tags=["Audit"])


def _iso_datetime(value: str) -> datetime:
    # Pydantic alone reads a basic ISO date such as 20260101 as a Unix time.
    try:
        return as_utc(datetime.fromisoformat(value))
    except OverflowError as exc:
        raise ValueError("the UTC time is outside the years 1 to 9999") from exc


_Since = Annotated[datetime, BeforeValidator(_iso_datetime)]


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class AuditEventResponse(_RouteModel):
    id: Any | None = None
    entity_type: str
    entity_id: str
    action: str
    actor: str
    old_value: dict[str, Any] | None = None
    new_value: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    created_at: Any | None = None


def _audit_log(request: Request) -> Any:
    return request.app.state.registry.audit


@router.get("", response_model=list[AuditEventResponse])
async def query_audit_events(
    request: Request,
    entity_type: str | None = None,
    entity_id: str | None = None,
    action: str | None = None,
    since: _Since | None = None,
    limit: AuditPageBound = 100,
) -> list[Any]:
    return cast(
        "list[Any]",
        await _audit_log(request).query(
            entity_type=entity_type,
            entity_id=entity_id,
            action=action,
            since=since.isoformat() if since is not None else None,
            limit=limit,
        ),
    )


@router.get("/{event_id}", response_model=AuditEventResponse)
async def get_audit_event(event_id: UUID, request: Request) -> Any:
    try:
        return await _audit_log(request).get_by_id(event_id)
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
