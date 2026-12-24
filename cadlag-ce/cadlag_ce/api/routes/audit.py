# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Audit log API routes."""

from __future__ import annotations

from typing import Any, cast
from uuid import UUID

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from cadlag_ce.api.routes import AuditPageBound, raise_registry_error

router = APIRouter(tags=["Audit"])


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
    since: str | None = None,
    limit: AuditPageBound = 100,
) -> list[Any]:
    return cast(
        "list[Any]",
        await _audit_log(request).query(
            entity_type=entity_type,
            entity_id=entity_id,
            action=action,
            since=since,
            limit=limit,
        ),
    )


@router.get("/{event_id}", response_model=AuditEventResponse)
async def get_audit_event(event_id: str, request: Request) -> Any:
    try:
        return await _audit_log(request).get_by_id(UUID(event_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
