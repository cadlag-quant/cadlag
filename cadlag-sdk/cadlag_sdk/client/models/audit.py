# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Audit route response models."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import SDKModel


class AuditEventResponse(SDKModel):
    id: Any | None = None
    entity_type: str
    entity_id: str
    action: str
    actor: str
    old_value: dict[str, Any] | None = None
    new_value: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    created_at: Any | None = None


__all__ = ["AuditEventResponse"]
