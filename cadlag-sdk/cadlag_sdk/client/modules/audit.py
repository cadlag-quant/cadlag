# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Audit route SDK client."""

from __future__ import annotations

from cadlag_sdk.client.models.audit import AuditEventResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/audit"


class AuditClient(_SyncModuleClient):
    def query(
        self,
        entity_type: str | None = None,
        entity_id: str | None = None,
        action: str | None = None,
        since: str | None = None,
        limit: int = 100,
    ) -> list[AuditEventResponse]:
        return self._model_list(
            "GET",
            _BASE,
            AuditEventResponse,
            params=_params(entity_type=entity_type, entity_id=entity_id, action=action, since=since, limit=limit),
        )

    def get(self, event_id: str) -> AuditEventResponse:
        return self._model("GET", f"{_BASE}/{event_id}", AuditEventResponse)


class AsyncAuditClient(_AsyncModuleClient):
    async def query(
        self,
        entity_type: str | None = None,
        entity_id: str | None = None,
        action: str | None = None,
        since: str | None = None,
        limit: int = 100,
    ) -> list[AuditEventResponse]:
        return await self._model_list(
            "GET",
            _BASE,
            AuditEventResponse,
            params=_params(entity_type=entity_type, entity_id=entity_id, action=action, since=since, limit=limit),
        )

    async def get(self, event_id: str) -> AuditEventResponse:
        return await self._model("GET", f"{_BASE}/{event_id}", AuditEventResponse)


__all__ = ["AsyncAuditClient", "AuditClient"]
