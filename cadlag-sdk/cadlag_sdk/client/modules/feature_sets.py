# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Feature set route SDK client."""

from __future__ import annotations

import builtins
from typing import Any, TypeAlias

from cadlag_sdk.client.models.feature_sets import FeatureSetResponse, FeatureSetVersionResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/feature-sets"
FeatureSetResponses: TypeAlias = builtins.list[FeatureSetResponse]
FeatureSetVersionResponses: TypeAlias = builtins.list[FeatureSetVersionResponse]


class FeatureSetsClient(_SyncModuleClient):
    def register(self, **payload: Any) -> FeatureSetResponse:
        return self._model("POST", f"{_BASE}/", FeatureSetResponse, json=payload)

    def list(self, limit: int = 50, offset: int = 0) -> FeatureSetResponses:
        return self._model_list("GET", f"{_BASE}/", FeatureSetResponse, params={"limit": limit, "offset": offset})

    def get(self, definition_id: str) -> FeatureSetResponse:
        return self._model("GET", f"{_BASE}/{definition_id}", FeatureSetResponse)

    def create_version(self, definition_id: str, **payload: Any) -> FeatureSetVersionResponse:
        return self._model("POST", f"{_BASE}/{definition_id}/versions", FeatureSetVersionResponse, json=payload)

    def list_versions(self, definition_id: str | None = None, status: str | None = None) -> FeatureSetVersionResponses:
        return self._model_list(
            "GET",
            f"{_BASE}/versions/",
            FeatureSetVersionResponse,
            params=_params(definition_id=definition_id, status=status),
        )

    def resolve_version(self, version_id: str) -> FeatureSetVersionResponse:
        return self._model("GET", f"{_BASE}/versions/{version_id}", FeatureSetVersionResponse)

    def update_version_status(self, version_id: str, status: str, reason: str = "") -> FeatureSetVersionResponse:
        return self._model(
            "PATCH",
            f"{_BASE}/versions/{version_id}/status",
            FeatureSetVersionResponse,
            json={"status": status, "reason": reason},
        )


class AsyncFeatureSetsClient(_AsyncModuleClient):
    async def register(self, **payload: Any) -> FeatureSetResponse:
        return await self._model("POST", f"{_BASE}/", FeatureSetResponse, json=payload)

    async def list(self, limit: int = 50, offset: int = 0) -> FeatureSetResponses:
        return await self._model_list("GET", f"{_BASE}/", FeatureSetResponse, params={"limit": limit, "offset": offset})

    async def get(self, definition_id: str) -> FeatureSetResponse:
        return await self._model("GET", f"{_BASE}/{definition_id}", FeatureSetResponse)

    async def create_version(self, definition_id: str, **payload: Any) -> FeatureSetVersionResponse:
        return await self._model("POST", f"{_BASE}/{definition_id}/versions", FeatureSetVersionResponse, json=payload)

    async def list_versions(
        self, definition_id: str | None = None, status: str | None = None
    ) -> FeatureSetVersionResponses:
        return await self._model_list(
            "GET",
            f"{_BASE}/versions/",
            FeatureSetVersionResponse,
            params=_params(definition_id=definition_id, status=status),
        )

    async def resolve_version(self, version_id: str) -> FeatureSetVersionResponse:
        return await self._model("GET", f"{_BASE}/versions/{version_id}", FeatureSetVersionResponse)

    async def update_version_status(self, version_id: str, status: str, reason: str = "") -> FeatureSetVersionResponse:
        return await self._model(
            "PATCH",
            f"{_BASE}/versions/{version_id}/status",
            FeatureSetVersionResponse,
            json={"status": status, "reason": reason},
        )


__all__ = ["AsyncFeatureSetsClient", "FeatureSetsClient"]
