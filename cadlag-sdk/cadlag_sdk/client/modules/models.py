# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Model registry route SDK client."""

from __future__ import annotations

import builtins
from typing import Any, TypeAlias

from cadlag_sdk.client.models.models import (
    FeatureComparisonResponse,
    ModelArtifactResponse,
    ModelConfigResponse,
    ModelSignatureResponse,
)
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/models"
ModelArtifactResponses: TypeAlias = builtins.list[ModelArtifactResponse]


class ModelsClient(_SyncModuleClient):
    def register(self, **payload: Any) -> ModelArtifactResponse:
        return self._model("POST", f"{_BASE}/", ModelArtifactResponse, json=payload)

    def get(self, model_id: str) -> ModelArtifactResponse:
        return self._model("GET", f"{_BASE}/{model_id}", ModelArtifactResponse)

    def list(
        self, status: str | None = None, framework: str | None = None, limit: int = 50, offset: int = 0
    ) -> ModelArtifactResponses:
        return self._model_list(
            "GET",
            f"{_BASE}/",
            ModelArtifactResponse,
            params=_params(status=status, framework=framework, limit=limit, offset=offset),
        )

    def update_status(self, model_id: str, status: str, reason: str = "") -> ModelArtifactResponse:
        return self._model(
            "PATCH", f"{_BASE}/{model_id}/status", ModelArtifactResponse, json={"status": status, "reason": reason}
        )

    def get_config(self, model_id: str) -> ModelConfigResponse:
        return self._model("GET", f"{_BASE}/{model_id}/config", ModelConfigResponse)

    def get_signature(self, model_id: str) -> ModelSignatureResponse:
        return self._model("GET", f"{_BASE}/{model_id}/signature", ModelSignatureResponse)

    def compare_features(self, model_id_a: str, model_id_b: str) -> FeatureComparisonResponse:
        return self._model(
            "POST",
            f"{_BASE}/compare-features",
            FeatureComparisonResponse,
            json={"model_id_a": model_id_a, "model_id_b": model_id_b},
        )

    def list_orphaned(self) -> ModelArtifactResponses:
        return self._model_list("GET", f"{_BASE}/orphaned", ModelArtifactResponse)


class AsyncModelsClient(_AsyncModuleClient):
    async def register(self, **payload: Any) -> ModelArtifactResponse:
        return await self._model("POST", f"{_BASE}/", ModelArtifactResponse, json=payload)

    async def get(self, model_id: str) -> ModelArtifactResponse:
        return await self._model("GET", f"{_BASE}/{model_id}", ModelArtifactResponse)

    async def list(
        self, status: str | None = None, framework: str | None = None, limit: int = 50, offset: int = 0
    ) -> ModelArtifactResponses:
        return await self._model_list(
            "GET",
            f"{_BASE}/",
            ModelArtifactResponse,
            params=_params(status=status, framework=framework, limit=limit, offset=offset),
        )

    async def update_status(self, model_id: str, status: str, reason: str = "") -> ModelArtifactResponse:
        return await self._model(
            "PATCH", f"{_BASE}/{model_id}/status", ModelArtifactResponse, json={"status": status, "reason": reason}
        )

    async def get_config(self, model_id: str) -> ModelConfigResponse:
        return await self._model("GET", f"{_BASE}/{model_id}/config", ModelConfigResponse)

    async def get_signature(self, model_id: str) -> ModelSignatureResponse:
        return await self._model("GET", f"{_BASE}/{model_id}/signature", ModelSignatureResponse)

    async def compare_features(self, model_id_a: str, model_id_b: str) -> FeatureComparisonResponse:
        return await self._model(
            "POST",
            f"{_BASE}/compare-features",
            FeatureComparisonResponse,
            json={"model_id_a": model_id_a, "model_id_b": model_id_b},
        )

    async def list_orphaned(self) -> ModelArtifactResponses:
        return await self._model_list("GET", f"{_BASE}/orphaned", ModelArtifactResponse)


__all__ = ["AsyncModelsClient", "ModelsClient"]
