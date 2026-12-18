# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Dataset route SDK client."""

from __future__ import annotations

import builtins
from typing import Any, TypeAlias

from cadlag_sdk.client.models.datasets import DatasetResponse, DatasetVersionResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/datasets"
DatasetResponses: TypeAlias = builtins.list[DatasetResponse]
DatasetVersionResponses: TypeAlias = builtins.list[DatasetVersionResponse]


class DatasetsClient(_SyncModuleClient):
    def register(self, **payload: Any) -> DatasetResponse:
        return self._model("POST", f"{_BASE}/", DatasetResponse, json=payload)

    def list(
        self, symbol: str | None = None, data_type: str | None = None, limit: int = 50, offset: int = 0
    ) -> DatasetResponses:
        return self._model_list(
            "GET",
            f"{_BASE}/",
            DatasetResponse,
            params=_params(symbol=symbol, data_type=data_type, limit=limit, offset=offset),
        )

    def get(self, dataset_id: str) -> DatasetResponse:
        return self._model("GET", f"{_BASE}/{dataset_id}", DatasetResponse)

    def freeze(self, dataset_id: str, **payload: Any) -> DatasetVersionResponse:
        return self._model("POST", f"{_BASE}/{dataset_id}/freeze", DatasetVersionResponse, json=payload)

    def list_versions(self, dataset_id: str, status: str | None = None) -> DatasetVersionResponses:
        return self._model_list(
            "GET", f"{_BASE}/{dataset_id}/versions", DatasetVersionResponse, params=_params(status=status)
        )

    def resolve_version(self, version_id: str) -> DatasetVersionResponse:
        return self._model("GET", f"{_BASE}/versions/{version_id}", DatasetVersionResponse)

    def update_version_status(self, version_id: str, status: str, reason: str = "") -> DatasetVersionResponse:
        return self._model(
            "PATCH",
            f"{_BASE}/versions/{version_id}/status",
            DatasetVersionResponse,
            json={"status": status, "reason": reason},
        )


class AsyncDatasetsClient(_AsyncModuleClient):
    async def register(self, **payload: Any) -> DatasetResponse:
        return await self._model("POST", f"{_BASE}/", DatasetResponse, json=payload)

    async def list(
        self, symbol: str | None = None, data_type: str | None = None, limit: int = 50, offset: int = 0
    ) -> DatasetResponses:
        return await self._model_list(
            "GET",
            f"{_BASE}/",
            DatasetResponse,
            params=_params(symbol=symbol, data_type=data_type, limit=limit, offset=offset),
        )

    async def get(self, dataset_id: str) -> DatasetResponse:
        return await self._model("GET", f"{_BASE}/{dataset_id}", DatasetResponse)

    async def freeze(self, dataset_id: str, **payload: Any) -> DatasetVersionResponse:
        return await self._model("POST", f"{_BASE}/{dataset_id}/freeze", DatasetVersionResponse, json=payload)

    async def list_versions(self, dataset_id: str, status: str | None = None) -> DatasetVersionResponses:
        return await self._model_list(
            "GET", f"{_BASE}/{dataset_id}/versions", DatasetVersionResponse, params=_params(status=status)
        )

    async def resolve_version(self, version_id: str) -> DatasetVersionResponse:
        return await self._model("GET", f"{_BASE}/versions/{version_id}", DatasetVersionResponse)

    async def update_version_status(self, version_id: str, status: str, reason: str = "") -> DatasetVersionResponse:
        return await self._model(
            "PATCH",
            f"{_BASE}/versions/{version_id}/status",
            DatasetVersionResponse,
            json={"status": status, "reason": reason},
        )


__all__ = ["AsyncDatasetsClient", "DatasetsClient"]
