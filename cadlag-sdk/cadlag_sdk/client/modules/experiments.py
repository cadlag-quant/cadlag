# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Experiment route SDK client."""

from __future__ import annotations

import builtins
from typing import Any, TypeAlias

from cadlag_sdk.client.models.experiments import ExperimentComparisonResponse, ExperimentResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/experiments"
ExperimentResponses: TypeAlias = builtins.list[ExperimentResponse]
ExperimentIds: TypeAlias = builtins.list[str]


class ExperimentsClient(_SyncModuleClient):
    def create(self, **payload: Any) -> ExperimentResponse:
        return self._model("POST", _BASE, ExperimentResponse, json=payload)

    def list(
        self, status: str | None = None, model_version: str | None = None, limit: int = 50, offset: int = 0
    ) -> ExperimentResponses:
        return self._model_list(
            "GET",
            _BASE,
            ExperimentResponse,
            params=_params(status=status, model_version=model_version, limit=limit, offset=offset),
        )

    def get(self, experiment_id: str) -> ExperimentResponse:
        return self._model("GET", f"{_BASE}/{experiment_id}", ExperimentResponse)

    def log_metric(self, experiment_id: str, epoch: int, metric_name: str, metric_value: float) -> None:
        self._empty(
            "POST",
            f"{_BASE}/{experiment_id}/metrics",
            json={"epoch": epoch, "metric_name": metric_name, "metric_value": metric_value},
        )

    def compare(self, experiment_ids: ExperimentIds) -> ExperimentComparisonResponse:
        return self._model(
            "GET", f"{_BASE}/compare", ExperimentComparisonResponse, params={"experiment_ids": experiment_ids}
        )


class AsyncExperimentsClient(_AsyncModuleClient):
    async def create(self, **payload: Any) -> ExperimentResponse:
        return await self._model("POST", _BASE, ExperimentResponse, json=payload)

    async def list(
        self, status: str | None = None, model_version: str | None = None, limit: int = 50, offset: int = 0
    ) -> ExperimentResponses:
        return await self._model_list(
            "GET",
            _BASE,
            ExperimentResponse,
            params=_params(status=status, model_version=model_version, limit=limit, offset=offset),
        )

    async def get(self, experiment_id: str) -> ExperimentResponse:
        return await self._model("GET", f"{_BASE}/{experiment_id}", ExperimentResponse)

    async def log_metric(self, experiment_id: str, epoch: int, metric_name: str, metric_value: float) -> None:
        await self._empty(
            "POST",
            f"{_BASE}/{experiment_id}/metrics",
            json={"epoch": epoch, "metric_name": metric_name, "metric_value": metric_value},
        )

    async def compare(self, experiment_ids: ExperimentIds) -> ExperimentComparisonResponse:
        return await self._model(
            "GET", f"{_BASE}/compare", ExperimentComparisonResponse, params={"experiment_ids": experiment_ids}
        )


__all__ = ["AsyncExperimentsClient", "ExperimentsClient"]
