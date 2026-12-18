# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Backtest route SDK client."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models.backtest import (
    BacktestComparisonResponse,
    BacktestResultResponse,
    SweepHistoryResponse,
    SweepResultResponse,
    SweepSummaryResponse,
)
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/backtest"


class BacktestClient(_SyncModuleClient):
    def run(self, **payload: Any) -> BacktestResultResponse | SweepResultResponse:
        data = self._json("POST", f"{_BASE}/run", json=payload)
        if isinstance(data, dict) and data.get("mode") == "sweep":
            return SweepResultResponse.model_validate(data)
        return BacktestResultResponse.model_validate(data)

    def list_results(
        self, strategy_version_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[BacktestResultResponse]:
        return self._model_list(
            "GET",
            f"{_BASE}/results",
            BacktestResultResponse,
            params=_params(strategy_version_id=strategy_version_id, limit=limit, offset=offset),
        )

    def get_result(self, run_id: str) -> BacktestResultResponse:
        return self._model("GET", f"{_BASE}/results/{run_id}", BacktestResultResponse)

    def delete_result(self, run_id: str) -> None:
        self._empty("DELETE", f"{_BASE}/results/{run_id}")

    def list_sweeps(
        self, strategy_version_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[SweepHistoryResponse]:
        return self._model_list(
            "GET",
            f"{_BASE}/sweeps",
            SweepHistoryResponse,
            params=_params(strategy_version_id=strategy_version_id, limit=limit, offset=offset),
        )

    def get_sweep_summary(self, parent_run_id: str) -> SweepSummaryResponse:
        return self._model("GET", f"{_BASE}/sweeps/{parent_run_id}", SweepSummaryResponse)

    def get_sweep_results(self, parent_run_id: str, include_artifacts: bool = False) -> SweepResultResponse:
        return self._model(
            "GET",
            f"{_BASE}/sweeps/{parent_run_id}/results",
            SweepResultResponse,
            params={"include_artifacts": include_artifacts},
        )

    def delete_sweep(self, parent_run_id: str) -> None:
        self._empty("DELETE", f"{_BASE}/sweeps/{parent_run_id}")

    def compare(self, run_ids: list[str]) -> BacktestComparisonResponse:
        return self._model("POST", f"{_BASE}/compare", BacktestComparisonResponse, json={"run_ids": run_ids})


class AsyncBacktestClient(_AsyncModuleClient):
    async def run(self, **payload: Any) -> BacktestResultResponse | SweepResultResponse:
        data = await self._json("POST", f"{_BASE}/run", json=payload)
        if isinstance(data, dict) and data.get("mode") == "sweep":
            return SweepResultResponse.model_validate(data)
        return BacktestResultResponse.model_validate(data)

    async def list_results(
        self, strategy_version_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[BacktestResultResponse]:
        return await self._model_list(
            "GET",
            f"{_BASE}/results",
            BacktestResultResponse,
            params=_params(strategy_version_id=strategy_version_id, limit=limit, offset=offset),
        )

    async def get_result(self, run_id: str) -> BacktestResultResponse:
        return await self._model("GET", f"{_BASE}/results/{run_id}", BacktestResultResponse)

    async def delete_result(self, run_id: str) -> None:
        await self._empty("DELETE", f"{_BASE}/results/{run_id}")

    async def list_sweeps(
        self, strategy_version_id: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[SweepHistoryResponse]:
        return await self._model_list(
            "GET",
            f"{_BASE}/sweeps",
            SweepHistoryResponse,
            params=_params(strategy_version_id=strategy_version_id, limit=limit, offset=offset),
        )

    async def get_sweep_summary(self, parent_run_id: str) -> SweepSummaryResponse:
        return await self._model("GET", f"{_BASE}/sweeps/{parent_run_id}", SweepSummaryResponse)

    async def get_sweep_results(self, parent_run_id: str, include_artifacts: bool = False) -> SweepResultResponse:
        return await self._model(
            "GET",
            f"{_BASE}/sweeps/{parent_run_id}/results",
            SweepResultResponse,
            params={"include_artifacts": include_artifacts},
        )

    async def delete_sweep(self, parent_run_id: str) -> None:
        await self._empty("DELETE", f"{_BASE}/sweeps/{parent_run_id}")

    async def compare(self, run_ids: list[str]) -> BacktestComparisonResponse:
        return await self._model("POST", f"{_BASE}/compare", BacktestComparisonResponse, json={"run_ids": run_ids})


__all__ = ["AsyncBacktestClient", "BacktestClient"]
