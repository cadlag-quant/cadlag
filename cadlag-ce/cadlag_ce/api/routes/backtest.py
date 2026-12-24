# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Backtest execution API routes."""

from __future__ import annotations

from typing import Any, Literal, cast
from uuid import UUID

from fastapi import APIRouter, Request, Response, status
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from cadlag_ce.api.routes import PageBound, RequestBody, raise_registry_error
from cadlag_ce.core.domain import BacktestResult, ExecutionConfig, FillSimConfig, VersionBindings
from cadlag_ce.core.exceptions import ConflictError, ResourceNotFoundError

router = APIRouter(tags=["Backtesting"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class BacktestRequestSchema(RequestBody):
    mode: Literal["simulation", "research", "sweep", "backtrader"] = "simulation"
    promotion_grade: bool = False
    use_ml: bool = True
    use_fill_simulator: bool = True
    use_platform_portfolio: bool = False
    strategy_version_id: UUID | None = None
    strategy_name: str | None = None
    model_version_ids: list[str] = Field(default_factory=list)
    model_version_id: UUID | None = None
    symbol: str = "EURUSD"
    interval: str = "D1"
    start_date: Any | None = None
    end_date: Any | None = None
    dataset_version_id: UUID | None = None
    feature_set_version_id: UUID | None = None
    initial_cash: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    optimizer_class: str | None = None
    parameter_search_space: dict[str, Any] | None = None
    risk_profile_id: UUID | None = None
    fill_sim_config: FillSimConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _reject_internal_identity(cls, value: Any) -> Any:
        if isinstance(value, dict) and ({"run_id", "sweep_parent_run_id"} & set(value)):
            raise ValueError("run_id and sweep_parent_run_id are server-assigned and are not accepted")
        return value

    def to_config(self) -> ExecutionConfig:
        try:
            return ExecutionConfig(**self.model_dump())
        except ValidationError as exc:
            raise RequestValidationError([{**error, "loc": ("body", *error["loc"])} for error in exc.errors()]) from exc


class CompareSchema(RequestBody):
    run_ids: list[UUID]


class BacktestResultResponse(_RouteModel):
    run_id: UUID | None = None
    mode: str
    promotion_grade: bool
    total_pnl: float
    sharpe_ratio: float
    max_drawdown: float
    profit_factor: float | None = None
    win_rate: float
    total_trades: int
    initial_cash: float
    symbol: str
    interval: str
    start_date: Any
    end_date: Any
    use_platform_portfolio: bool
    bindings: VersionBindings
    source_providers: list[str] = Field(default_factory=list)
    orders: list[dict[str, Any]] | None = None
    fills: list[dict[str, Any]] | None = None
    equity_curve: list[dict[str, Any]] | None = None
    artifact_uri: str | None = None
    artifact_manifest: dict[str, Any] | None = None
    sweep_metadata: dict[str, Any] | None = None
    run_settings: dict[str, Any] | None = None
    created_at: Any
    duration_seconds: float


class SweepResultResponse(_RouteModel):
    mode: str = "sweep"
    parent_run_id: UUID
    results: list[BacktestResultResponse]
    best_result: BacktestResultResponse
    total_combinations: int


class SweepHistoryResponse(_RouteModel):
    parent_run_id: UUID
    strategy_version_id: UUID | None = None
    symbol: str
    interval: str
    start_date: Any
    end_date: Any
    total_combinations: int
    optimizer_target: str | None = None
    created_at: Any


class SweepSummaryResponse(SweepHistoryResponse):
    best_run_id: UUID
    best_metrics: dict[str, Any]


class ComparisonResponse(_RouteModel):
    run_ids: list[UUID]
    metrics: dict[str, dict[str, float | int | None]]
    best_run_id: UUID | None = None


def _execution_router(request: Request) -> Any:
    return request.app.state.execution_router


def _backtest_repo(request: Request) -> Any:
    return request.app.state.backtest_result_repository


@router.post("/run", response_model=BacktestResultResponse | SweepResultResponse)
async def run_backtest(schema: BacktestRequestSchema, request: Request) -> BacktestResultResponse | SweepResultResponse:
    result = await _execution_router(request).run_backtest(schema.to_config())
    if isinstance(result, list):
        return await _sweep_response(result, request)
    return await _result_response(result, request)


@router.get("/results", response_model=list[BacktestResultResponse])
async def list_results(
    request: Request,
    strategy_version_id: UUID | None = None,
    limit: PageBound = 100,
    offset: PageBound = 0,
) -> list[BacktestResultResponse]:
    results = await _backtest_repo(request).list_results(strategy_version_id, limit=limit, offset=offset)
    return [await _result_response(result, request) for result in results]


@router.get("/results/{run_id}", response_model=BacktestResultResponse)
async def get_result(run_id: UUID, request: Request) -> BacktestResultResponse:
    result = await _backtest_repo(request).get_by_run_id(run_id)
    if result is None:
        raise ResourceNotFoundError(f"Backtest result '{run_id}' not found")
    return await _result_response(result, request)


@router.delete("/results/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_result(run_id: UUID, request: Request) -> Response:
    try:
        await _backtest_repo(request).delete_result(run_id)
    except ValueError as exc:
        raise_registry_error(exc)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/sweeps", response_model=list[SweepHistoryResponse])
async def list_sweeps(
    request: Request,
    strategy_version_id: UUID | None = None,
    limit: PageBound = 100,
    offset: PageBound = 0,
) -> list[dict[str, Any]]:
    return cast(
        "list[dict[str, Any]]",
        await _backtest_repo(request).list_sweeps(strategy_version_id, limit=limit, offset=offset),
    )


@router.get("/sweeps/{parent_run_id}", response_model=SweepSummaryResponse)
async def get_sweep_summary(parent_run_id: UUID, request: Request) -> dict[str, Any]:
    summary = await _backtest_repo(request).sweep_summary(parent_run_id)
    if summary is None:
        raise ResourceNotFoundError(f"Sweep parent '{parent_run_id}' not found")
    return cast("dict[str, Any]", summary)


@router.get("/sweeps/{parent_run_id}/results", response_model=SweepResultResponse)
async def get_sweep_results(
    parent_run_id: UUID,
    request: Request,
    include_artifacts: bool = False,
) -> SweepResultResponse:
    results = await _backtest_repo(request).list_sweep_results(parent_run_id, include_artifacts=include_artifacts)
    if not results:
        raise ResourceNotFoundError(f"Sweep parent '{parent_run_id}' not found")
    return await _sweep_response(results, request, parent_run_id=parent_run_id)


@router.delete("/sweeps/{parent_run_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_sweep(parent_run_id: UUID, request: Request) -> Response:
    try:
        await _backtest_repo(request).delete_sweep(parent_run_id)
    except ValueError as exc:
        raise_registry_error(exc)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post("/compare", response_model=ComparisonResponse)
async def compare_results(schema: CompareSchema, request: Request) -> ComparisonResponse:
    metrics: dict[str, dict[str, float | int | None]] = {}
    best_run_id: UUID | None = None
    best_sharpe: float | None = None
    for run_id in schema.run_ids:
        result = await _backtest_repo(request).get_by_run_id(run_id)
        if result is None:
            raise ResourceNotFoundError(f"Backtest result '{run_id}' not found")
        metrics[str(run_id)] = {
            "total_pnl": result.total_pnl,
            "sharpe_ratio": result.sharpe_ratio,
            "max_drawdown": result.max_drawdown,
            "profit_factor": result.profit_factor,
            "win_rate": result.win_rate,
            "total_trades": result.total_trades,
        }
        if best_sharpe is None or result.sharpe_ratio > best_sharpe:
            best_sharpe = result.sharpe_ratio
            best_run_id = run_id
    return ComparisonResponse(run_ids=schema.run_ids, metrics=metrics, best_run_id=best_run_id)


async def _result_response(result: BacktestResult, request: Request) -> BacktestResultResponse:
    source_providers = await _source_providers(result, request)
    payload = result.model_dump(mode="python")
    payload["source_providers"] = source_providers
    payload["orders"] = _dump_model_list(result.orders)
    payload["fills"] = _dump_model_list(result.fills)
    payload["equity_curve"] = _dump_model_list(result.equity_curve)
    return BacktestResultResponse.model_validate(payload)


async def _sweep_response(
    results: list[BacktestResult],
    request: Request,
    parent_run_id: UUID | None = None,
) -> SweepResultResponse:
    if not results:
        raise ConflictError("Sweep response requires at least one result")
    responses = [await _result_response(result, request) for result in results]
    resolved_parent = parent_run_id or _parent_run_id(results[0])
    if resolved_parent is None:
        raise ConflictError("Sweep result is missing parent_run_id metadata")
    return SweepResultResponse(
        parent_run_id=resolved_parent,
        results=responses,
        best_result=responses[0],
        total_combinations=len(responses),
    )


async def _source_providers(result: BacktestResult, request: Request) -> list[str]:
    dataset_version_id = result.bindings.dataset_version_id
    dataset_registry = getattr(request.app.state.registry, "dataset", None)
    if dataset_version_id is None or dataset_registry is None:
        return []
    try:
        version = await dataset_registry.resolve_version(str(dataset_version_id))
    except ValueError:
        return []
    return list(version.source_providers)


def _parent_run_id(result: BacktestResult) -> UUID | None:
    metadata = result.sweep_metadata or {}
    value = metadata.get("parent_run_id")
    if value is None:
        return None
    return value if isinstance(value, UUID) else UUID(str(value))


def _dump_model_list(values: list[Any] | None) -> list[dict[str, Any]] | None:
    if values is None:
        return None
    dumped: list[dict[str, Any]] = []
    for value in values:
        if hasattr(value, "model_dump"):
            dumped.append(value.model_dump(mode="python"))
        elif isinstance(value, dict):
            dumped.append(value)
    return dumped
