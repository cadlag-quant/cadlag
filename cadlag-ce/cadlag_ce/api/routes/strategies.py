# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Strategy registry API routes."""

from __future__ import annotations

from typing import Any, cast
from uuid import UUID  # noqa: TC003 - resolved at runtime

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, Field

from cadlag_ce.api.routes import Int32, PageBound, RequestBody, raise_registry_error
from cadlag_ce.core.domain import DataSourceRequirement, VersionBindings
from cadlag_ce.core.exceptions import ConflictError, ResourceNotFoundError
from cadlag_ce.registry.strategy_registry import (
    InvalidTransitionError,
    PromotionRefusedError,
    RegisterStrategyRequest,
    StrategyFilters,
    StrategyVersion,
)

router = APIRouter(tags=["Strategies"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class DataSourceRequirementInput(DataSourceRequirement):
    model_config = ConfigDict(extra="forbid")


class RegisterStrategySchema(RequestBody):
    strategy_name: str
    version_tag: str
    model_versions: list[str] = Field(default_factory=list)
    symbol: str
    timeframes: list[Int32]
    risk_profile_id: UUID | None = None
    data_source_requirements: list[DataSourceRequirementInput] | None = None
    selected_params: dict[str, Any] | None = None
    allocation: dict[str, Any] | None = None
    initial_cash: float = Field(default=5000.0, gt=0, allow_inf_nan=False, strict=True)
    expected_output_schema: dict[str, Any] | None = None
    adapter_class: str = "ThresholdStrategyAdapter"
    metadata: dict[str, Any] | None = None

    def to_request(self) -> RegisterStrategyRequest:
        payload = self.model_dump()
        if self.risk_profile_id is not None:
            payload["risk_profile_id"] = str(self.risk_profile_id)
        return RegisterStrategyRequest(**payload)


class UpdateStatusSchema(RequestBody):
    status: str
    reason: str = ""
    validated_bindings_id: UUID | None = None


class UpdateAllocationSchema(RequestBody):
    allocation: dict[str, Any]


class UpdateParamsSchema(RequestBody):
    # The field is required and nullable, and unknown fields are refused, so a body that still
    # sends the old ``params`` field is a 422 instead of a silent reset of the parameters to {}.

    selected_params: dict[str, Any] | None


class StrategyVersionResponse(_RouteModel):
    id: str
    strategy_name: str
    version_tag: str
    model_versions: list[str]
    status: str
    symbol: str
    timeframes: list[int]
    data_source_requirements: list[dict[str, Any]]
    adapter_class: str
    initial_cash: float
    risk_profile_id: str | None = None
    selected_params: dict[str, Any] | None = None
    allocation: dict[str, Any] | None = None
    expected_output_schema: dict[str, Any] | None = None
    validated_bindings_id: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: str | None = None
    updated_at: str | None = None
    params_revision: int = 0
    parameter_status: str = "not_validated"
    warnings: list[str] = Field(default_factory=list)


_WARNED_STATUSES = frozenset({"VALIDATED", "PAPER_TRADING", "LIVE"})


def _params_update_response(strategy: StrategyVersion) -> StrategyVersionResponse:

    response = StrategyVersionResponse.model_validate(strategy)
    if strategy.status in _WARNED_STATUSES and strategy.parameter_status == "differs_from_validated":
        response.warnings.append(
            f"selected_params differ from validated run {strategy.validated_bindings_id}; "
            f"a paper or live start that trades them must name params_revision {strategy.params_revision}"
        )
    return response


class VersionBindingsResponse(_RouteModel):
    strategy_version_id: str | None = None
    model_version_ids: list[str]
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    risk_profile_id: str | None = None
    backtest_run_id: str


def _strategy_registry(request: Request) -> Any:
    return request.app.state.registry.strategy


@router.post("/", response_model=StrategyVersionResponse, status_code=status.HTTP_201_CREATED)
async def register_strategy(schema: RegisterStrategySchema, request: Request) -> StrategyVersion:
    try:
        return cast("StrategyVersion", await _strategy_registry(request).register(schema.to_request()))
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("/", response_model=list[StrategyVersionResponse])
async def list_strategies(
    request: Request,
    status: str | None = None,
    strategy_name: str | None = None,
    symbol: str | None = None,
    limit: PageBound = 50,
    offset: PageBound = 0,
) -> list[StrategyVersion]:
    filters = StrategyFilters(status=status, strategy_name=strategy_name, symbol=symbol)
    return cast("list[StrategyVersion]", await _strategy_registry(request).list(filters, limit=limit, offset=offset))


@router.get("/{strategy_id}", response_model=StrategyVersionResponse)
async def get_strategy(strategy_id: UUID, request: Request) -> StrategyVersion:
    try:
        return cast("StrategyVersion", await _strategy_registry(request).get(str(strategy_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.patch("/{strategy_id}/status", response_model=StrategyVersionResponse)
async def update_strategy_status(strategy_id: UUID, schema: UpdateStatusSchema, request: Request) -> StrategyVersion:
    try:
        return cast(
            "StrategyVersion",
            await _strategy_registry(request).update_status(
                str(strategy_id),
                schema.status,
                reason=schema.reason,
                validated_bindings_id=str(schema.validated_bindings_id)
                if schema.validated_bindings_id is not None
                else None,
            ),
        )
    except PromotionRefusedError as exc:
        # Its text quotes recorded values, which could read as a missing record.
        raise ConflictError(str(exc)) from exc
    except (InvalidTransitionError, ValueError) as exc:
        raise_registry_error(exc)


@router.put("/{strategy_id}/allocation", response_model=StrategyVersionResponse)
async def update_allocation(strategy_id: UUID, schema: UpdateAllocationSchema, request: Request) -> StrategyVersion:
    try:
        return cast(
            "StrategyVersion", await _strategy_registry(request).update_allocation(str(strategy_id), schema.allocation)
        )
    except ValueError as exc:
        raise_registry_error(exc)


@router.put("/{strategy_id}/params", response_model=StrategyVersionResponse)
async def update_selected_params(
    strategy_id: UUID, schema: UpdateParamsSchema, request: Request
) -> StrategyVersionResponse:
    try:
        strategy = await _strategy_registry(request).update_selected_params(str(strategy_id), schema.selected_params)
    except ValueError as exc:
        raise_registry_error(exc)
    return _params_update_response(cast("StrategyVersion", strategy))


@router.get("/{strategy_id}/bindings", response_model=VersionBindingsResponse)
async def get_validated_bindings(strategy_id: UUID, request: Request) -> VersionBindingsResponse:
    registry = _strategy_registry(request)
    try:
        strategy = await registry.get(str(strategy_id))
        bindings = await registry.get_validated_bindings(str(strategy_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    if bindings is None or not isinstance(bindings, VersionBindings) or strategy.validated_bindings_id is None:
        raise ResourceNotFoundError(f"Strategy version '{strategy_id}' has no validated bindings")
    return VersionBindingsResponse(
        strategy_version_id=str(bindings.strategy_version_id) if bindings.strategy_version_id else None,
        model_version_ids=[str(model_id) for model_id in bindings.model_version_ids],
        dataset_version_id=str(bindings.dataset_version_id) if bindings.dataset_version_id else None,
        feature_set_version_id=str(bindings.feature_set_version_id) if bindings.feature_set_version_id else None,
        risk_profile_id=str(bindings.risk_profile_id) if bindings.risk_profile_id else None,
        backtest_run_id=str(strategy.validated_bindings_id),
    )
