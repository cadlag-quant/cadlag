# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Risk profile API routes."""

from __future__ import annotations

from typing import Annotated, Any, Literal, cast
from uuid import UUID  # noqa: TC003 - resolved at runtime

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, Field

from cadlag_ce.api.routes import RequestBody, ensure_module, raise_registry_error
from cadlag_ce.core.domain import FillSimConfig  # noqa: TC001 - Pydantic resolves the nested model at runtime
from cadlag_ce.registry.risk_policy import CreateRiskProfileRequest, RiskProfile, UpdateRiskProfileRequest
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

router = APIRouter(tags=["Risk"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


_Fraction = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False, strict=True)]
_Count = Annotated[int, Field(gt=0, le=2_147_483_647, strict=True)]


class _RiskProfileFields(RequestBody):
    max_drawdown: _Fraction = 0.15
    max_position_count: _Count = 10
    max_exposure_symbol: _Fraction = 0.25
    sizing_method: Literal["fixed_fractional"] = "fixed_fractional"
    risk_per_trade: _Fraction = 0.02
    max_daily_loss: _Fraction | None = 0.05
    max_consec_losses: _Count | None = 5
    fill_sim_config: FillSimConfig | None = None
    custom_rules: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


class CreateRiskProfileSchema(_RiskProfileFields):
    name: str

    def to_request(self) -> CreateRiskProfileRequest:
        return CreateRiskProfileRequest(**self.model_dump())


class UpdateRiskProfileSchema(_RiskProfileFields):
    def to_request(self) -> UpdateRiskProfileRequest:
        return UpdateRiskProfileRequest(**self.model_dump(exclude_unset=True))


class RiskProfileResponse(_RouteModel):
    id: Any | None = None
    name: str
    version: int
    max_drawdown: float
    max_position_count: int
    max_exposure_symbol: float
    sizing_method: str
    risk_per_trade: float
    max_daily_loss: float | None = None
    max_consec_losses: int | None = None
    fill_sim_config: dict[str, Any] | None = None
    custom_rules: dict[str, Any] | None = None
    is_active: bool
    created_at: Any | None = None
    updated_at: Any | None = None


def _risk_manager(request: Request) -> Any:
    return ensure_module(request.app.state.registry.risk, "Risk policy manager")


@router.post("/profiles", response_model=RiskProfileResponse, status_code=status.HTTP_201_CREATED)
async def create_risk_profile(schema: CreateRiskProfileSchema, request: Request) -> RiskProfile:
    try:
        return cast("RiskProfile", await _risk_manager(request).create(schema.to_request()))
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("/profiles", response_model=list[RiskProfileResponse])
async def list_risk_profiles(request: Request, active_only: bool = True) -> list[RiskProfile]:
    return cast("list[RiskProfile]", await _risk_manager(request).list(active_only=active_only))


@router.get("/profiles/{profile_id}", response_model=RiskProfileResponse)
async def get_risk_profile(profile_id: UUID, request: Request) -> RiskProfile:
    try:
        return cast("RiskProfile", await _risk_manager(request).get(str(profile_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.put("/profiles/{profile_id}", response_model=RiskProfileResponse)
async def update_risk_profile(profile_id: UUID, schema: UpdateRiskProfileSchema, request: Request) -> RiskProfile:
    try:
        return cast("RiskProfile", await _risk_manager(request).update(str(profile_id), schema.to_request()))
    except (InvalidTransitionError, ValueError) as exc:
        raise_registry_error(exc)
