# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Risk profile API routes."""

from __future__ import annotations

from typing import Any, cast

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict

from cadlag_ce.api.routes import ensure_module, raise_registry_error
from cadlag_ce.registry.risk_policy import CreateRiskProfileRequest, RiskProfile, UpdateRiskProfileRequest
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

router = APIRouter(tags=["Risk"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class CreateRiskProfileSchema(_RouteModel):
    name: str
    max_drawdown: float = 0.15
    max_position_count: int = 10
    max_exposure_symbol: float = 0.25
    sizing_method: str = "fixed_fractional"
    risk_per_trade: float = 0.02
    max_daily_loss: float | None = 0.05
    max_consec_losses: int | None = 5
    fill_sim_config: dict[str, Any] | None = None
    custom_rules: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None

    def to_request(self) -> CreateRiskProfileRequest:
        return CreateRiskProfileRequest(**self.model_dump())


class UpdateRiskProfileSchema(_RouteModel):
    max_drawdown: float | None = None
    max_position_count: int | None = None
    max_exposure_symbol: float | None = None
    sizing_method: str | None = None
    risk_per_trade: float | None = None
    max_daily_loss: float | None = None
    max_consec_losses: int | None = None
    fill_sim_config: dict[str, Any] | None = None
    custom_rules: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None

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
async def get_risk_profile(profile_id: str, request: Request) -> RiskProfile:
    try:
        return cast("RiskProfile", await _risk_manager(request).get(profile_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.put("/profiles/{profile_id}", response_model=RiskProfileResponse)
async def update_risk_profile(profile_id: str, schema: UpdateRiskProfileSchema, request: Request) -> RiskProfile:
    try:
        return cast("RiskProfile", await _risk_manager(request).update(profile_id, schema.to_request()))
    except (InvalidTransitionError, ValueError) as exc:
        raise_registry_error(exc)
