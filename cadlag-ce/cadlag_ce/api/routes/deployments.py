# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Deployment control API routes."""

from __future__ import annotations

from typing import Any, Literal, NoReturn
from uuid import UUID

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, ConfigDict, Field, model_validator

from cadlag_ce.api.routes import PageBound  # noqa: TC001 - resolved at runtime
from cadlag_ce.api.safe_start import refuse_in_safe_start
from cadlag_ce.core.domain import MISSING_DEPLOYMENT_MODE, FillSimConfig
from cadlag_ce.core.exceptions import ConflictError, ProFeatureRequiredError, ResourceNotFoundError

router = APIRouter(tags=["Deployments"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class CreateDeploymentChainSchema(_RouteModel):
    model_config = ConfigDict(extra="forbid")

    strategy_version_id: UUID
    initial_cash: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    params_revision: int | None = Field(default=None, ge=0)


class CreateDeploymentSchema(_RouteModel):
    model_config = ConfigDict(extra="forbid")

    strategy_version_id: UUID | None = None
    mode: Literal["live", "paper"]
    broker: str | None = None
    initial_cash: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    params_revision: int | None = Field(default=None, ge=0)
    fill_sim_config: FillSimConfig | None = None
    chains: list[CreateDeploymentChainSchema] | None = None

    @model_validator(mode="after")
    def _validate_creation_style(self) -> CreateDeploymentSchema:
        has_shorthand = self.strategy_version_id is not None
        has_chains = self.chains is not None
        if has_shorthand == has_chains:
            raise ValueError("provide exactly one of strategy_version_id or chains")
        if self.chains is not None and not self.chains:
            raise ValueError("chains must not be empty")
        if has_chains and self.initial_cash is not None:
            raise ValueError("initial_cash must be specified per chain when chains is provided")
        if has_chains and self.params_revision is not None:
            raise ValueError("params_revision must be specified per chain when chains is provided")
        return self


class AddChainSchema(_RouteModel):
    model_config = ConfigDict(extra="forbid")

    strategy_version_id: UUID
    initial_cash: float | None = Field(default=None, gt=0, allow_inf_nan=False, strict=True)
    params_revision: int | None = Field(default=None, ge=0)


class DeploymentChainResponse(_RouteModel):
    chain_id: str
    strategy_version_id: UUID | str | None = None
    session_id: UUID | str | None = None
    status: str
    status_reason: str | None = None
    initial_cash: float | None = None
    warnings: list[str] = Field(default_factory=list)


class DeploymentResponse(_RouteModel):
    id: UUID | str
    mode: str
    status: str
    status_reason: str | None = None
    deployment_type: Literal["single", "multi"]
    chain_count: int
    broker: str | None = None
    chains: list[DeploymentChainResponse]
    created_at: Any | None = None
    updated_at: Any | None = None


def _response_mode(deployment: dict[str, Any]) -> str:
    # A deployment response's deployment_type is "single" or "multi", so only mode names the runtime mode.
    mode = deployment.get("mode")
    if mode is None:
        raise ValueError(MISSING_DEPLOYMENT_MODE)
    return str(mode)


def _manager(request: Request) -> Any:
    manager = getattr(request.app.state, "live_runtime_manager", None)
    if manager is None:
        raise ResourceNotFoundError("Live runtime manager is not initialized")
    return manager


def _require_capability(request: Request, capability: str) -> None:
    registry = getattr(request.app.state, "extension_registry", None)
    if registry is None or not registry.has_capability(capability):
        raise ProFeatureRequiredError(capability=capability)


def _multi_chain_capability(mode: str) -> str:
    return "paper_trading_multi" if mode == "paper" else "live_multi_chain"


def _requested_chain_count(schema: CreateDeploymentSchema) -> int:
    if schema.chains is not None:
        return len(schema.chains)
    return 1


def _as_response(payload: dict[str, Any]) -> DeploymentResponse:
    return DeploymentResponse.model_validate(payload)


def _raise_not_found(exc: KeyError) -> NoReturn:
    # A lookup by ID raises the bare ID; a refusal in words raises its sentence. The text of a KeyError quotes either.
    key = exc.args[0] if exc.args else ""
    raise ResourceNotFoundError(key if isinstance(key, str) else f"not found: {key}") from exc


@router.post(
    "/",
    response_model=DeploymentResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(refuse_in_safe_start)],
)
async def create_deployment(schema: CreateDeploymentSchema, request: Request) -> DeploymentResponse:
    if _requested_chain_count(schema) > 1:
        _require_capability(request, _multi_chain_capability(schema.mode))
    deployment_id = await _manager(request).create_deployment(schema)
    try:
        return _as_response(await _manager(request).get_deployment(UUID(str(deployment_id))))
    except KeyError as exc:
        _raise_not_found(exc)


@router.get("/", response_model=list[DeploymentResponse])
async def list_deployments(
    request: Request,
    status: str | None = None,
    mode: str | None = None,
    limit: PageBound = 100,
    offset: PageBound = 0,
) -> list[DeploymentResponse]:
    rows = await _manager(request).list_deployments(status=status, mode=mode, limit=limit, offset=offset)
    return [_as_response(row) for row in rows]


@router.get("/{deployment_id}", response_model=DeploymentResponse)
async def get_deployment(deployment_id: UUID, request: Request) -> DeploymentResponse:
    try:
        return _as_response(await _manager(request).get_deployment(deployment_id))
    except KeyError as exc:
        _raise_not_found(exc)


@router.post(
    "/{deployment_id}/chains",
    response_model=DeploymentResponse,
    dependencies=[Depends(refuse_in_safe_start)],
)
async def add_chain(deployment_id: UUID, schema: AddChainSchema, request: Request) -> DeploymentResponse:
    try:
        deployment = await _manager(request).get_deployment(deployment_id)
        _require_capability(request, _multi_chain_capability(_response_mode(deployment)))
        await _manager(request).add_chain(deployment_id, schema)
        return _as_response(await _manager(request).get_deployment(deployment_id))
    except KeyError as exc:
        _raise_not_found(exc)


@router.delete(
    "/{deployment_id}/chains/{chain_id}",
    response_model=DeploymentResponse,
    dependencies=[Depends(refuse_in_safe_start)],
)
async def remove_chain(deployment_id: UUID, chain_id: str, request: Request) -> DeploymentResponse:
    manager = _manager(request)
    try:
        deployment = await manager.get_deployment(deployment_id)
        if str(deployment.get("deployment_type", "single")) != "multi" or int(deployment.get("chain_count", 1)) <= 1:
            raise ConflictError("cannot remove a chain from a single-chain deployment")
        await manager.remove_chain(deployment_id, chain_id)
        return _as_response(await manager.get_deployment(deployment_id))
    except KeyError as exc:
        _raise_not_found(exc)


@router.post(
    "/{deployment_id}/stop",
    response_model=DeploymentResponse,
    dependencies=[Depends(refuse_in_safe_start)],
)
async def stop_deployment(deployment_id: UUID, request: Request) -> DeploymentResponse:
    try:
        await _manager(request).stop_deployment(deployment_id)
        return _as_response(await _manager(request).get_deployment(deployment_id))
    except KeyError as exc:
        _raise_not_found(exc)
