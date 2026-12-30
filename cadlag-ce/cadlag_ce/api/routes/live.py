# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Live and paper session monitoring API routes."""

from __future__ import annotations

import uuid  # noqa: TC003
from typing import Any, NoReturn

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field

from cadlag_ce.api.routes import PageBound  # noqa: TC001 - resolved at runtime
from cadlag_ce.api.safe_start import refuse_in_safe_start
from cadlag_ce.core.exceptions import ResourceNotFoundError

router = APIRouter(tags=["Live Sessions"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class LiveSessionResponse(_RouteModel):
    id: uuid.UUID | str
    deployment_id: uuid.UUID | str
    chain_id: str
    mode: str
    status: str
    status_reason: str | None = None
    strategy_version_id: uuid.UUID | str
    started_at: Any | None = None
    stopped_at: Any | None = None
    metadata: dict[str, Any]
    params_revision: int | None = None
    params_update_pending: bool = False
    warnings: list[str] = Field(default_factory=list)


class ResumeSessionSchema(_RouteModel):
    """Optional body of a resume: the revision of the strategy version's values to switch the session to."""

    model_config = ConfigDict(extra="forbid")

    params_revision: int | None = Field(default=None, ge=0)


class LiveMetricsResponse(_RouteModel):
    session_id: uuid.UUID | str
    chain_id: str
    timestamp: Any
    equity: float
    cash: float
    position_value: float
    realized_pnl: float
    unrealized_pnl: float
    drawdown: float
    open_positions: int


class PositionResponse(_RouteModel):
    symbol: str
    quantity: float
    avg_price: float
    current_price: float
    unrealized_pnl: float
    side: str


class OrderResponse(_RouteModel):
    order_id: uuid.UUID | str
    timestamp: Any
    symbol: str
    direction: str
    quantity: float
    order_type: str
    limit_price: float | None = None
    status: str
    session_id: uuid.UUID | str | None = None
    strategy_version_id: uuid.UUID | str
    chain_id: str | None = None
    tag: str
    price: float | None = None
    stop_loss: float | None = None
    client_order_id: str | None = None
    broker_order_id: str | None = None
    broker_metadata: dict[str, Any] | None = None
    created_at: Any
    updated_at: Any


class FillResponse(_RouteModel):
    fill_id: uuid.UUID | str
    order_id: uuid.UUID | str
    timestamp: Any
    fill_price: float
    quantity: float
    commission: float
    financing_fee: float = 0.0
    slippage_bps: float
    broker_fill_id: str | None = None
    filled_at: Any | None = None


def _manager(request: Request) -> Any:
    manager = getattr(request.app.state, "live_runtime_manager", None)
    if manager is None:
        raise ResourceNotFoundError("Live runtime manager is not initialized")
    return manager


def _raise_not_found(exc: KeyError) -> NoReturn:
    # A lookup by ID raises the bare ID; a refusal in words raises its sentence. The text of a KeyError quotes either.
    key = exc.args[0] if exc.args else ""
    raise ResourceNotFoundError(key if isinstance(key, str) else f"not found: {key}") from exc


def _read(source: Any, name: str, default: Any = None) -> Any:
    if isinstance(source, dict):
        return source.get(name, default)
    return getattr(source, name, default)


def _position_response(position: Any) -> PositionResponse:
    quantity = _read(position, "size", _read(position, "quantity"))
    avg_price = _read(position, "entry_price", _read(position, "avg_price", _read(position, "avg_entry_price")))
    return PositionResponse(
        symbol=str(_read(position, "symbol")),
        quantity=float(quantity),
        avg_price=float(avg_price),
        current_price=float(_read(position, "current_price")),
        unrealized_pnl=float(_read(position, "unrealized_pnl")),
        side=str(_read(position, "direction", _read(position, "side"))),
    )


@router.get("/sessions", response_model=list[LiveSessionResponse])
async def list_sessions(
    request: Request,
    deployment_id: uuid.UUID | None = None,
    status: str | None = None,
    mode: str | None = None,
    limit: PageBound = 100,
    offset: PageBound = 0,
) -> list[LiveSessionResponse]:
    rows = await _manager(request).list_sessions(
        deployment_id=deployment_id,
        status=status,
        mode=mode,
        limit=limit,
        offset=offset,
    )
    return [LiveSessionResponse.model_validate(row) for row in rows]


@router.get("/sessions/{session_id}", response_model=LiveSessionResponse)
async def get_session(session_id: uuid.UUID, request: Request) -> LiveSessionResponse:
    try:
        return LiveSessionResponse.model_validate(await _manager(request).get_session(session_id))
    except KeyError as exc:
        _raise_not_found(exc)


@router.get("/sessions/{session_id}/positions", response_model=list[PositionResponse])
async def get_positions(session_id: uuid.UUID, request: Request) -> list[PositionResponse]:
    try:
        positions = await _manager(request).get_session_positions(session_id)
    except KeyError as exc:
        _raise_not_found(exc)
    return [_position_response(position) for position in positions]


@router.get("/sessions/{session_id}/metrics", response_model=LiveMetricsResponse)
async def get_metrics(session_id: uuid.UUID, request: Request) -> LiveMetricsResponse:
    try:
        return LiveMetricsResponse.model_validate(await _manager(request).get_session_metrics(session_id))
    except KeyError as exc:
        _raise_not_found(exc)


@router.get("/sessions/{session_id}/orders", response_model=list[OrderResponse])
async def get_orders(session_id: uuid.UUID, request: Request) -> list[OrderResponse]:
    try:
        orders = await _manager(request).get_session_orders(session_id)
    except KeyError as exc:
        _raise_not_found(exc)
    return [OrderResponse.model_validate(order) for order in orders]


@router.get("/sessions/{session_id}/fills", response_model=list[FillResponse])
async def get_fills(session_id: uuid.UUID, request: Request) -> list[FillResponse]:
    try:
        fills = await _manager(request).get_session_fills(session_id)
    except KeyError as exc:
        _raise_not_found(exc)
    return [FillResponse.model_validate(fill) for fill in fills]


@router.post(
    "/sessions/{session_id}/pause",
    response_model=LiveSessionResponse,
    dependencies=[Depends(refuse_in_safe_start)],
)
async def pause_session(session_id: uuid.UUID, request: Request) -> LiveSessionResponse:
    try:
        await _manager(request).pause_session(session_id)
        return LiveSessionResponse.model_validate(await _manager(request).get_session(session_id))
    except KeyError as exc:
        _raise_not_found(exc)


@router.post(
    "/sessions/{session_id}/resume",
    response_model=LiveSessionResponse,
    dependencies=[Depends(refuse_in_safe_start)],
)
async def resume_session(
    session_id: uuid.UUID, request: Request, schema: ResumeSessionSchema | None = None
) -> LiveSessionResponse:
    # The body may be omitted: the session then resumes on the revision and values it trades now.
    params_revision = schema.params_revision if schema is not None else None
    try:
        resumed = await _manager(request).resume_session(session_id, params_revision=params_revision)
        return LiveSessionResponse.model_validate(resumed)
    except KeyError as exc:
        _raise_not_found(exc)


@router.post(
    "/sessions/{session_id}/close-positions",
    response_model=LiveSessionResponse,
    dependencies=[Depends(refuse_in_safe_start)],
)
async def close_session_positions(session_id: uuid.UUID, request: Request) -> LiveSessionResponse:
    """Close the broker positions and open orders of a live session left in ERROR; the session stays ERROR."""
    try:
        return LiveSessionResponse.model_validate(await _manager(request).close_session_positions(session_id))
    except KeyError as exc:
        _raise_not_found(exc)
