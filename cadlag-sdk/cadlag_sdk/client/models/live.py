# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Live session route response models."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class LiveSessionResponse(SDKModel):
    id: str
    deployment_id: str
    chain_id: str
    mode: str
    status: str
    status_reason: str | None = None
    strategy_version_id: str
    started_at: Any | None = None
    stopped_at: Any | None = None
    metadata: dict[str, Any]
    params_revision: int | None = None
    params_update_pending: bool = False
    warnings: list[str] = Field(default_factory=list)


class LiveMetricsResponse(SDKModel):
    session_id: str
    chain_id: str
    timestamp: Any
    equity: float
    cash: float
    position_value: float
    realized_pnl: float
    unrealized_pnl: float
    drawdown: float
    open_positions: int


class PositionResponse(SDKModel):
    symbol: str
    quantity: float
    avg_price: float
    current_price: float
    unrealized_pnl: float
    side: str


class OrderResponse(SDKModel):
    order_id: str
    timestamp: Any
    symbol: str
    direction: str
    quantity: float
    order_type: str
    limit_price: float | None = None
    status: str
    session_id: str | None = None
    strategy_version_id: str
    chain_id: str | None = None
    tag: str
    price: float | None = None
    stop_loss: float | None = None
    client_order_id: str | None = None
    broker_order_id: str | None = None
    broker_metadata: dict[str, Any] | None = None
    created_at: Any
    updated_at: Any


class FillResponse(SDKModel):
    fill_id: str
    order_id: str
    timestamp: Any
    fill_price: float
    quantity: float
    commission: float
    financing_fee: float = 0.0
    slippage_bps: float
    broker_fill_id: str | None = None
    filled_at: Any | None = None


__all__ = ["FillResponse", "LiveMetricsResponse", "LiveSessionResponse", "OrderResponse", "PositionResponse"]
