# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Risk route response models."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import SDKModel


class RiskProfileResponse(SDKModel):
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


__all__ = ["RiskProfileResponse"]
