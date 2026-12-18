# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Strategy route response models."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class StrategyVersionResponse(SDKModel):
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
    parameter_status: str | None = None
    warnings: list[str] = Field(default_factory=list)


class VersionBindingsResponse(SDKModel):
    strategy_version_id: str | None = None
    model_version_ids: list[str]
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    risk_profile_id: str | None = None
    backtest_run_id: str


__all__ = ["StrategyVersionResponse", "VersionBindingsResponse"]
