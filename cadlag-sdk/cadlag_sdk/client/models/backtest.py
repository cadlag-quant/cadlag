# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Backtest route response models."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class BacktestResultResponse(SDKModel):
    run_id: str | None = None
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
    bindings: dict[str, Any]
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


class SweepResultResponse(SDKModel):
    mode: str = "sweep"
    parent_run_id: str
    results: list[BacktestResultResponse]
    best_result: BacktestResultResponse
    total_combinations: int


class SweepHistoryResponse(SDKModel):
    parent_run_id: str
    strategy_version_id: str | None = None
    symbol: str
    interval: str
    start_date: Any
    end_date: Any
    total_combinations: int
    optimizer_target: str | None = None
    created_at: Any


class SweepSummaryResponse(SweepHistoryResponse):
    best_run_id: str
    best_metrics: dict[str, Any]


class BacktestComparisonResponse(SDKModel):
    run_ids: list[str]
    metrics: dict[str, dict[str, float | int | None]]
    best_run_id: str | None = None


__all__ = [
    "BacktestComparisonResponse",
    "BacktestResultResponse",
    "SweepHistoryResponse",
    "SweepResultResponse",
    "SweepSummaryResponse",
]
