# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Validation route response models."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import SDKModel


class ValidationReportResponse(SDKModel):
    id: str
    report_type: str
    pass_fail: str = "PENDING"
    promotion_eligible: bool = False
    model_version_id: str | None = None
    report_subtype: str | None = None
    accuracy: float | None = None
    f1_score: float | None = None
    precision_score: float | None = None
    recall_score: float | None = None
    auc_roc: float | None = None
    r_squared: float | None = None
    mae: float | None = None
    rmse: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None
    max_drawdown: float | None = None
    win_rate: float | None = None
    profit_factor: float | None = None
    total_trades: int | None = None
    sqn: float | None = None
    total_return: float | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    label_set_version_id: str | None = None
    strategy_version_id: str | None = None
    backtest_run_id: str | None = None
    session_id: str | None = None
    duration_seconds: float | None = None
    gate_details: dict[str, Any] | None = None
    leakage_findings: dict[str, Any] | None = None
    drift_findings: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    created_at: str | None = None


class PromotionEligibilityResponse(SDKModel):
    eligible: bool
    reason: str
    missing_gates: list[str] | None = None
    leakage_detected: bool = False
    live_eligible: bool = False
    live_reason: str | None = None
    live_gates: list[dict[str, Any]] | None = None


__all__ = ["PromotionEligibilityResponse", "ValidationReportResponse"]
