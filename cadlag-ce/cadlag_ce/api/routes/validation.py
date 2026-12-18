# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Validation registry API routes."""

from __future__ import annotations

from typing import Any, cast

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict

from cadlag_ce.api.routes import ensure_module, raise_registry_error
from cadlag_ce.core.exceptions import ConflictError, InvalidRequestError
from cadlag_ce.registry.validation_registry import (
    PromotionStatus,
    RegisterPredictiveReportRequest,
    RegisterTradingReportRequest,
    RegisterValidationReportRequest,
    ValidationReport,
)

router = APIRouter(tags=["Validation"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterReportSchema(_RouteModel):
    model_version_id: str | None = None
    report_type: str = "TRADING"
    report_subtype: str | None = None
    strategy_version_id: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    label_set_version_id: str | None = None
    backtest_run_id: str | None = None
    session_id: str | None = None
    duration_seconds: float | None = None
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
    pass_fail: str = "PENDING"
    gate_details: dict[str, Any] | None = None
    leakage_findings: dict[str, Any] | None = None
    drift_findings: dict[str, Any] | None = None
    promotion_eligible: bool = False
    metadata: dict[str, Any] | None = None

    def to_request(self) -> RegisterValidationReportRequest:
        payload = self.model_dump(exclude_none=True)
        if self.report_type == "PREDICTIVE":
            if self.model_version_id is None:
                raise ConflictError("model_version_id is required for PREDICTIVE reports")
            return RegisterPredictiveReportRequest(**payload)
        if self.label_set_version_id is not None:
            raise InvalidRequestError("label_set_version_id is accepted only on PREDICTIVE reports")
        return RegisterTradingReportRequest(**payload)


class ValidationReportResponse(_RouteModel):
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


class PromotionEligibilityResponse(_RouteModel):
    eligible: bool
    reason: str
    missing_gates: list[str] | None = None
    leakage_detected: bool = False


def _validation_registry(request: Request) -> Any:
    return ensure_module(request.app.state.registry.validation, "Validation registry")


@router.get("/reports", response_model=list[ValidationReportResponse])
async def list_reports(
    request: Request,
    model_version_id: str | None = None,
    report_type: str | None = None,
    pass_fail: str | None = None,
    strategy_version_id: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[ValidationReport]:
    return cast(
        "list[ValidationReport]",
        await _validation_registry(request).list_reports(
            model_version_id=model_version_id,
            report_type=report_type,
            pass_fail=pass_fail,
            strategy_version_id=strategy_version_id,
            limit=limit,
            offset=offset,
        ),
    )


@router.get("/reports/{report_id}", response_model=ValidationReportResponse)
async def get_report(report_id: str, request: Request) -> ValidationReport:
    try:
        return cast("ValidationReport", await _validation_registry(request).get_report(report_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.get("/promotion/{strategy_version_id}", response_model=PromotionEligibilityResponse)
async def get_promotion_eligibility(strategy_version_id: str, request: Request) -> PromotionStatus:
    try:
        return cast("PromotionStatus", await _validation_registry(request).get_promotion_status(strategy_version_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.post("/reports", response_model=ValidationReportResponse, status_code=status.HTTP_201_CREATED)
async def register_report(schema: RegisterReportSchema, request: Request) -> ValidationReport:
    try:
        return cast("ValidationReport", await _validation_registry(request).register_report(schema.to_request()))
    except ValueError as exc:
        raise_registry_error(exc)
