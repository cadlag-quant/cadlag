# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Validation route SDK client."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models.validation import PromotionEligibilityResponse, ValidationReportResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/validation"


class ValidationClient(_SyncModuleClient):
    def list_reports(
        self,
        report_type: str | None = None,
        strategy_version_id: str | None = None,
        model_version_id: str | None = None,
        limit: int = 50,
    ) -> list[ValidationReportResponse]:
        return self._model_list(
            "GET",
            f"{_BASE}/reports",
            ValidationReportResponse,
            params=_params(
                report_type=report_type,
                strategy_version_id=strategy_version_id,
                model_version_id=model_version_id,
                limit=limit,
            ),
        )

    def get_report(self, report_id: str) -> ValidationReportResponse:
        return self._model("GET", f"{_BASE}/reports/{report_id}", ValidationReportResponse)

    def get_promotion_eligibility(self, strategy_version_id: str) -> PromotionEligibilityResponse:
        return self._model("GET", f"{_BASE}/promotion/{strategy_version_id}", PromotionEligibilityResponse)

    def register_report(self, **payload: Any) -> ValidationReportResponse:
        return self._model("POST", f"{_BASE}/reports", ValidationReportResponse, json=payload)


class AsyncValidationClient(_AsyncModuleClient):
    async def list_reports(
        self,
        report_type: str | None = None,
        strategy_version_id: str | None = None,
        model_version_id: str | None = None,
        limit: int = 50,
    ) -> list[ValidationReportResponse]:
        return await self._model_list(
            "GET",
            f"{_BASE}/reports",
            ValidationReportResponse,
            params=_params(
                report_type=report_type,
                strategy_version_id=strategy_version_id,
                model_version_id=model_version_id,
                limit=limit,
            ),
        )

    async def get_report(self, report_id: str) -> ValidationReportResponse:
        return await self._model("GET", f"{_BASE}/reports/{report_id}", ValidationReportResponse)

    async def get_promotion_eligibility(self, strategy_version_id: str) -> PromotionEligibilityResponse:
        return await self._model("GET", f"{_BASE}/promotion/{strategy_version_id}", PromotionEligibilityResponse)

    async def register_report(self, **payload: Any) -> ValidationReportResponse:
        return await self._model("POST", f"{_BASE}/reports", ValidationReportResponse, json=payload)


__all__ = ["AsyncValidationClient", "ValidationClient"]
