# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
# ruff: noqa: E402

"""Typed response models for the Cadlag platform client."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class SDKModel(BaseModel):
    """Base model used by SDK response DTOs."""

    model_config = ConfigDict(from_attributes=True, populate_by_name=True, extra="allow")


from cadlag_sdk.client.models.audit import AuditEventResponse
from cadlag_sdk.client.models.backtest import (
    BacktestComparisonResponse,
    BacktestResultResponse,
    SweepHistoryResponse,
    SweepResultResponse,
    SweepSummaryResponse,
)
from cadlag_sdk.client.models.config import ConfigResponse, ConfigValueResponse
from cadlag_sdk.client.models.data import (
    AffectedDatasetVersion,
    CatalogEntry,
    CatalogResponse,
    IngestResultResponse,
    MarketDataStatusResponse,
    OHLCVBarResponse,
    PredictionRow,
    SourceStatus,
)
from cadlag_sdk.client.models.datasets import DatasetResponse, DatasetVersionResponse
from cadlag_sdk.client.models.deployments import DeploymentChainResponse, DeploymentResponse
from cadlag_sdk.client.models.experiments import ExperimentComparisonResponse, ExperimentResponse
from cadlag_sdk.client.models.feature_sets import FeatureSetResponse, FeatureSetVersionResponse
from cadlag_sdk.client.models.label_sets import (
    LabelSetResponse,
    LabelSetSourceResponse,
    LabelSetVersionResponse,
    LabelVerifyColumnResponse,
    LabelVerifyResponse,
)
from cadlag_sdk.client.models.live import (
    FillResponse,
    LiveMetricsResponse,
    LiveSessionResponse,
    OrderResponse,
    PositionResponse,
)
from cadlag_sdk.client.models.models import (
    FeatureComparisonResponse,
    ModelArtifactResponse,
    ModelConfigResponse,
    ModelSignatureResponse,
)
from cadlag_sdk.client.models.pipeline import PipelineRunResponse
from cadlag_sdk.client.models.risk import RiskProfileResponse
from cadlag_sdk.client.models.strategies import StrategyVersionResponse, VersionBindingsResponse
from cadlag_sdk.client.models.validation import PromotionEligibilityResponse, ValidationReportResponse

__all__ = [
    "AffectedDatasetVersion",
    "AuditEventResponse",
    "BacktestComparisonResponse",
    "BacktestResultResponse",
    "CatalogEntry",
    "CatalogResponse",
    "ConfigResponse",
    "ConfigValueResponse",
    "DatasetResponse",
    "DatasetVersionResponse",
    "DeploymentChainResponse",
    "DeploymentResponse",
    "ExperimentComparisonResponse",
    "ExperimentResponse",
    "FeatureComparisonResponse",
    "FeatureSetResponse",
    "FeatureSetVersionResponse",
    "FillResponse",
    "IngestResultResponse",
    "LabelSetResponse",
    "LabelSetSourceResponse",
    "LabelSetVersionResponse",
    "LabelVerifyColumnResponse",
    "LabelVerifyResponse",
    "LiveMetricsResponse",
    "LiveSessionResponse",
    "MarketDataStatusResponse",
    "ModelArtifactResponse",
    "ModelConfigResponse",
    "ModelSignatureResponse",
    "OHLCVBarResponse",
    "OrderResponse",
    "PipelineRunResponse",
    "PositionResponse",
    "PredictionRow",
    "PromotionEligibilityResponse",
    "RiskProfileResponse",
    "SDKModel",
    "SourceStatus",
    "StrategyVersionResponse",
    "SweepHistoryResponse",
    "SweepResultResponse",
    "SweepSummaryResponse",
    "ValidationReportResponse",
    "VersionBindingsResponse",
]
