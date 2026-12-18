# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Data route response models."""

from __future__ import annotations

from datetime import datetime  # noqa: TC003 - pydantic resolves the field annotations at runtime
from typing import Any

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class OHLCVBarResponse(SDKModel):
    symbol: str
    interval: str
    timestamp: Any
    open: float
    high: float
    low: float
    close: float
    volume: float


class AffectedDatasetVersion(SDKModel):
    """A frozen dataset version whose dates overlap a replace; the replace does not change it."""

    dataset_version_id: str
    version_tag: str
    start_date: str | None = None
    end_date: str | None = None


class IngestResultResponse(SDKModel):
    rows_ingested: int
    questdb_rows: int
    parquet_rows: int
    symbol: str
    interval: str
    provider: str = ""
    source_providers: list[str]
    data_type: str = "ohlcv"
    ingestion_ref: str = ""
    questdb_deduped: int = 0
    parquet_deduped: int = 0
    on_existing: str = "keep"
    value_conflicts: int = 0
    value_conflict_examples: list[datetime] = Field(default_factory=list)
    replaced: int = 0
    unchanged: int = 0
    removed: int = 0
    inserted: int = 0
    prior_content_uri: str | None = None
    questdb_pending: bool = False
    dataset_id: str
    dataset_name: str
    affected_dataset_versions: list[AffectedDatasetVersion] = Field(default_factory=list)


class PredictionRow(SDKModel):
    timestamp: Any
    output_type: str
    output: dict[str, Any]
    confidence: float


class CatalogEntry(SDKModel):
    symbol: str
    intervals: list[str]
    date_range: dict[str, Any]
    row_count: int


class CatalogResponse(SDKModel):
    symbols: list[CatalogEntry]


class SourceStatus(SDKModel):
    source_id: str
    connected: bool
    subscribers: int


class MarketDataStatusResponse(SDKModel):
    available: bool
    sources: list[SourceStatus]


__all__ = [
    "AffectedDatasetVersion",
    "CatalogEntry",
    "CatalogResponse",
    "IngestResultResponse",
    "MarketDataStatusResponse",
    "OHLCVBarResponse",
    "PredictionRow",
    "SourceStatus",
]
