# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Results of data ingestion, snapshots, materialization and reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datetime import datetime


@dataclass
class IngestResult:
    """Outcome of an OHLCV ingestion operation."""

    # Dedup, value-conflict and replace fields default to empty values or zero and are populated by the mode
    # that owns them: the value-conflict fields by a keep ingest, the replace fields by a replace.

    rows_ingested: int
    questdb_rows: int
    parquet_rows: int
    symbol: str
    interval: str
    provider: str = ""
    source_providers: list[str] = field(default_factory=list)
    data_type: str = "ohlcv"
    ingestion_ref: str = ""
    questdb_deduped: int = 0
    parquet_deduped: int = 0
    on_existing: str = "keep"
    # Keep mode only: offered bars at a stored timestamp whose values differ, and up to ten of their timestamps.
    value_conflicts: int = 0
    value_conflict_examples: list[datetime] = field(default_factory=list)
    # Replace mode only.
    replaced: int = 0
    unchanged: int = 0
    removed: int = 0
    inserted: int = 0
    prior_content_uri: str | None = None
    questdb_pending: bool = False
    # The facts about the source that the ingestion records: the broker and its clock and feed facts, and how
    # the timestamps were read.
    provenance: dict[str, Any] = field(default_factory=dict)


@dataclass
class SnapshotResult:
    """Outcome of a dataset snapshot (freeze) operation."""

    storage_uri: str
    content_hash: str
    row_count: int
    dataset_type: str
    source_providers: list[str] = field(default_factory=list)


@dataclass
class MaterializationResult:
    """Outcome of a feature materialization operation."""

    row_count: int
    column_count: int
    storage_uri: str
    feature_schema: dict[str, str] = field(default_factory=dict)
    feature_lookback: int = 0
    usable_rows: int = 0
    content_hash: str = ""


@dataclass
class ReconciliationReport:
    """Read-only diagnostic comparing QuestDB (hot) vs Parquet (cold)
    for a given symbol/interval/date range."""

    questdb_row_count: int
    parquet_row_count: int
    missing_in_questdb: list[datetime] = field(default_factory=list)
    missing_in_parquet: list[datetime] = field(default_factory=list)
    value_divergences: list[dict[str, Any]] = field(default_factory=list)
    # Each divergence: {timestamp, field, questdb_value, parquet_value}
