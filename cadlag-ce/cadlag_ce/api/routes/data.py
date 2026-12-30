# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Data service API routes."""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID, uuid4

import structlog
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator, model_validator

from cadlag_ce.api.routes import RequestBody, ensure_module, raise_registry_error
from cadlag_ce.core.domain import OHLCVBar
from cadlag_ce.core.exceptions import InvalidRequestError
from cadlag_ce.core.logging import request_id_var
from cadlag_ce.data.ohlcv_manifest import as_utc, check_symbol
from cadlag_ce.data.query_engine import check_date_range, check_interval
from cadlag_ce.registry.dataset_registry import (
    VALID_SOURCES,
    BeginDatasetIngestionRequest,
    CompleteDatasetIngestionRequest,
    Dataset,
    DatasetVersion,
)

router = APIRouter(tags=["Data"])
logger = structlog.get_logger(__name__)


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class IngestRequestSchema(RequestBody):
    source: str
    source_id: str
    symbol: str
    interval: str
    start_date: str | None = None
    end_date: str | None = None
    dataset_id: UUID | None = None
    dataset_name: str | None = None
    file_path: str | None = None
    provider: str | None = None
    on_existing: Literal["keep", "replace"] = "keep"
    replace_start: datetime | None = None
    replace_end: datetime | None = None

    @field_validator("symbol")
    @classmethod
    def _symbol_is_a_safe_path_segment(cls, value: str) -> str:
        try:
            check_symbol(value)
        except InvalidRequestError as exc:
            raise ValueError(str(exc)) from exc
        return value

    @field_validator("source")
    @classmethod
    def _validate_source(cls, value: str) -> str:
        if value not in VALID_SOURCES:
            raise ValueError(f"Unknown source '{value}'")
        if value == "api":
            raise ValueError("source 'api' is reserved and is not accepted until it is implemented")
        return value

    @field_validator("start_date", "end_date")
    @classmethod
    def _validate_keep_date(cls, value: str | None) -> str | None:
        return date.fromisoformat(value).isoformat() if value is not None else None

    @field_validator("end_date")
    @classmethod
    def _check_keep_end(cls, value: str | None, info: ValidationInfo) -> str | None:
        start = info.data.get("start_date")
        if value is not None and start is not None and value < start:
            raise ValueError("end_date must be on or after start_date")
        return value

    @model_validator(mode="after")
    def _mode_fits_its_range(self) -> IngestRequestSchema:
        if self.on_existing == "replace":
            if self.replace_start is None or self.replace_end is None:
                raise ValueError("on_existing 'replace' needs both replace_start and replace_end")
            if self.start_date is not None or self.end_date is not None:
                raise ValueError(
                    "start_date and end_date are for on_existing 'keep'; a replace takes replace_start and replace_end"
                )
        else:
            if self.replace_start is not None or self.replace_end is not None:
                raise ValueError("replace_start and replace_end are for on_existing 'replace'")
            if self.start_date is None or self.end_date is None:
                raise ValueError("on_existing 'keep' needs both start_date and end_date")
        return self


class AffectedDatasetVersion(_RouteModel):
    dataset_version_id: str
    version_tag: str
    start_date: str | None = None
    end_date: str | None = None


class IngestResultResponse(_RouteModel):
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
    value_conflict_examples: list[datetime] = []
    replaced: int = 0
    unchanged: int = 0
    removed: int = 0
    inserted: int = 0
    prior_content_uri: str | None = None
    questdb_pending: bool = False
    dataset_id: str
    dataset_name: str
    affected_dataset_versions: list[AffectedDatasetVersion] = []


class PredictionRow(_RouteModel):
    timestamp: Any
    output_type: str
    output: dict[str, Any]
    confidence: float


class CatalogEntry(_RouteModel):
    symbol: str
    intervals: list[str]
    date_range: dict[str, Any]
    row_count: int


class CatalogResponse(_RouteModel):
    symbols: list[CatalogEntry]


class SourceStatus(_RouteModel):
    source_id: str
    connected: bool
    subscribers: int


class MarketDataStatusResponse(_RouteModel):
    available: bool
    sources: list[SourceStatus]


def _data_service(request: Request) -> Any:
    return request.app.state.data_service


def _dataset_registry(request: Request) -> Any:
    return ensure_module(request.app.state.registry.dataset, "Dataset registry")


@router.post("/ingest", response_model=IngestResultResponse)
async def ingest_ohlcv(schema: IngestRequestSchema, request: Request) -> IngestResultResponse | JSONResponse:
    dataset = await _resolve_dataset_family(schema, request)
    ingestion_ref = f"ing-{uuid4().hex}"
    # A replace's bounds are read as UTC here, so the begun row, the overlap query and the ingest share one range.
    replace_range = (
        (as_utc(schema.replace_start), as_utc(schema.replace_end))
        if schema.replace_start is not None and schema.replace_end is not None
        else None
    )
    await _begin_ingestion(schema, dataset, ingestion_ref, replace_range, request)
    try:
        result = await _data_service(request).ingest_ohlcv(
            source=schema.source,
            source_id=schema.source_id,
            symbol=schema.symbol,
            interval=schema.interval,
            start_date=schema.start_date,
            end_date=schema.end_date,
            file_path=schema.file_path,
            provider=schema.provider,
            ingestion_ref=ingestion_ref,
            on_existing=schema.on_existing,
            replace_start=replace_range[0] if replace_range else None,
            replace_end=replace_range[1] if replace_range else None,
        )
    except Exception as exc:
        await _fail_ingestion(ingestion_ref, exc, request)
        raise
    # From here the ingest's writes stand, so a Registry failure leaves the row PENDING and calls nothing else.
    try:
        affected: list[DatasetVersion] = []
        if replace_range is not None:
            affected = await _dataset_registry(request).list_overlapping_versions(
                dataset.id, replace_range[0], replace_range[1]
            )
        await _complete_ingestion(result, ingestion_ref, [version.id for version in affected], request)
    except Exception as exc:
        logger.error("ingest.registry_failed", ingestion_ref=ingestion_ref, error=str(exc))
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalError",
                "detail": (
                    f"The ingest wrote its data, but recording it in the Registry failed. Ingestion "
                    f"'{ingestion_ref}' stays PENDING for the operator to resolve; the ingest's writes stand."
                ),
                "request_id": request_id_var.get(None),
            },
        )
    return IngestResultResponse(
        **result.__dict__,
        dataset_id=dataset.id,
        dataset_name=dataset.name,
        affected_dataset_versions=[
            AffectedDatasetVersion(
                dataset_version_id=version.id,
                version_tag=version.version_tag,
                start_date=version.start_date,
                end_date=version.end_date,
            )
            for version in affected
        ],
    )


@router.get("/ohlcv", response_model=list[OHLCVBar])
async def query_ohlcv(
    request: Request,
    symbol: str,
    interval: str,
    start_date: str,
    end_date: str,
    source: Literal["auto", "parquet", "questdb"] = "auto",
) -> list[OHLCVBar]:
    check_symbol(symbol)
    check_interval(interval)
    check_date_range(start_date, end_date)
    frame = await asyncio.to_thread(_data_service(request).query_ohlcv, symbol, interval, start_date, end_date, source)
    bars: list[OHLCVBar] = []
    for row in _rows(frame):
        bars.append(
            OHLCVBar(
                symbol=symbol,
                interval=interval,
                timestamp=row["timestamp"],
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
            )
        )
    return bars


@router.get("/catalog", response_model=CatalogResponse)
async def get_catalog(request: Request) -> CatalogResponse:
    catalog = _data_service(request).catalog
    entries: list[CatalogEntry] = []
    for symbol in catalog.list_symbols():
        intervals = catalog.list_intervals(symbol)
        row_count = 0
        min_date: Any = None
        max_date: Any = None
        listed_intervals: list[str] = []
        for interval in intervals:
            interval_rows = int(catalog.get_row_count(symbol, interval))
            if interval_rows == 0:
                # An interval whose manifest lists no bar has no date range to merge.
                continue
            start, end = catalog.get_date_range(symbol, interval)
            listed_intervals.append(interval)
            row_count += interval_rows
            min_date = start if min_date is None or start < min_date else min_date
            max_date = end if max_date is None or end > max_date else max_date
        if not listed_intervals:

            continue
        entries.append(
            CatalogEntry(
                symbol=symbol,
                intervals=listed_intervals,
                date_range={"min": min_date, "max": max_date},
                row_count=row_count,
            )
        )
    return CatalogResponse(symbols=entries)


@router.get("/predictions", response_model=list[PredictionRow])
async def query_predictions(
    request: Request,
    model_version_id: UUID,
    start_date: str,
    end_date: str,
    dataset_version_id: UUID | None = None,
    feature_set_version_id: UUID | None = None,
) -> list[PredictionRow]:
    check_date_range(start_date, end_date)
    frame = await asyncio.to_thread(
        _data_service(request).query_predictions,
        str(model_version_id),
        start_date,
        end_date,
        dataset_version_id=str(dataset_version_id) if dataset_version_id is not None else None,
        feature_set_version_id=str(feature_set_version_id) if feature_set_version_id is not None else None,
    )
    return [PredictionRow.model_validate(_prediction_row_payload(row)) for row in _rows(frame)]


@router.get("/market-data/status", response_model=MarketDataStatusResponse)
async def get_market_data_status(request: Request) -> MarketDataStatusResponse:
    service = getattr(request.app.state, "market_data_service", None)
    if service is None:
        return MarketDataStatusResponse(available=False, sources=[])
    status_method = getattr(service, "status", None)
    if status_method is None:
        return MarketDataStatusResponse(available=True, sources=[])
    result = status_method()
    if hasattr(result, "__await__"):
        result = await result
    return MarketDataStatusResponse.model_validate(result)


async def _resolve_dataset_family(schema: IngestRequestSchema, request: Request) -> Dataset:
    registry = _dataset_registry(request)
    if schema.dataset_id is None and schema.dataset_name is None:
        raise InvalidRequestError("One of dataset_id or dataset_name is required")
    by_id: Dataset | None = None
    by_name: Dataset | None = None
    if schema.dataset_id is not None:
        try:
            by_id = await registry.get_dataset(str(schema.dataset_id))
        except ValueError as exc:
            raise_registry_error(exc, not_found=True)
    if schema.dataset_name is not None:
        try:
            by_name = await registry.find_or_register(schema.dataset_name, schema.symbol, schema.interval, "ohlcv")
        except ValueError as exc:
            raise_registry_error(exc)
    if by_id is not None and by_name is not None and by_id.id != by_name.id:
        raise_registry_error(ValueError("dataset_id and dataset_name resolve to different dataset families"))
    if by_id is not None:
        return by_id
    if by_name is not None:
        return by_name
    raise RuntimeError("dataset resolution failed")


async def _begin_ingestion(
    schema: IngestRequestSchema,
    dataset: Dataset,
    ingestion_ref: str,
    replace_range: tuple[datetime, datetime] | None,
    request: Request,
) -> None:
    begin = getattr(_dataset_registry(request), "begin_ingestion", None)
    if begin is None:
        return
    # A keep ingest records its dates; a replace records its UTC range and no dates.
    await begin(
        BeginDatasetIngestionRequest(
            dataset_id=dataset.id,
            ingestion_ref=ingestion_ref,
            source=schema.source,
            source_id=schema.source_id,
            symbol=schema.symbol,
            interval=schema.interval,
            requested_start=date.fromisoformat(schema.start_date) if schema.start_date is not None else None,
            requested_end=date.fromisoformat(schema.end_date) if schema.end_date is not None else None,
            on_existing=schema.on_existing,
            replace_start=replace_range[0] if replace_range else None,
            replace_end=replace_range[1] if replace_range else None,
        )
    )


async def _fail_ingestion(ingestion_ref: str, exc: Exception, request: Request) -> None:
    """Record a failed ingest; a failure to record it is logged and never hides the ingest's own error."""
    fail = getattr(_dataset_registry(request), "fail_ingestion", None)
    if fail is None:
        return
    try:
        await fail(ingestion_ref, f"{type(exc).__name__}: {exc}")
    except Exception as fail_exc:
        logger.error("ingest.fail_record_failed", ingestion_ref=ingestion_ref, error=str(fail_exc))


async def _complete_ingestion(
    result: Any, ingestion_ref: str, affected_dataset_version_ids: list[str], request: Request
) -> None:
    complete = getattr(_dataset_registry(request), "complete_ingestion", None)
    if complete is None:
        return
    await complete(
        CompleteDatasetIngestionRequest(
            ingestion_ref=ingestion_ref,
            source_providers=result.source_providers,
            rows_ingested=result.rows_ingested,
            questdb_rows=result.questdb_rows,
            parquet_rows=result.parquet_rows,
            value_conflicts=result.value_conflicts,
            replaced=result.replaced,
            unchanged=result.unchanged,
            removed=result.removed,
            inserted=result.inserted,
            prior_content_uri=result.prior_content_uri,
            metadata=result.provenance,
            questdb_pending=result.questdb_pending,
            affected_dataset_version_ids=affected_dataset_version_ids,
        )
    )


def _rows(frame: Any) -> list[dict[str, Any]]:
    if hasattr(frame, "iter_rows"):
        return list(frame.iter_rows(named=True))
    if isinstance(frame, list):
        return [dict(row) for row in frame]
    return []


def _prediction_row_payload(row: dict[str, Any]) -> dict[str, Any]:
    payload = dict(row)
    output = payload.get("output")
    if isinstance(output, str):
        decoded = json.loads(output)
        if isinstance(decoded, dict):
            payload["output"] = decoded
    return payload
