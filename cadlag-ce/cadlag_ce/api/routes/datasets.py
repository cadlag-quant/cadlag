# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Dataset registry API routes."""

from __future__ import annotations

from datetime import date
from typing import Any, cast
from uuid import UUID  # noqa: TC003 - resolved at runtime

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cadlag_ce.api.routes import PageBound, RequestBody, ensure_module, raise_registry_error
from cadlag_ce.registry.dataset_registry import (
    Dataset,
    DatasetFilters,
    DatasetVersion,
    FreezeDatasetRequest,
    RegisterDatasetRequest,
)
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

router = APIRouter(tags=["Datasets"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterDatasetSchema(RequestBody):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    name: str
    symbol: str
    data_type: str = "ohlcv"
    interval: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema_json")
    description: str | None = None
    metadata: dict[str, Any] | None = None

    def to_request(self) -> RegisterDatasetRequest:
        return RegisterDatasetRequest(**self.model_dump(by_alias=True))


class FreezeDatasetSchema(RequestBody):
    start_date: date
    end_date: date
    version_tag: str | None = None
    ingestion_ref: str | None = None
    metadata: dict[str, Any] | None = None

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def _parse_date(cls, value: Any) -> date:
        if not isinstance(value, str):
            raise ValueError("Expected an ISO date")
        return date.fromisoformat(value)

    @model_validator(mode="after")
    def _check_range(self) -> FreezeDatasetSchema:
        if self.end_date < self.start_date:
            raise ValueError("end_date must be on or after start_date")
        return self

    def to_request(self, dataset_id: str) -> FreezeDatasetRequest:
        return FreezeDatasetRequest(dataset_id=dataset_id, **self.model_dump())


class UpdateStatusSchema(RequestBody):
    status: str
    reason: str = ""


class DatasetResponse(_RouteModel):
    model_config = ConfigDict(from_attributes=True, populate_by_name=True)

    id: str
    name: str
    symbol: str
    data_type: str
    interval: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema_json")
    description: str | None = None
    created_at: str | None = None


class DatasetVersionResponse(_RouteModel):
    id: str
    dataset_id: str
    version_tag: str
    status: str
    start_date: str | None = None
    end_date: str | None = None
    row_count: int = 0
    content_hash: str = ""
    storage_uri: str = ""
    dataset_type: str = ""
    source_providers: list[str]
    ingestion_ref: str | None = None
    referenced_by: int = 0
    frozen_at: str | None = None
    metadata: dict[str, Any] | None = None


def _dataset_registry(request: Request) -> Any:
    return ensure_module(request.app.state.registry.dataset, "Dataset registry")


@router.post("/", response_model=DatasetResponse, status_code=status.HTTP_201_CREATED)
async def register_dataset(schema: RegisterDatasetSchema, request: Request) -> Dataset:
    try:
        return cast("Dataset", await _dataset_registry(request).register_dataset(schema.to_request()))
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("/", response_model=list[DatasetResponse])
async def list_datasets(
    request: Request,
    data_type: str | None = None,
    symbol: str | None = None,
    limit: PageBound = 50,
    offset: PageBound = 0,
) -> list[Dataset]:
    return cast(
        "list[Dataset]",
        await _dataset_registry(request).list_datasets(
            DatasetFilters(data_type=data_type, symbol=symbol),
            limit=limit,
            offset=offset,
        ),
    )


@router.get("/versions/{version_id}", response_model=DatasetVersionResponse)
async def resolve_version(version_id: UUID, request: Request) -> DatasetVersion:
    try:
        return cast("DatasetVersion", await _dataset_registry(request).resolve_version(str(version_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.patch("/versions/{version_id}/status", response_model=DatasetVersionResponse)
async def archive_dataset_version(version_id: UUID, schema: UpdateStatusSchema, request: Request) -> DatasetVersion:
    try:
        return cast("DatasetVersion", await _dataset_registry(request).update_status(str(version_id), schema.status))
    except (InvalidTransitionError, ValueError) as exc:
        raise_registry_error(exc)


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(dataset_id: UUID, request: Request) -> Dataset:
    try:
        return cast("Dataset", await _dataset_registry(request).get_dataset(str(dataset_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.post("/{dataset_id}/freeze", response_model=DatasetVersionResponse, status_code=status.HTTP_201_CREATED)
async def freeze_dataset(dataset_id: UUID, schema: FreezeDatasetSchema, request: Request) -> DatasetVersion:
    try:
        return cast(
            "DatasetVersion", await _dataset_registry(request).freeze_dataset(schema.to_request(str(dataset_id)))
        )
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("/{dataset_id}/versions", response_model=list[DatasetVersionResponse])
async def list_versions(
    dataset_id: UUID,
    request: Request,
    status: str | None = None,
    limit: PageBound = 50,
    offset: PageBound = 0,
) -> list[DatasetVersion]:
    return cast(
        "list[DatasetVersion]",
        await _dataset_registry(request).list_versions(str(dataset_id), status=status, limit=limit, offset=offset),
    )
