# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Dataset registry API routes."""

from __future__ import annotations

from datetime import date
from typing import Any, cast

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, Field

from cadlag_ce.api.routes import ensure_module, raise_registry_error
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


class RegisterDatasetSchema(_RouteModel):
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


class FreezeDatasetSchema(_RouteModel):
    start_date: str
    end_date: str
    version_tag: str | None = None
    ingestion_ref: str | None = None
    metadata: dict[str, Any] | None = None

    def to_request(self, dataset_id: str) -> FreezeDatasetRequest:
        payload = self.model_dump()
        payload["start_date"] = date.fromisoformat(self.start_date)
        payload["end_date"] = date.fromisoformat(self.end_date)
        return FreezeDatasetRequest(dataset_id=dataset_id, **payload)


class UpdateStatusSchema(_RouteModel):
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
    limit: int = 50,
    offset: int = 0,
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
async def resolve_version(version_id: str, request: Request) -> DatasetVersion:
    try:
        return cast("DatasetVersion", await _dataset_registry(request).resolve_version(version_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.patch("/versions/{version_id}/status", response_model=DatasetVersionResponse)
async def archive_dataset_version(version_id: str, schema: UpdateStatusSchema, request: Request) -> DatasetVersion:
    try:
        return cast("DatasetVersion", await _dataset_registry(request).update_status(version_id, schema.status))
    except (InvalidTransitionError, ValueError) as exc:
        raise_registry_error(exc)


@router.get("/{dataset_id}", response_model=DatasetResponse)
async def get_dataset(dataset_id: str, request: Request) -> Dataset:
    try:
        return cast("Dataset", await _dataset_registry(request).get_dataset(dataset_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.post("/{dataset_id}/freeze", response_model=DatasetVersionResponse, status_code=status.HTTP_201_CREATED)
async def freeze_dataset(dataset_id: str, schema: FreezeDatasetSchema, request: Request) -> DatasetVersion:
    try:
        return cast("DatasetVersion", await _dataset_registry(request).freeze_dataset(schema.to_request(dataset_id)))
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("/{dataset_id}/versions", response_model=list[DatasetVersionResponse])
async def list_versions(
    dataset_id: str,
    request: Request,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[DatasetVersion]:
    return cast(
        "list[DatasetVersion]",
        await _dataset_registry(request).list_versions(dataset_id, status=status, limit=limit, offset=offset),
    )
