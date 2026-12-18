# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Dataset route response models."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class DatasetResponse(SDKModel):
    id: str
    name: str
    symbol: str
    data_type: str
    interval: str | None = None
    schema_: dict[str, Any] | None = Field(default=None, alias="schema_json")
    description: str | None = None
    created_at: str | None = None


class DatasetVersionResponse(SDKModel):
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


__all__ = ["DatasetResponse", "DatasetVersionResponse"]
