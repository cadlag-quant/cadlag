# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Feature set route response models."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import SDKModel


class FeatureSetResponse(SDKModel):
    id: str
    name: str
    feature_config: dict[str, Any]
    feature_lookback: int
    description: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class FeatureSetVersionResponse(SDKModel):
    id: str
    definition_id: str
    dataset_version_id: str
    version_tag: str
    status: str
    feature_schema: dict[str, Any] | None = None
    row_count: int | None = None
    content_hash: str | None = None
    storage_uri: str | None = None
    materialized_at: str | None = None
    metadata: dict[str, Any] | None = None
    status_reason: str | None = None
    created_at: str | None = None


__all__ = ["FeatureSetResponse", "FeatureSetVersionResponse"]
