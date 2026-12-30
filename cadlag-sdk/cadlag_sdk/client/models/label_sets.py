# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.

"""Label set route response models."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import SDKModel


class LabelSetResponse(SDKModel):
    id: str
    name: str
    label_config: dict[str, Any]
    builder_version: str
    label_schema: dict[str, Any]
    spec_hash: str
    source_snapshot_id: str | None = None
    created_at: str | None = None


class LabelSetVersionResponse(SDKModel):
    id: str
    definition_id: str
    feature_set_version_id: str
    version_tag: str
    status: str
    row_count: int | None = None
    sample_count: int | None = None
    content_hash: str | None = None
    storage_uri: str | None = None
    materialized_at: str | None = None
    metadata: dict[str, Any] | None = None
    status_reason: str | None = None
    created_at: str | None = None


class LabelSetSourceResponse(SDKModel):
    definition_id: str
    import_path: str
    version: str
    source_sha256: str | None = None
    source_text: str | None = None


class LabelVerifyColumnResponse(SDKModel):
    differing_rows: int
    max_abs_diff: float | None = None


class LabelVerifyResponse(SDKModel):
    match: bool
    columns: dict[str, LabelVerifyColumnResponse]


__all__ = [
    "LabelSetResponse",
    "LabelSetSourceResponse",
    "LabelSetVersionResponse",
    "LabelVerifyColumnResponse",
    "LabelVerifyResponse",
]
