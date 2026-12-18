# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Model registry route response models."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models import SDKModel


class ModelArtifactResponse(SDKModel):
    id: str
    version_tag: str
    framework: str
    model_path: str
    status: str
    feature_hash: str
    config_json: dict[str, Any]
    model_file: str | None = None
    latest_metrics: dict[str, Any] | None = None
    has_signature: bool = False
    metadata: dict[str, Any] | None = None
    created_at: str | None = None
    updated_at: str | None = None
    model_hash: str | None = None


class ModelConfigResponse(SDKModel):
    model_id: str
    config_json: dict[str, Any]


class ModelSignatureResponse(SDKModel):
    id: str
    model_id: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    compatible_adapters: list[str] | None = None
    created_at: str | None = None


class FeatureComparisonResponse(SDKModel):
    compatible: bool
    model_a_id: str
    model_b_id: str
    feature_hash_a: str
    feature_hash_b: str


__all__ = [
    "FeatureComparisonResponse",
    "ModelArtifactResponse",
    "ModelConfigResponse",
    "ModelSignatureResponse",
]
