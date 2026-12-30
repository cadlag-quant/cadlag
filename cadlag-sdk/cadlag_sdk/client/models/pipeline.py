# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Pipeline route response models."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class PipelineRunResponse(SDKModel):
    id: str
    pipeline_type: str
    status: str
    feature_set_version_id: str | None = None
    config: dict[str, Any] | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    started_at: Any | None = None
    completed_at: Any | None = None
    created_by: str
    created_at: Any | None = None
    updated_at: Any | None = None
    stages: list[dict[str, Any]] = Field(default_factory=list)
    progress: float = 0.0
    current_stage: str | None = None
    warnings: list[str] = Field(default_factory=list)


__all__ = ["PipelineRunResponse"]
