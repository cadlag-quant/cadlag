# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Experiment route response models."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class ExperimentResponse(SDKModel):
    id: str
    name: str
    model_version: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    status: str
    started_at: str | None = None
    completed_at: str | None = None
    metadata: dict[str, Any] | None = None


class ExperimentComparisonResponse(SDKModel):
    experiment_ids: list[str]
    metrics: dict[str, dict[str, float]]
    best_per_metric: dict[str, str]
    metadata: dict[str, Any] | None = None


__all__ = ["ExperimentComparisonResponse", "ExperimentResponse"]
