# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Experiment tracker API routes."""

from __future__ import annotations

from typing import Annotated, Any, cast
from uuid import UUID  # noqa: TC003 - resolved at runtime

from fastapi import APIRouter, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, Field

from cadlag_ce.api.routes import Int32, PageBound, RequestBody, ensure_module, raise_registry_error
from cadlag_ce.registry.experiment_tracker import ComparisonResult, Experiment, RegisterExperimentRequest

router = APIRouter(tags=["Experiments"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class CreateExperimentRequest(RequestBody):
    name: str
    model_version: str | None = None
    dataset_version_id: UUID | None = None
    feature_set_version_id: UUID | None = None
    hyperparams: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] | None = None

    def to_request(self) -> RegisterExperimentRequest:
        values = self.model_dump()
        for name in ("dataset_version_id", "feature_set_version_id"):
            if values[name] is not None:
                values[name] = str(values[name])
        return RegisterExperimentRequest(**values)


class LogMetricRequest(RequestBody):
    epoch: Int32
    metric_name: str
    metric_value: float


class ExperimentResponse(_RouteModel):
    id: str
    name: str
    model_version: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    hyperparams: dict[str, Any]
    status: str
    started_at: str | None = None
    completed_at: str | None = None
    metadata: dict[str, Any] | None = None


class ComparisonResponse(_RouteModel):
    experiment_ids: list[str]
    metrics: dict[str, dict[str, float]]
    best_per_metric: dict[str, str]
    metadata: dict[str, Any] | None = None


def _experiment_tracker(request: Request) -> Any:
    return ensure_module(request.app.state.registry.experiment, "Experiment tracker")


@router.post("", response_model=ExperimentResponse, status_code=status.HTTP_201_CREATED)
async def create_experiment(schema: CreateExperimentRequest, request: Request) -> Experiment:
    try:
        return cast("Experiment", await _experiment_tracker(request).log_experiment(schema.to_request()))
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("", response_model=list[ExperimentResponse])
async def list_experiments(
    request: Request,
    status: str | None = None,
    model_version: str | None = None,
    limit: PageBound = 50,
    offset: PageBound = 0,
) -> list[Experiment]:
    return cast(
        "list[Experiment]",
        await _experiment_tracker(request).list_experiments(
            status=status,
            model_version=model_version,
            limit=limit,
            offset=offset,
        ),
    )


@router.get("/compare", response_model=ComparisonResponse)
async def compare_experiments(
    request: Request,
    experiment_ids: Annotated[list[UUID] | None, Query()] = None,
) -> ComparisonResult:
    ids = [str(experiment_id) for experiment_id in experiment_ids or []]
    try:
        return cast("ComparisonResult", await _experiment_tracker(request).compare_experiments(ids))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.get("/{experiment_id}", response_model=ExperimentResponse)
async def get_experiment(experiment_id: UUID, request: Request) -> Experiment:
    try:
        return cast("Experiment", await _experiment_tracker(request).get_experiment(str(experiment_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.post("/{experiment_id}/metrics", status_code=status.HTTP_204_NO_CONTENT)
async def log_metric(experiment_id: UUID, schema: LogMetricRequest, request: Request) -> Response:
    try:
        await _experiment_tracker(request).log_metric(
            str(experiment_id),
            epoch=schema.epoch,
            metric_name=schema.metric_name,
            metric_value=schema.metric_value,
        )
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
