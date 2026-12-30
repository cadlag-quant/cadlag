# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Pipeline orchestration API routes."""

from __future__ import annotations

import datetime as dt  # noqa: TC003
import json
import re
import uuid  # noqa: TC003
from typing import Any, NoReturn, cast

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic_core import InitErrorDetails, PydanticCustomError

from cadlag_ce.api.routes import Int32, PageBound, RequestBody
from cadlag_ce.core.domain import FillSimConfig  # noqa: TC001 - Pydantic resolves the nested model at runtime
from cadlag_ce.core.exceptions import ResourceNotFoundError
from cadlag_ce.core.validation_criteria import CRITERIA, criteria_problems
from cadlag_ce.pipeline.admission import DatasetSplitMode, TrainingFramework  # noqa: TC001
from cadlag_ce.pipeline.types import (
    PipelineError,
    PipelineRunStatus,
    PredictiveMetrics,
    TrainingPipelineRequest,
    ValidationPipelineRequest,
)
from cadlag_sdk.labels import LabelSpec  # noqa: TC001

router = APIRouter(tags=["Pipeline"])
_PLAIN_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class TrainingPipelineSchema(RequestBody):
    model_name: str
    framework: TrainingFramework
    feature_set_definition_id: uuid.UUID
    trainer_module_path: str
    label: LabelSpec
    label_check_rows: int | None = None
    class_mapping: dict[int, str] | None = None
    dataset_id: uuid.UUID | None = None
    symbol: str | None = None
    interval: str | None = None
    dataset_version_id: uuid.UUID | None = None
    feature_set_version_id: uuid.UUID | None = None
    dataset_split_mode: DatasetSplitMode = "auto_ratio"
    train_start: dt.datetime | None = None
    train_end: dt.datetime | None = None
    val_start: dt.datetime | None = None
    val_end: dt.datetime | None = None
    validation_split: float = Field(default=0.2, ge=0.0, le=1.0)
    trainer_val_fraction: float = Field(default=0.1, strict=True)
    val_dataset_version_id: uuid.UUID | None = None
    val_feature_set_version_id: uuid.UUID | None = None
    ingestion_ref: str | None = None
    purge_gap_bars: int = Field(default=0, strict=True)
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    chain_validation: bool = False
    strategy_name: str | None = None
    adapter_class: str = "ThresholdStrategyAdapter"
    selected_params: dict[str, Any] | None = None
    timeframes: list[Int32] | None = None
    risk_profile_id: uuid.UUID | None = None
    fill_sim_config: FillSimConfig | None = None
    run_label: str | None = None
    experiment_id: uuid.UUID | None = None
    validation_config: dict[str, Any] | None = None


    @field_validator("train_end", mode="before")
    @classmethod
    def _end_of_a_plain_date(cls, value: object) -> object:
        if isinstance(value, str) and _PLAIN_DATE.fullmatch(value):
            return f"{value}T23:59:59Z"
        return value

    def to_request(self) -> TrainingPipelineRequest:
        return TrainingPipelineRequest(
            model_name=self.model_name,
            framework=self.framework,
            feature_set_definition_id=str(self.feature_set_definition_id),
            trainer_module_path=self.trainer_module_path,
            label=self.label,
            label_check_rows=self.label_check_rows,
            class_mapping=self.class_mapping,
            dataset_id=str(self.dataset_id) if self.dataset_id is not None else None,
            symbol=self.symbol,
            interval=self.interval,
            dataset_version_id=str(self.dataset_version_id) if self.dataset_version_id is not None else None,
            feature_set_version_id=str(self.feature_set_version_id)
            if self.feature_set_version_id is not None
            else None,
            dataset_split_mode=self.dataset_split_mode,
            train_start=self.train_start,
            train_end=self.train_end,
            val_start=self.val_start,
            val_end=self.val_end,
            validation_split=self.validation_split,
            trainer_val_fraction=self.trainer_val_fraction,
            val_dataset_version_id=str(self.val_dataset_version_id)
            if self.val_dataset_version_id is not None
            else None,
            val_feature_set_version_id=str(self.val_feature_set_version_id)
            if self.val_feature_set_version_id is not None
            else None,
            ingestion_ref=self.ingestion_ref,
            purge_gap_bars=self.purge_gap_bars,
            hyperparameters=self.hyperparameters,
            chain_validation=self.chain_validation,
            strategy_name=self.strategy_name,
            adapter_class=self.adapter_class,
            selected_params=self.selected_params,
            timeframes=self.timeframes,
            risk_profile_id=str(self.risk_profile_id) if self.risk_profile_id is not None else None,
            fill_sim_config=self.fill_sim_config,
            run_label=self.run_label,
            experiment_id=str(self.experiment_id) if self.experiment_id is not None else None,
            validation_config=self.validation_config,
        )


class ValidationPipelineSchema(RequestBody):
    model_version_id: uuid.UUID | None = None
    strategy_version_id: uuid.UUID | None = None
    strategy_name: str | None = None
    adapter_class: str | None = None
    selected_params: dict[str, Any] | None = None
    timeframes: list[Int32] | None = None
    dataset_version_id: uuid.UUID
    feature_set_version_id: uuid.UUID
    # A plain date reads as a time without a zone, which admission refuses.
    window_start: dt.datetime | None = None
    window_end: dt.datetime | None = None
    risk_profile_id: uuid.UUID | None = None
    fill_sim_config: FillSimConfig | None = None
    chained_predictive_metrics: PredictiveMetrics | None = None
    chained_label_set_version_id: uuid.UUID | None = None
    chained_experiment_id: uuid.UUID | None = None
    validation_config: dict[str, Any] | None = None
    run_label: str | None = None

    @field_validator("validation_config")
    @classmethod
    def _check_overrides(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            cls._reject_unknown_keys([(key,) for key in value if key not in CRITERIA])
            problems = criteria_problems(value)
            if problems:
                # Each error keeps its own key, which the 422 names.
                raise ValidationError.from_exception_data(
                    cls.__name__,
                    [
                        InitErrorDetails(
                            type=PydanticCustomError("validation_criterion", "{problem}", {"problem": problem}),
                            loc=(key,),
                            input=None,
                        )
                        for key, problem in problems
                    ],
                )
        return value

    def to_request(self) -> ValidationPipelineRequest:
        return ValidationPipelineRequest(
            model_version_id=str(self.model_version_id) if self.model_version_id is not None else None,
            strategy_version_id=str(self.strategy_version_id) if self.strategy_version_id is not None else None,
            strategy_name=self.strategy_name,
            adapter_class=self.adapter_class,
            selected_params=self.selected_params,
            timeframes=self.timeframes,
            dataset_version_id=str(self.dataset_version_id),
            feature_set_version_id=str(self.feature_set_version_id),
            window_start=self.window_start,
            window_end=self.window_end,
            risk_profile_id=str(self.risk_profile_id) if self.risk_profile_id is not None else None,
            fill_sim_config=self.fill_sim_config,
            chained_predictive_metrics=self.chained_predictive_metrics,
            chained_label_set_version_id=str(self.chained_label_set_version_id)
            if self.chained_label_set_version_id is not None
            else None,
            chained_experiment_id=str(self.chained_experiment_id) if self.chained_experiment_id is not None else None,
            validation_config=self.validation_config,
            run_label=self.run_label,
        )


class PredictionMaterializationRequest(RequestBody):
    model_version_id: uuid.UUID
    dataset_version_id: uuid.UUID
    feature_set_version_id: uuid.UUID | None = None
    start: dt.datetime
    end: dt.datetime
    symbol: str | None = None
    interval: str | None = None


class PipelineRunResponse(_RouteModel):
    id: uuid.UUID | str
    pipeline_type: str
    status: str
    feature_set_version_id: uuid.UUID | str | None = None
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


_ENDED_RUN_STATUSES = frozenset({"COMPLETED", "FAILED", "CANCELLED"})


def _orchestrator(request: Request) -> Any:
    orchestrator = getattr(request.app.state, "pipeline_orchestrator", None)
    if orchestrator is None:
        raise ResourceNotFoundError("Pipeline orchestrator is not initialized")
    return orchestrator


def _raise_not_found(exc: KeyError | PipelineError) -> NoReturn:
    raise ResourceNotFoundError(str(exc)) from exc


def _row_to_dict(row: Any) -> dict[str, Any]:
    if isinstance(row, dict):
        return row
    if hasattr(row, "keys"):
        keys = row.keys()
        return {str(key): row[key] for key in keys}
    return cast("dict[str, Any]", vars(row))


def _json_object(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        parsed = json.loads(value)
        return parsed if isinstance(parsed, dict) else None
    if isinstance(value, dict):
        return value
    return cast("dict[str, Any]", value)


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [entry for entry in value if isinstance(entry, str)]


def _run_warnings(payload: dict[str, Any], stages: list[dict[str, Any]]) -> list[str]:
    """Read a run's warnings from stored state: its result once ended, its stage logs while it runs."""

    if str(payload["status"]) in _ENDED_RUN_STATUSES:
        result = _json_object(payload.get("result_json", payload.get("result")))
        return _string_list(result.get("warnings")) if result is not None else []
    warnings: list[str] = []
    for stage in stages:
        output = _json_object(stage.get("output_json"))
        if output is not None:
            warnings.extend(_string_list(output.get("warnings")))
    return warnings


def _run_response(
    row: Any,
    *,
    stages: list[dict[str, Any]] | None = None,
    progress: float = 0.0,
    current_stage: str | None = None,
    warnings: list[str] | None = None,
) -> PipelineRunResponse:
    payload = _row_to_dict(row)
    return PipelineRunResponse(
        id=payload["id"],
        pipeline_type=str(payload["pipeline_type"]),
        status=str(payload["status"]),
        feature_set_version_id=payload.get("feature_set_version_id"),
        config=_json_object(payload.get("config_json", payload.get("config"))),
        result=_json_object(payload.get("result_json", payload.get("result"))),
        error=payload.get("error"),
        started_at=payload.get("started_at"),
        completed_at=payload.get("completed_at"),
        created_by=str(payload.get("created_by", "system")),
        created_at=payload.get("created_at"),
        updated_at=payload.get("updated_at"),
        stages=stages or [],
        progress=progress,
        current_stage=current_stage,
        warnings=_run_warnings(payload, stages or []) if warnings is None else warnings,
    )


async def _status_response(orchestrator: Any, run_id: str) -> PipelineRunResponse:
    status_payload: PipelineRunStatus = await orchestrator.get_status(run_id)
    return _run_response(
        status_payload.run,
        stages=[_row_to_dict(stage) for stage in status_payload.stages],
        progress=status_payload.progress,
        current_stage=status_payload.current_stage,
    )


@router.post("/training", response_model=PipelineRunResponse, status_code=status.HTTP_202_ACCEPTED)
async def start_training_pipeline(schema: TrainingPipelineSchema, request: Request) -> PipelineRunResponse:
    orchestrator = _orchestrator(request)
    run_id = await orchestrator.start_training(schema.to_request())
    try:
        return await _status_response(orchestrator, str(run_id))
    except (KeyError, PipelineError) as exc:
        _raise_not_found(exc)


@router.post("/validation", response_model=PipelineRunResponse, status_code=status.HTTP_202_ACCEPTED)
async def start_validation_pipeline(schema: ValidationPipelineSchema, request: Request) -> PipelineRunResponse:
    orchestrator = _orchestrator(request)
    run_id = await orchestrator.start_validation(schema.to_request())
    try:
        return await _status_response(orchestrator, str(run_id))
    except (KeyError, PipelineError) as exc:
        _raise_not_found(exc)


@router.get("/runs", response_model=list[PipelineRunResponse])
async def list_runs(
    request: Request,
    status: str | None = None,
    pipeline_type: str | None = None,
    limit: PageBound = 100,
    offset: PageBound = 0,
) -> list[PipelineRunResponse]:
    orchestrator = _orchestrator(request)
    runs = await orchestrator.list_runs(status=status, pipeline_type=pipeline_type, limit=limit, offset=offset)
    payloads = [_row_to_dict(run) for run in runs]
    # An ended run keeps its warnings in its result; the runs still in progress share one stage-log query.
    in_progress = [str(payload["id"]) for payload in payloads if str(payload["status"]) not in _ENDED_RUN_STATUSES]
    stage_warnings: dict[str, list[str]] = await orchestrator.stage_warnings(in_progress) if in_progress else {}
    return [
        _run_response(
            payload,
            warnings=None
            if str(payload["status"]) in _ENDED_RUN_STATUSES
            else stage_warnings.get(str(payload["id"]), []),
        )
        for payload in payloads
    ]


@router.get("/runs/{run_id}", response_model=PipelineRunResponse)
async def get_run(run_id: uuid.UUID, request: Request) -> PipelineRunResponse:
    try:
        return await _status_response(_orchestrator(request), str(run_id))
    except (KeyError, PipelineError) as exc:
        _raise_not_found(exc)


@router.post("/runs/{run_id}/cancel", response_model=PipelineRunResponse)
async def cancel_run(run_id: uuid.UUID, request: Request) -> PipelineRunResponse:
    orchestrator = _orchestrator(request)
    try:
        cancelled = await orchestrator.cancel_run(str(run_id))
        if not cancelled:
            raise ResourceNotFoundError(f"Pipeline run not found: {run_id}")
        return await _status_response(orchestrator, str(run_id))
    except (KeyError, PipelineError) as exc:
        _raise_not_found(exc)


@router.post("/predictions/materialize", response_model=PipelineRunResponse, status_code=status.HTTP_202_ACCEPTED)
async def materialize_predictions(schema: PredictionMaterializationRequest, request: Request) -> PipelineRunResponse:
    orchestrator = _orchestrator(request)
    run_id = await orchestrator.materialize_predictions(
        str(schema.model_version_id),
        str(schema.dataset_version_id),
        str(schema.feature_set_version_id) if schema.feature_set_version_id is not None else None,
        schema.start,
        schema.end,
        symbol=schema.symbol,
        interval=schema.interval,
    )
    try:
        return await _status_response(orchestrator, str(run_id))
    except (KeyError, PipelineError) as exc:
        _raise_not_found(exc)
