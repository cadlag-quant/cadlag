# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Model registry API routes."""

from __future__ import annotations

import json
from typing import Any, cast
from uuid import UUID

from fastapi import APIRouter, Request, status
from pydantic import BaseModel, ConfigDict, ValidationError

from cadlag_ce.api.routes import PageBound, RequestBody, nested_request_error, raise_registry_error
from cadlag_ce.core.domain import ModelConfigJson
from cadlag_ce.core.exceptions import InvalidStateError, ResourceNotFoundError
from cadlag_ce.registry.model_registry import InvalidTransitionError, ModelArtifact, ModelFilters, RegisterModelRequest

router = APIRouter(tags=["Models"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class RegisterModelSchema(RequestBody):
    model_name: str | None = None
    version_tag: str
    framework: str
    model_path: str
    model_file: str | None = None
    config_json: dict[str, Any]
    feature_hash: str | None = None
    model_hash: str | None = None
    metadata: dict[str, Any] | None = None

    def to_request(self) -> RegisterModelRequest:
        return RegisterModelRequest(**self.model_dump())


class UpdateStatusSchema(RequestBody):
    status: str
    reason: str = ""


class CompareFeatureSchema(RequestBody):
    model_id_a: UUID
    model_id_b: UUID


class ModelArtifactResponse(_RouteModel):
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


class ModelConfigResponse(_RouteModel):
    model_id: str
    config_json: dict[str, Any]


class ModelSignatureResponse(_RouteModel):
    id: str
    model_id: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    compatible_adapters: list[str] | None = None
    created_at: str | None = None


class FeatureComparisonResponse(_RouteModel):
    compatible: bool
    model_a_id: str
    model_b_id: str
    feature_hash_a: str
    feature_hash_b: str


def _model_registry(request: Request) -> Any:
    return request.app.state.registry.model


@router.post("/", response_model=ModelArtifactResponse, status_code=status.HTTP_201_CREATED)
async def register_model(schema: RegisterModelSchema, request: Request) -> ModelArtifact:
    try:
        return cast("ModelArtifact", await _model_registry(request).register(schema.to_request()))
    except FileNotFoundError as exc:
        raise_registry_error(exc, not_found=False)
    except ValueError as exc:
        # Registration retains the caller's full config and validates it against the model schema.
        cause = exc.__cause__
        if isinstance(cause, ValidationError) and cause.title == ModelConfigJson.__name__:
            raise nested_request_error("config_json", cause) from exc
        raise_registry_error(exc)


@router.get("/", response_model=list[ModelArtifactResponse])
async def list_models(
    request: Request,
    status: str | None = None,
    framework: str | None = None,
    version_tag: str | None = None,
    limit: PageBound = 50,
    offset: PageBound = 0,
) -> list[ModelArtifact]:
    filters = ModelFilters(status=status, framework=framework, version_tag=version_tag)
    return cast("list[ModelArtifact]", await _model_registry(request).list(filters, limit=limit, offset=offset))


@router.get("/orphaned", response_model=list[ModelArtifactResponse])
async def list_orphaned_models(request: Request) -> list[ModelArtifact]:
    return cast("list[ModelArtifact]", await _model_registry(request).find_orphaned())


@router.post("/compare-features", response_model=FeatureComparisonResponse)
async def compare_features(schema: CompareFeatureSchema, request: Request) -> Any:
    try:
        return await _model_registry(request).check_feature_compatibility(
            str(schema.model_id_a), str(schema.model_id_b)
        )
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.get("/{model_id}", response_model=ModelArtifactResponse)
async def get_model(model_id: UUID, request: Request) -> ModelArtifact:
    try:
        return cast("ModelArtifact", await _model_registry(request).get(str(model_id)))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)


@router.patch("/{model_id}/status", response_model=ModelArtifactResponse)
async def update_model_status(model_id: UUID, schema: UpdateStatusSchema, request: Request) -> ModelArtifact:
    try:
        return cast(
            "ModelArtifact",
            await _model_registry(request).update_status(str(model_id), schema.status, reason=schema.reason),
        )
    except InvalidTransitionError as exc:
        raise InvalidStateError(str(exc)) from exc
    except ValueError as exc:
        raise_registry_error(exc)


@router.get("/{model_id}/config", response_model=ModelConfigResponse)
async def get_model_config(model_id: UUID, request: Request) -> ModelConfigResponse:
    try:
        config_json = await _model_registry(request).get_config(str(model_id))
    except ValueError as exc:
        raise_registry_error(exc, not_found=True)
    validated = ModelConfigJson.model_validate(config_json)
    return ModelConfigResponse(model_id=str(model_id), config_json=validated.model_dump(mode="json"))


@router.get("/{model_id}/signature", response_model=ModelSignatureResponse)
async def get_model_signature(model_id: UUID, request: Request) -> ModelSignatureResponse:
    return await _load_signature(_model_registry(request), str(model_id))


async def _load_signature(model_registry: Any, model_id: str) -> ModelSignatureResponse:
    method = getattr(model_registry, "get_signature", None)
    if method is not None:
        try:
            signature = await method(model_id)
        except ValueError as exc:
            raise_registry_error(exc, not_found=True)
        return ModelSignatureResponse.model_validate(signature)

    pool = getattr(model_registry, "pool", None)
    if pool is None:
        raise ResourceNotFoundError(f"Model signature for '{model_id}' not found")
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT * FROM model_signatures WHERE model_id = $1::uuid",
            UUID(model_id),
        )
    if row is None:
        raise ResourceNotFoundError(f"Model signature for '{model_id}' not found")
    return ModelSignatureResponse(
        id=str(row["id"]),
        model_id=str(row["model_id"]),
        input_schema=_decode_json(row["input_schema"]),
        output_schema=_decode_json(row["output_schema"]),
        compatible_adapters=list(row["compatible_adapters"]) if row["compatible_adapters"] is not None else None,
        created_at=str(row["created_at"]) if row["created_at"] is not None else None,
    )


def _decode_json(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        loaded = json.loads(value)
        return loaded if isinstance(loaded, dict) else {}
    if isinstance(value, dict):
        return {str(key): item for key, item in value.items()}
    return {}
