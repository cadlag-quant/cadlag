# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Configuration API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from cadlag_ce.api.routes import ensure_module

router = APIRouter(tags=["Config"])


class _RouteModel(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class ConfigResponse(_RouteModel):
    config: dict[str, Any]


class ConfigValueResponse(_RouteModel):
    key_path: str
    value: Any


def _config_service(request: Request) -> Any:
    return ensure_module(request.app.state.registry.config, "Config service")


@router.get("", response_model=ConfigResponse)
async def get_config(request: Request) -> ConfigResponse:
    return ConfigResponse(config=await _config_service(request).get_config())


@router.get("/{key_path:path}", response_model=ConfigValueResponse)
async def get_config_value(key_path: str, request: Request) -> ConfigValueResponse:
    return ConfigValueResponse(key_path=key_path, value=await _config_service(request).get_value(key_path))
