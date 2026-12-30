# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Deployment route response models."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field

from cadlag_sdk.client.models import SDKModel


class DeploymentChainResponse(SDKModel):
    chain_id: str
    strategy_version_id: str | None = None
    session_id: str | None = None
    status: str
    status_reason: str | None = None
    initial_cash: float | None = None
    warnings: list[str] = Field(default_factory=list)


class DeploymentResponse(SDKModel):
    id: str
    mode: str
    status: str
    status_reason: str | None = None
    deployment_type: Literal["single", "multi"]
    chain_count: int
    broker: str | None = None
    chains: list[DeploymentChainResponse]
    created_at: Any | None = None
    updated_at: Any | None = None


__all__ = ["DeploymentChainResponse", "DeploymentResponse"]
