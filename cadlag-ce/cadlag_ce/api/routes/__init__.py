# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

from __future__ import annotations

from typing import NoReturn, TypeVar

from cadlag_ce.core.exceptions import ConflictError, ResourceNotFoundError

_T = TypeVar("_T")

ROUTE_MODULES = (
    "audit",
    "backtest",
    "brokers",
    "capabilities",
    "config",
    "data",
    "datasets",
    "deployments",
    "experiments",
    "feature_sets",
    "health",
    "label_sets",
    "live",
    "models",
    "pipeline",
    "risk",
    "strategies",
    "validation",
)


def ensure_module(module: _T | None, name: str) -> _T:
    if module is None:
        raise ResourceNotFoundError(f"{name} is not initialized")
    return module


def raise_registry_error(exc: Exception, *, not_found: bool | None = None) -> NoReturn:
    message = str(exc)
    message_lower = message.lower()
    if not_found is True or (not_found is None and "not found" in message_lower):
        raise ResourceNotFoundError(message) from exc
    raise ConflictError(message) from exc
