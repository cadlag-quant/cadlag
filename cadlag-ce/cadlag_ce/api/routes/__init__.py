# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

from __future__ import annotations

from typing import Annotated, NoReturn, TypeVar

from fastapi import Query
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, ConfigDict, ValidationError

from cadlag_ce.core.exceptions import ConflictError, ResourceNotFoundError

_T = TypeVar("_T")

# A list's limit or offset goes into SQL as a 64-bit integer, so a value outside these bounds is refused.
PageBound = Annotated[int, Query(ge=0, le=2**63 - 1)]
# The audit list caps its own limit, so only a negative one is refused.
AuditPageBound = Annotated[int, Query(ge=0)]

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


class RequestBody(BaseModel):
    """A typed request must account for every field the caller supplies."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    @classmethod
    def _reject_unknown_keys(cls, paths: list[tuple[str, ...]]) -> None:
        # Pydantic prefixes these relative paths with the field being validated.
        if paths:
            raise ValidationError.from_exception_data(
                cls.__name__, [{"type": "extra_forbidden", "loc": path, "input": None} for path in paths]
            )


def nested_request_error(field: str, error: ValidationError) -> RequestValidationError:
    """Locate a registry's schema errors under the corresponding request field."""
    return RequestValidationError([{**item, "loc": ("body", field, *item["loc"])} for item in error.errors()])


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
