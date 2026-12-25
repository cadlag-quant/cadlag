# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

from __future__ import annotations

import math
from collections import deque
from contextlib import suppress
from typing import Annotated, Any, NoReturn, TypeVar

from fastapi import Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.requests import HTTPConnection  # noqa: TC002 - FastAPI resolves the annotation at runtime
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cadlag_ce.api.safe_start import refuse_in_safe_start
from cadlag_ce.core.exceptions import ConflictError, ResourceNotFoundError

_T = TypeVar("_T")

# A list's limit or offset goes into SQL as a 64-bit integer, so a value outside these bounds is refused.
PageBound = Annotated[int, Query(ge=0, le=2**63 - 1)]
# An integer that a 32-bit column stores.
Int32 = Annotated[int, Field(ge=-(2**31), le=2**31 - 1)]
# How deep a request body may nest, the body itself being the first level. A response cannot be written from about 255.
MAX_BODY_LEVELS = 100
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

    model_config = ConfigDict(from_attributes=True, extra="forbid", allow_inf_nan=False)

    @classmethod
    def _reject_unknown_keys(cls, paths: list[tuple[str, ...]]) -> None:
        # Pydantic prefixes these relative paths with the field being validated.
        if paths:
            raise ValidationError.from_exception_data(
                cls.__name__, [{"type": "extra_forbidden", "loc": path, "input": None} for path in paths]
            )


def _storage_problem(value: Any) -> str | None:
    if isinstance(value, float) and not math.isfinite(value):
        return "a number must be finite"
    if isinstance(value, str):
        if "\x00" in value:
            return "text must not hold a NUL character"
        try:
            value.encode()
        except UnicodeEncodeError:
            return "text must not hold an unpaired surrogate"
    return None


async def refuse_unstorable_values(connection: HTTPConnection) -> None:
    """Refuse a request with a value that cannot be stored or read back, before its handler runs.

    That is a NUL character or an unpaired surrogate in any text, a number that is not finite, and a
    body nested deeper than ``MAX_BODY_LEVELS``.
    """
    if not isinstance(connection, Request):
        return
    route = connection.scope["route"]
    # The safe start refusal comes before every other check of a request.
    if any(dependency.dependency is refuse_in_safe_start for dependency in route.dependencies):
        refuse_in_safe_start(connection)
    pending: deque[tuple[tuple[str | int, ...], Any]] = deque()
    pending.extend((("path", name), value) for name, value in connection.path_params.items())
    pending.extend((("query", name), value) for name, value in connection.query_params.multi_items())
    if route.body_field is not None and await connection.body():
        # A body that is not JSON is refused by the route's own validation.
        with suppress(ValueError, RecursionError):
            pending.append((("body",), await connection.json()))
    errors: dict[tuple[str | int, ...], dict[str, Any]] = {}
    while pending:
        location, value = pending.popleft()
        if len(location) > MAX_BODY_LEVELS and isinstance(value, dict | list):
            # Only the body's field is named, because the whole path would be as long as the nesting.
            location, value = location[:2], None
            errors[location] = {
                "type": "value_error",
                "loc": location,
                "msg": f"a request body must not nest deeper than {MAX_BODY_LEVELS} levels",
            }
        problem = _storage_problem(value)
        if isinstance(value, dict):
            for key, item in value.items():
                if key_problem := _storage_problem(key):
                    # The key is left out of the location, because a response cannot encode every such key.
                    problem = f"a field name is not valid: {key_problem}"
                else:
                    pending.append(((*location, key), item))
        elif isinstance(value, list):
            pending.extend(((*location, index), item) for index, item in enumerate(value))
        if problem:
            errors[location] = {"type": "value_error", "loc": location, "msg": problem}
    if errors:
        raise RequestValidationError(list(errors.values()))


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
