# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Capability gating decorator for the Cadlag open-core system."""




from __future__ import annotations

import functools
import json
from typing import TYPE_CHECKING, Any, ParamSpec, TypeVar

from fastapi import Request, WebSocket

from cadlag_ce.core.exceptions import LicenseValidationError, ProFeatureRequiredError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from cadlag_ce.core.extensions import ExtensionRegistry

__all__ = ["ProFeatureRequiredError", "require_capability", "require_ws_capability"]

P = ParamSpec("P")
R = TypeVar("R")
_WS_CLOSE_REASON_BYTE_LIMIT = 123


def _extension_registry_from_state(state: Any) -> ExtensionRegistry | None:
    return getattr(state, "extension_registry", None)


def require_capability(
    capability_key: str,
) -> Callable[[Callable[P, Awaitable[R]]], Callable[P, Awaitable[R]]]:
    """Decorator factory that gates a FastAPI route on a Pro capability.

    The decorated route must accept ``request: Request`` as a parameter so
    that the decorator can reach ``request.app.state.extension_registry``.

    If the registered ``ExtensionRegistry`` does not provide *capability_key*,
    raises ``ProFeatureRequiredError``, which the app exception handler
    converts to HTTP 402.

    Usage::

        @router.post("/deployments/")
        @require_capability("live_multi_chain")
        async def create_deployment(request: Request, body: ...) -> ...:
            ...
    """

    def decorator(
        func: Callable[P, Awaitable[R]],
    ) -> Callable[P, Awaitable[R]]:
        @functools.wraps(func)
        async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            # FastAPI injects 'request' by name when the original function
            # declares it (functools.wraps preserves __wrapped__ which FastAPI
            # follows via inspect.signature to discover dependencies).
            request: Request | None = kwargs.get("request")  # type: ignore[assignment]
            if not isinstance(request, Request):
                # Fallback: scan positional args.
                request = next(
                    (a for a in args if isinstance(a, Request)),
                    None,
                )

            registry = _extension_registry_from_state(request.app.state) if request is not None else None
            if registry is None or not registry.has_capability(capability_key):
                raise ProFeatureRequiredError(capability=capability_key)

            return await func(*args, **kwargs)

        return wrapper

    return decorator


async def require_ws_capability(websocket: WebSocket, capability_key: str) -> bool:
    """Gate a WebSocket endpoint on a Pro capability.

    Returns ``True`` when the capability is available. When unavailable, the
    helper accepts the socket, sends a ``4020`` close frame with a structured
    JSON reason, and returns ``False`` so the endpoint can stop immediately.
    """

    registry = _extension_registry_from_state(websocket.app.state)
    if registry is not None and registry.has_capability(capability_key):
        try:
            registry.get_license_guard().require_capabilities(frozenset({capability_key}))
        except LicenseValidationError as exc:
            await _close_ws_pro_required(websocket, capability_key, detail=str(exc))
            return False
        return True

    await _close_ws_pro_required(websocket, capability_key)
    return False


async def _close_ws_pro_required(
    websocket: WebSocket,
    capability_key: str,
    *,
    detail: str | None = None,
) -> None:
    await websocket.accept()
    await websocket.close(
        code=4020,
        reason=_serialize_ws_pro_required_reason(capability_key, detail=detail),
    )


def _serialize_ws_pro_required_reason(
    capability_key: str,
    *,
    detail: str | None = None,
) -> str:
    error = ProFeatureRequiredError(capability=capability_key)
    payload = {
        "error": "ProFeatureRequired",
        "capability": error.capability,
    }
    base_reason = json.dumps(payload, separators=(",", ":"))
    if not detail:
        return base_reason

    best_reason: str | None = None
    low = 1
    high = len(detail)
    while low <= high:
        midpoint = (low + high) // 2
        payload_with_detail = {**payload, "detail": detail[:midpoint]}
        reason = json.dumps(payload_with_detail, separators=(",", ":"))
        if len(reason.encode("utf-8")) <= _WS_CLOSE_REASON_BYTE_LIMIT:
            best_reason = reason
            low = midpoint + 1
        else:
            high = midpoint - 1

    return best_reason or base_reason
