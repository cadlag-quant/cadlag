# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Live session route SDK client."""

from __future__ import annotations

import warnings
from typing import Any

from cadlag_sdk.client.models.live import (
    FillResponse,
    LiveMetricsResponse,
    LiveSessionResponse,
    OrderResponse,
    PositionResponse,
)
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/live"


class LiveClient(_SyncModuleClient):
    """Client for the live session routes.

    ``resume()`` raises one ``UserWarning`` per entry of the response's ``warnings``, a move to another
    validated run included. ``list_sessions()``, ``get_session()``, ``pause()`` and ``close_positions()``
    raise none.
    """

    def list_sessions(
        self,
        deployment_id: str | None = None,
        status: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[LiveSessionResponse]:
        return self._model_list(
            "GET",
            f"{_BASE}/sessions",
            LiveSessionResponse,
            params=_params(deployment_id=deployment_id, status=status, mode=mode, limit=limit, offset=offset),
        )

    def get_session(self, session_id: str) -> LiveSessionResponse:
        return self._model("GET", f"{_BASE}/sessions/{session_id}", LiveSessionResponse)

    def get_positions(self, session_id: str) -> list[PositionResponse]:
        return self._model_list("GET", f"{_BASE}/sessions/{session_id}/positions", PositionResponse)

    def get_metrics(self, session_id: str) -> LiveMetricsResponse:
        return self._model("GET", f"{_BASE}/sessions/{session_id}/metrics", LiveMetricsResponse)

    def get_orders(self, session_id: str) -> list[OrderResponse]:
        return self._model_list("GET", f"{_BASE}/sessions/{session_id}/orders", OrderResponse)

    def get_fills(self, session_id: str) -> list[FillResponse]:
        return self._model_list("GET", f"{_BASE}/sessions/{session_id}/fills", FillResponse)

    def pause(self, session_id: str) -> LiveSessionResponse:
        return self._model("POST", f"{_BASE}/sessions/{session_id}/pause", LiveSessionResponse)

    def close_positions(self, session_id: str, read_timeout: float | None = None) -> LiveSessionResponse:
        """Close the broker positions and cancel the open orders of a live session left in ``ERROR``.

        The session stays ``ERROR``. The platform waits up to 10 seconds per session for the broker, so
        ``read_timeout`` (seconds) replaces the configured read timeout for this call. It is a POST, so a
        timeout after the request may have been sent is not retried and raises ``TimeoutError``: the
        outcome is unknown, so read the session again before repeating the call. ``NotFoundError`` (404)
        is raised for an unknown session; ``ConflictError`` (409) for a session that has a running chain,
        is not in ``ERROR`` or is a paper session, for another broker account than the session's, and for a
        close-out the broker refuses (a cancel it refuses, a rejected closing order, a closing order
        unfilled after the wait, or a shortfall at the broker on a symbol that another session of the
        deployment trades). A retry clears the first refusals once the broker answers, and the shortfall
        once the other session's fills are recorded.
        """
        return self._model(
            "POST",
            f"{_BASE}/sessions/{session_id}/close-positions",
            LiveSessionResponse,
            **_read_timeout_kwargs(read_timeout),
        )

    def resume(self, session_id: str, params_revision: int | None = None) -> LiveSessionResponse:
        """Resume a paused session; a ``UserWarning`` reports each warning the platform returns.

        Without ``params_revision`` the session keeps its own revision and values. Naming the strategy
        version's current revision switches the session to it. ``ConflictError`` (409) is raised for any
        other revision, the session's own included, and for a session whose chain runs and is not paused;
        ``NotFoundError`` (404) for a session with no running chain; ``ValidationError`` (422) for
        anything else that refuses a start. An input that changes during the resume refuses it with 422,
        or with 409 when the named revision is no longer current, and the session stays paused: read the
        strategy again and retry.
        """
        return _warn_session(
            self._model(
                "POST", f"{_BASE}/sessions/{session_id}/resume", LiveSessionResponse, **_resume_body(params_revision)
            )
        )


class AsyncLiveClient(_AsyncModuleClient):
    """Async client for the live session routes; its warning rule is that of ``LiveClient``."""

    async def list_sessions(
        self,
        deployment_id: str | None = None,
        status: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[LiveSessionResponse]:
        return await self._model_list(
            "GET",
            f"{_BASE}/sessions",
            LiveSessionResponse,
            params=_params(deployment_id=deployment_id, status=status, mode=mode, limit=limit, offset=offset),
        )

    async def get_session(self, session_id: str) -> LiveSessionResponse:
        return await self._model("GET", f"{_BASE}/sessions/{session_id}", LiveSessionResponse)

    async def get_positions(self, session_id: str) -> list[PositionResponse]:
        return await self._model_list("GET", f"{_BASE}/sessions/{session_id}/positions", PositionResponse)

    async def get_metrics(self, session_id: str) -> LiveMetricsResponse:
        return await self._model("GET", f"{_BASE}/sessions/{session_id}/metrics", LiveMetricsResponse)

    async def get_orders(self, session_id: str) -> list[OrderResponse]:
        return await self._model_list("GET", f"{_BASE}/sessions/{session_id}/orders", OrderResponse)

    async def get_fills(self, session_id: str) -> list[FillResponse]:
        return await self._model_list("GET", f"{_BASE}/sessions/{session_id}/fills", FillResponse)

    async def pause(self, session_id: str) -> LiveSessionResponse:
        return await self._model("POST", f"{_BASE}/sessions/{session_id}/pause", LiveSessionResponse)

    async def close_positions(self, session_id: str, read_timeout: float | None = None) -> LiveSessionResponse:
        """Close the positions of a live session left in ``ERROR``; see ``LiveClient.close_positions``."""
        return await self._model(
            "POST",
            f"{_BASE}/sessions/{session_id}/close-positions",
            LiveSessionResponse,
            **_read_timeout_kwargs(read_timeout),
        )

    async def resume(self, session_id: str, params_revision: int | None = None) -> LiveSessionResponse:
        """Resume a paused session; see ``LiveClient.resume``."""
        return _warn_session(
            await self._model(
                "POST", f"{_BASE}/sessions/{session_id}/resume", LiveSessionResponse, **_resume_body(params_revision)
            )
        )


def _read_timeout_kwargs(read_timeout: float | None) -> dict[str, Any]:
    return {} if read_timeout is None else {"read_timeout": read_timeout}


def _resume_body(params_revision: int | None) -> dict[str, Any]:
    # A revision of 0 is a revision: only None sends no body.
    return {} if params_revision is None else {"json": {"params_revision": params_revision}}


def _warn_session(response: LiveSessionResponse) -> LiveSessionResponse:
    for message in response.warnings:
        warnings.warn(message, UserWarning, stacklevel=3)
    return response


__all__ = ["AsyncLiveClient", "LiveClient"]
