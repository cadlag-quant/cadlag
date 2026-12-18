# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Strategy route SDK client."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

from cadlag_sdk.client._parameter_files import resolve_selected_params, with_selected_params
from cadlag_sdk.client.models.strategies import StrategyVersionResponse, VersionBindingsResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

if TYPE_CHECKING:
    import os
    from collections.abc import Mapping

_BASE = "/api/v1/strategies"


class StrategiesClient(_SyncModuleClient):
    def register(self, **payload: Any) -> StrategyVersionResponse:
        """Register a strategy version.

        The keyword arguments are the registration request. ``selected_params`` takes a mapping, ``None``,
        or the path of a JSON file whose object is sent; see ``update_params()``.
        """
        return self._model("POST", f"{_BASE}/", StrategyVersionResponse, json=with_selected_params(payload))

    def get(self, strategy_id: str) -> StrategyVersionResponse:
        return self._model("GET", f"{_BASE}/{strategy_id}", StrategyVersionResponse)

    def list(
        self, status: str | None = None, symbol: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[StrategyVersionResponse]:
        return self._model_list(
            "GET",
            f"{_BASE}/",
            StrategyVersionResponse,
            params=_params(status=status, symbol=symbol, limit=limit, offset=offset),
        )

    def update_status(
        self, strategy_id: str, status: str, reason: str = "", validated_bindings_id: str | None = None
    ) -> StrategyVersionResponse:
        return self._model(
            "PATCH",
            f"{_BASE}/{strategy_id}/status",
            StrategyVersionResponse,
            json=_params(status=status, reason=reason, validated_bindings_id=validated_bindings_id),
        )

    def update_allocation(self, strategy_id: str, allocation: dict[str, Any]) -> StrategyVersionResponse:
        return self._model(
            "PUT", f"{_BASE}/{strategy_id}/allocation", StrategyVersionResponse, json={"allocation": allocation}
        )

    def update_params(
        self, strategy_id: str, params: Mapping[str, Any] | str | os.PathLike[str] | None
    ) -> StrategyVersionResponse:
        """Update selected parameters; a ``UserWarning`` reports each warning the platform returns.

        ``params`` is a mapping, sent as values; ``None``, sent as null; or the path of a JSON file
        (a ``str`` or ``os.PathLike``, relative to the working directory) whose top-level object is
        sent. The platform never receives the path. ``ValidationError`` is raised, before any request,
        when the file cannot be read, is not valid JSON or holds something other than an object; its
        message names the path and the cause.
        """
        response = self._model(
            "PUT",
            f"{_BASE}/{strategy_id}/params",
            StrategyVersionResponse,
            json={"selected_params": resolve_selected_params(params)},
        )
        return _warn(response)

    def get_bindings(self, strategy_id: str) -> VersionBindingsResponse:
        return self._model("GET", f"{_BASE}/{strategy_id}/bindings", VersionBindingsResponse)


class AsyncStrategiesClient(_AsyncModuleClient):
    async def register(self, **payload: Any) -> StrategyVersionResponse:
        """Register a strategy version; see ``StrategiesClient.register``."""
        return await self._model("POST", f"{_BASE}/", StrategyVersionResponse, json=with_selected_params(payload))

    async def get(self, strategy_id: str) -> StrategyVersionResponse:
        return await self._model("GET", f"{_BASE}/{strategy_id}", StrategyVersionResponse)

    async def list(
        self, status: str | None = None, symbol: str | None = None, limit: int = 50, offset: int = 0
    ) -> list[StrategyVersionResponse]:
        return await self._model_list(
            "GET",
            f"{_BASE}/",
            StrategyVersionResponse,
            params=_params(status=status, symbol=symbol, limit=limit, offset=offset),
        )

    async def update_status(
        self, strategy_id: str, status: str, reason: str = "", validated_bindings_id: str | None = None
    ) -> StrategyVersionResponse:
        return await self._model(
            "PATCH",
            f"{_BASE}/{strategy_id}/status",
            StrategyVersionResponse,
            json=_params(status=status, reason=reason, validated_bindings_id=validated_bindings_id),
        )

    async def update_allocation(self, strategy_id: str, allocation: dict[str, Any]) -> StrategyVersionResponse:
        return await self._model(
            "PUT", f"{_BASE}/{strategy_id}/allocation", StrategyVersionResponse, json={"allocation": allocation}
        )

    async def update_params(
        self, strategy_id: str, params: Mapping[str, Any] | str | os.PathLike[str] | None
    ) -> StrategyVersionResponse:
        """Update selected parameters; see ``StrategiesClient.update_params``.

        A parameter file is read before the first await.
        """
        response = await self._model(
            "PUT",
            f"{_BASE}/{strategy_id}/params",
            StrategyVersionResponse,
            json={"selected_params": resolve_selected_params(params)},
        )
        return _warn(response)

    async def get_bindings(self, strategy_id: str) -> VersionBindingsResponse:
        return await self._model("GET", f"{_BASE}/{strategy_id}/bindings", VersionBindingsResponse)


def _warn(response: StrategyVersionResponse) -> StrategyVersionResponse:
    for message in response.warnings:
        warnings.warn(message, UserWarning, stacklevel=3)
    return response


__all__ = ["AsyncStrategiesClient", "StrategiesClient"]
