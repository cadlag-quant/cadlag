# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Config route SDK client."""

from __future__ import annotations

from cadlag_sdk.client.models.config import ConfigResponse, ConfigValueResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _SyncModuleClient

_BASE = "/api/v1/config"


class ConfigClient(_SyncModuleClient):
    def get_config(self) -> ConfigResponse:
        return self._model("GET", _BASE, ConfigResponse)

    def get_value(self, key_path: str) -> ConfigValueResponse:
        return self._model("GET", f"{_BASE}/{key_path}", ConfigValueResponse)


class AsyncConfigClient(_AsyncModuleClient):
    async def get_config(self) -> ConfigResponse:
        return await self._model("GET", _BASE, ConfigResponse)

    async def get_value(self, key_path: str) -> ConfigValueResponse:
        return await self._model("GET", f"{_BASE}/{key_path}", ConfigValueResponse)


__all__ = ["AsyncConfigClient", "ConfigClient"]
