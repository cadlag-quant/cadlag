# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Risk route SDK client."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.client.models.risk import RiskProfileResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _SyncModuleClient

_BASE = "/api/v1/risk/profiles"


class RiskClient(_SyncModuleClient):
    def create_profile(self, **payload: Any) -> RiskProfileResponse:
        return self._model("POST", _BASE, RiskProfileResponse, json=payload)

    def list_profiles(self, active_only: bool = True) -> list[RiskProfileResponse]:
        return self._model_list("GET", _BASE, RiskProfileResponse, params={"active_only": active_only})

    def get_profile(self, profile_id: str) -> RiskProfileResponse:
        return self._model("GET", f"{_BASE}/{profile_id}", RiskProfileResponse)

    def update_profile(self, profile_id: str, **payload: Any) -> RiskProfileResponse:
        return self._model("PUT", f"{_BASE}/{profile_id}", RiskProfileResponse, json=payload)


class AsyncRiskClient(_AsyncModuleClient):
    async def create_profile(self, **payload: Any) -> RiskProfileResponse:
        return await self._model("POST", _BASE, RiskProfileResponse, json=payload)

    async def list_profiles(self, active_only: bool = True) -> list[RiskProfileResponse]:
        return await self._model_list("GET", _BASE, RiskProfileResponse, params={"active_only": active_only})

    async def get_profile(self, profile_id: str) -> RiskProfileResponse:
        return await self._model("GET", f"{_BASE}/{profile_id}", RiskProfileResponse)

    async def update_profile(self, profile_id: str, **payload: Any) -> RiskProfileResponse:
        return await self._model("PUT", f"{_BASE}/{profile_id}", RiskProfileResponse, json=payload)


__all__ = ["AsyncRiskClient", "RiskClient"]
