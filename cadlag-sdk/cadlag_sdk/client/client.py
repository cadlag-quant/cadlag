# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Cadlag platform clients.

``CadlagClient`` is the sync-default public client for SDK consumers.
``AsyncCadlagClient`` is the explicit async opt-in client.  Module
sub-clients share the root client's transport so SDK workflows keep a single
connection lifecycle.  Future WebSocket helpers surface Pro-gated close code
``4020`` through the same Pro feature error path used by HTTP 402 responses.
"""

from __future__ import annotations

from functools import cached_property
from typing import Any

import structlog

from cadlag_sdk.client._transport import AsyncTransport, SyncTransport
from cadlag_sdk.client.config import ClientConfig
from cadlag_sdk.client.modules import (
    AsyncAuditClient,
    AsyncBacktestClient,
    AsyncConfigClient,
    AsyncDataClient,
    AsyncDatasetsClient,
    AsyncDeploymentsClient,
    AsyncExperimentsClient,
    AsyncFeatureSetsClient,
    AsyncLabelSetsClient,
    AsyncLiveClient,
    AsyncModelsClient,
    AsyncPipelineClient,
    AsyncRiskClient,
    AsyncStrategiesClient,
    AsyncValidationClient,
    AuditClient,
    BacktestClient,
    ConfigClient,
    DataClient,
    DatasetsClient,
    DeploymentsClient,
    ExperimentsClient,
    FeatureSetsClient,
    LabelSetsClient,
    LiveClient,
    ModelsClient,
    PipelineClient,
    RiskClient,
    StrategiesClient,
    ValidationClient,
)

logger = structlog.get_logger(__name__)

_HEALTH_PATH = "/api/v1/health"


class CadlagClient:
    """Sync-default client for the Cadlag REST API.

    Usage::

        with CadlagClient(base_url="http://localhost:8000") as client:
            health = client.health()

    Args:
        base_url: Platform base URL.  Defaults to ``"http://localhost:8000"``.
        config: Optional :class:`~cadlag_sdk.client.config.ClientConfig`.
            When provided, ``base_url`` is ignored (use ``config.base_url``).
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        config: ClientConfig | None = None,
    ) -> None:
        self._config = config or ClientConfig(base_url=base_url)
        self._transport = SyncTransport(self._config)

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        """Call ``GET /api/v1/health`` and return the parsed JSON response.

        Returns:
            Dict with at least ``"status"`` and ``"version"`` keys.

        Raises:
            :class:`~cadlag_sdk.client.exceptions.ConnectionError`:
                Platform is unreachable.
        """
        response = self._transport.request("GET", _HEALTH_PATH)
        return response.json()  # type: ignore[no-any-return]

    # ------------------------------------------------------------------
    # Module clients
    # ------------------------------------------------------------------

    @cached_property
    def strategies(self) -> StrategiesClient:
        return StrategiesClient(self._transport)

    @cached_property
    def models(self) -> ModelsClient:
        return ModelsClient(self._transport)

    @cached_property
    def datasets(self) -> DatasetsClient:
        return DatasetsClient(self._transport)

    @cached_property
    def feature_sets(self) -> FeatureSetsClient:
        return FeatureSetsClient(self._transport)

    @cached_property
    def label_sets(self) -> LabelSetsClient:
        return LabelSetsClient(self._transport)

    @cached_property
    def validation(self) -> ValidationClient:
        return ValidationClient(self._transport)

    @cached_property
    def backtest(self) -> BacktestClient:
        return BacktestClient(self._transport)

    @cached_property
    def deployments(self) -> DeploymentsClient:
        return DeploymentsClient(self._transport)

    @cached_property
    def live(self) -> LiveClient:
        return LiveClient(self._transport)

    @cached_property
    def pipeline(self) -> PipelineClient:
        return PipelineClient(self._transport)

    @cached_property
    def data(self) -> DataClient:
        return DataClient(self._transport)

    @cached_property
    def audit(self) -> AuditClient:
        return AuditClient(self._transport)

    @cached_property
    def experiments(self) -> ExperimentsClient:
        return ExperimentsClient(self._transport)

    @cached_property
    def risk(self) -> RiskClient:
        return RiskClient(self._transport)

    @cached_property
    def config(self) -> ConfigClient:
        return ConfigClient(self._transport)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the underlying transport.  Call when done with the client."""
        self._transport.close()

    def __enter__(self) -> CadlagClient:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class AsyncCadlagClient:
    """Explicit async client for the Cadlag REST API.

    Usage::

        async with AsyncCadlagClient(base_url="http://localhost:8000") as client:
            health = await client.health()
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        config: ClientConfig | None = None,
    ) -> None:
        self._config = config or ClientConfig(base_url=base_url)
        self._transport = AsyncTransport(self._config)

    async def health(self) -> dict[str, Any]:
        """Call ``GET /api/v1/health`` and return the parsed JSON response."""
        response = await self._transport.request("GET", _HEALTH_PATH)
        return response.json()  # type: ignore[no-any-return]

    @cached_property
    def strategies(self) -> AsyncStrategiesClient:
        return AsyncStrategiesClient(self._transport)

    @cached_property
    def models(self) -> AsyncModelsClient:
        return AsyncModelsClient(self._transport)

    @cached_property
    def datasets(self) -> AsyncDatasetsClient:
        return AsyncDatasetsClient(self._transport)

    @cached_property
    def feature_sets(self) -> AsyncFeatureSetsClient:
        return AsyncFeatureSetsClient(self._transport)

    @cached_property
    def label_sets(self) -> AsyncLabelSetsClient:
        return AsyncLabelSetsClient(self._transport)

    @cached_property
    def validation(self) -> AsyncValidationClient:
        return AsyncValidationClient(self._transport)

    @cached_property
    def backtest(self) -> AsyncBacktestClient:
        return AsyncBacktestClient(self._transport)

    @cached_property
    def deployments(self) -> AsyncDeploymentsClient:
        return AsyncDeploymentsClient(self._transport)

    @cached_property
    def live(self) -> AsyncLiveClient:
        return AsyncLiveClient(self._transport)

    @cached_property
    def pipeline(self) -> AsyncPipelineClient:
        return AsyncPipelineClient(self._transport)

    @cached_property
    def data(self) -> AsyncDataClient:
        return AsyncDataClient(self._transport)

    @cached_property
    def audit(self) -> AsyncAuditClient:
        return AsyncAuditClient(self._transport)

    @cached_property
    def experiments(self) -> AsyncExperimentsClient:
        return AsyncExperimentsClient(self._transport)

    @cached_property
    def risk(self) -> AsyncRiskClient:
        return AsyncRiskClient(self._transport)

    @cached_property
    def config(self) -> AsyncConfigClient:
        return AsyncConfigClient(self._transport)

    async def aclose(self) -> None:
        """Close the underlying async transport.  Call when done with the client."""
        await self._transport.aclose()

    async def __aenter__(self) -> AsyncCadlagClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
