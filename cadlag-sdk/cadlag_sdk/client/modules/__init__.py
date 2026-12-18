# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
# ruff: noqa: E402

"""Module clients for Cadlag REST route groups."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, TypeVar

from cadlag_sdk.client.models import SDKModel

if TYPE_CHECKING:
    from cadlag_sdk.client._transport import AsyncTransport, SyncTransport

ModelT = TypeVar("ModelT", bound=SDKModel)


class _SyncModuleClient:
    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = self._transport.request(method, path, **kwargs)
        return response.json()

    def _model(self, method: str, path: str, model: type[ModelT], **kwargs: Any) -> ModelT:
        return model.model_validate(self._json(method, path, **kwargs))

    def _model_list(self, method: str, path: str, model: type[ModelT], **kwargs: Any) -> list[ModelT]:
        return [model.model_validate(item) for item in self._json(method, path, **kwargs)]

    def _empty(self, method: str, path: str, **kwargs: Any) -> None:
        self._transport.request(method, path, **kwargs)


class _AsyncModuleClient:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def _json(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self._transport.request(method, path, **kwargs)
        return response.json()

    async def _model(self, method: str, path: str, model: type[ModelT], **kwargs: Any) -> ModelT:
        return model.model_validate(await self._json(method, path, **kwargs))

    async def _model_list(self, method: str, path: str, model: type[ModelT], **kwargs: Any) -> list[ModelT]:
        return [model.model_validate(item) for item in await self._json(method, path, **kwargs)]

    async def _empty(self, method: str, path: str, **kwargs: Any) -> None:
        await self._transport.request(method, path, **kwargs)


def _params(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


from cadlag_sdk.client.modules.audit import AsyncAuditClient, AuditClient
from cadlag_sdk.client.modules.backtest import AsyncBacktestClient, BacktestClient
from cadlag_sdk.client.modules.config import AsyncConfigClient, ConfigClient
from cadlag_sdk.client.modules.data import AsyncDataClient, DataClient
from cadlag_sdk.client.modules.datasets import AsyncDatasetsClient, DatasetsClient
from cadlag_sdk.client.modules.deployments import AsyncDeploymentsClient, DeploymentsClient
from cadlag_sdk.client.modules.experiments import AsyncExperimentsClient, ExperimentsClient
from cadlag_sdk.client.modules.feature_sets import AsyncFeatureSetsClient, FeatureSetsClient
from cadlag_sdk.client.modules.label_sets import AsyncLabelSetsClient, LabelSetsClient
from cadlag_sdk.client.modules.live import AsyncLiveClient, LiveClient
from cadlag_sdk.client.modules.models import AsyncModelsClient, ModelsClient
from cadlag_sdk.client.modules.pipeline import AsyncPipelineClient, PipelineClient
from cadlag_sdk.client.modules.risk import AsyncRiskClient, RiskClient
from cadlag_sdk.client.modules.strategies import AsyncStrategiesClient, StrategiesClient
from cadlag_sdk.client.modules.validation import AsyncValidationClient, ValidationClient

__all__ = [
    "AsyncAuditClient",
    "AsyncBacktestClient",
    "AsyncConfigClient",
    "AsyncDataClient",
    "AsyncDatasetsClient",
    "AsyncDeploymentsClient",
    "AsyncExperimentsClient",
    "AsyncFeatureSetsClient",
    "AsyncLabelSetsClient",
    "AsyncLiveClient",
    "AsyncModelsClient",
    "AsyncPipelineClient",
    "AsyncRiskClient",
    "AsyncStrategiesClient",
    "AsyncValidationClient",
    "AuditClient",
    "BacktestClient",
    "ConfigClient",
    "DataClient",
    "DatasetsClient",
    "DeploymentsClient",
    "ExperimentsClient",
    "FeatureSetsClient",
    "LabelSetsClient",
    "LiveClient",
    "ModelsClient",
    "PipelineClient",
    "RiskClient",
    "StrategiesClient",
    "ValidationClient",
]
