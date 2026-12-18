# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Runtime registry of live broker gateway instances."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar, cast

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from cadlag_ce.core.protocols import DataGateway, OrderGateway

logger = logging.getLogger(__name__)


class GatewayRegistry:
    """Runtime registry of live broker gateway instances.

    Singleton created once during FastAPI lifespan startup, accessed via
    GatewayRegistry.instance() by ExecutionRouter, BrokerBarSource, and
    shutdown hooks.
    """

    _instance: ClassVar[GatewayRegistry | None] = None

    def __init__(self) -> None:
        self._data: dict[str, DataGateway] = {}
        self._order: dict[str, OrderGateway] = {}
        self._provider_types: dict[str, str] = {}

    @classmethod
    def create(cls) -> GatewayRegistry:
        """Create and store the singleton. Called once during lifespan startup."""
        cls._instance = cls()
        return cls._instance

    @classmethod
    def instance(cls) -> GatewayRegistry:
        """Return the singleton. Raises RuntimeError if not yet created."""
        if cls._instance is None:
            raise RuntimeError("GatewayRegistry not initialized — lifespan not started")
        return cls._instance

    @classmethod
    def _reset(cls) -> None:
        """Reset the singleton. For test isolation only."""
        cls._instance = None

    # -- Data gateway management --

    def register_data(self, broker_id: str, gateway: DataGateway) -> None:
        """Register a DataGateway instance for the given broker_id."""
        self._data[broker_id] = gateway

    def get_data(self, broker_id: str) -> DataGateway:
        """Return the DataGateway for broker_id. Raises KeyError if not found."""
        return self._data[broker_id]

    def list_data(self) -> dict[str, DataGateway]:
        """Return all registered DataGateway instances."""
        return dict(self._data)

    # -- Order gateway management --

    def register_order(self, broker_id: str, gateway: OrderGateway) -> None:
        """Register an OrderGateway instance for the given broker_id."""
        self._order[broker_id] = gateway

    def get_order(self, broker_id: str) -> OrderGateway:
        """Return the OrderGateway for broker_id. Raises KeyError if not found."""
        return self._order[broker_id]

    def list_order(self) -> dict[str, OrderGateway]:
        """Return all registered OrderGateway instances."""
        return dict(self._order)

    # -- Provider metadata management --

    def register_provider_type(self, broker_id: str, provider_type: str) -> None:
        """Register the provider type for a broker_id (e.g., 'mt5', 'phantom')."""
        self._provider_types[broker_id] = provider_type

    def get_provider_type(self, broker_id: str) -> str:
        """Return the provider type for broker_id. Raises KeyError if not found."""
        return self._provider_types[broker_id]

    # -- Lifecycle --

    async def shutdown_all(self) -> None:
        """Disconnect all registered gateways. Called during lifespan shutdown."""
        close_targets: dict[int, tuple[str, Callable[[], Awaitable[object]]]] = {}

        for broker_id, dg in self._data.items():
            try:
                await dg.disconnect()
            except Exception:
                logger.warning("Failed to disconnect data gateway %s", broker_id)
            shutdown_resource = vars(dg).get("_shutdown_resource")
            close = getattr(shutdown_resource, "close", None)
            if callable(close):
                close_targets[id(shutdown_resource)] = (
                    broker_id,
                    cast("Callable[[], Awaitable[object]]", close),
                )
        for broker_id, og in self._order.items():
            try:
                await og.disconnect()
            except Exception:
                logger.warning("Failed to disconnect order gateway %s", broker_id)
            shutdown_resource = vars(og).get("_shutdown_resource")
            close = getattr(shutdown_resource, "close", None)
            if callable(close):
                close_targets[id(shutdown_resource)] = (
                    broker_id,
                    cast("Callable[[], Awaitable[object]]", close),
                )

        for broker_id, close in close_targets.values():
            try:
                await close()
            except Exception:
                logger.warning("Failed to close gateway shutdown resource %s", broker_id)
