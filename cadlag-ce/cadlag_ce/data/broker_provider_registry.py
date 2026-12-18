# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Discovery registry for broker provider implementations."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cadlag_ce.core.broker_types import BrokerProviderInfo, GatewayCapabilities

if TYPE_CHECKING:
    from collections.abc import Callable


class BrokerProviderRegistry:
    """Discovery registry for broker provider implementations.

    Keyed by broker type (e.g., 'mt5', 'ibkr'). Holds metadata about each
    available provider: advertised capabilities and a factory callable.
    """

    def __init__(self) -> None:
        self._providers: dict[str, BrokerProviderInfo] = {}

    def register_provider(
        self,
        broker_type: str,
        capabilities: GatewayCapabilities,
        factory: Callable[..., Any],
    ) -> None:
        """Register a broker provider. Overwrites if already present."""
        self._providers[broker_type] = BrokerProviderInfo(
            broker_type=broker_type,
            capabilities=capabilities,
            factory=factory,
        )

    def get_provider(self, broker_type: str) -> BrokerProviderInfo:
        """Return provider info for the given broker type.

        Raises KeyError if not registered.
        """
        return self._providers[broker_type]

    def list_providers(self) -> list[BrokerProviderInfo]:
        """Return all registered providers."""
        return list(self._providers.values())
