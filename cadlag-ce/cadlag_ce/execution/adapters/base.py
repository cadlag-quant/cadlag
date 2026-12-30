# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Cadlag CE — OrderAdapter abstract base class and OrderResult DTO.

Live/paper broker adapters inherit from ``OrderAdapter`` and implement the
async I/O boundary. Non-live execution uses ``OrderRouter`` instead.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from datetime import datetime

__all__ = [
    "OrderAdapter",
    "OrderResult",
]


@dataclass
class OrderResult:
    """Generic adapter-level order result returned by OrderAdapter.submit_order().

    Maps Order FSM states into a flat result type for adapter consumers.
    """

    order_id: str
    client_order_id: str | None = None
    symbol: str = ""
    direction: str = ""  # "BUY" | "SELL"
    quantity: float = 0.0
    filled_quantity: float = 0.0
    # PENDING, UNRESOLVED, SUBMITTED, PARTIALLY_FILLED, FILLED, CANCELLED, REJECTED, EXPIRED
    status: str = "PENDING"
    fill_price: float | None = None
    commission: float = 0.0
    timestamp: datetime | None = None
    broker_order_id: str | None = None
    error_message: str | None = None


class OrderAdapter(ABC):
    """Abstract base class for live and paper broker order adapters."""

    @abstractmethod
    async def connect(self, config: dict[str, Any]) -> None:
        """Connect to the broker or paper environment."""
        ...

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the broker or paper environment."""
        ...

    @abstractmethod
    async def submit_order(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None = None,
        client_order_id: str | None = None,
    ) -> OrderResult:
        """Submit an order and return an OrderResult."""
        ...

    @abstractmethod
    async def cancel_order(self, adapter_order_id: str) -> bool:
        """Cancel an open order by the adapter-native cancel identifier."""
        ...

    @abstractmethod
    async def get_open_orders(self) -> list[Any]:
        """Return a list of open orders."""
        ...

    @abstractmethod
    async def get_positions(self) -> list[Any]:
        """Return a list of open positions."""
        ...

    @abstractmethod
    async def get_account(self) -> Any:
        """Return account information."""
        ...
