# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Paper trading OrderAdapter backed by the CE FillSimulator."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from cadlag_ce.core.domain import OHLCVBar, OrderIntent
from cadlag_ce.execution.adapters.base import OrderAdapter, OrderResult

if TYPE_CHECKING:
    from cadlag_ce.core.domain import FillSimConfig
    from cadlag_ce.execution.fill_simulator import FillSimulator
    from cadlag_ce.execution.portfolio_book import PortfolioBook

__all__ = [
    "CurrentBarContext",
    "CurrentBarProvider",
    "PaperOrderAdapter",
]


class CurrentBarProvider(Protocol):
    """Provides the bar currently being processed by the live chain."""

    def current_bar(self) -> OHLCVBar:
        """Return the current bar or raise if none has been set."""
        ...

    def __call__(self) -> OHLCVBar:
        """Return the current bar."""
        ...


class CurrentBarContext:
    """Mutable current-bar holder shared by LiveChain and PaperOrderAdapter."""

    def __init__(self) -> None:
        self._bar: OHLCVBar | None = None

    def set_bar(self, bar: OHLCVBar) -> None:
        """Set the latest real bar before paper order simulation."""
        self._bar = bar

    def current_bar(self) -> OHLCVBar:
        """Return the latest bar or raise when the chain has not supplied one."""
        if self._bar is None:
            raise RuntimeError("current bar is not set")
        return self._bar

    def __call__(self) -> OHLCVBar:
        """Return the latest bar."""
        return self.current_bar()


class PaperOrderAdapter(OrderAdapter):
    """OrderAdapter implementation for paper execution via FillSimulator."""

    def __init__(
        self,
        fill_sim: FillSimulator,
        portfolio: PortfolioBook,
        current_bar_provider: CurrentBarProvider,
    ) -> None:
        self._fill_sim = fill_sim
        self._portfolio = portfolio
        self._current_bar_provider = current_bar_provider

    @property
    def fill_sim_config(self) -> FillSimConfig:
        """Return the fill settings that this adapter applies to every order it fills."""
        return self._fill_sim.config

    async def connect(self, config: dict[str, Any]) -> None:
        """No-op for in-process paper trading."""
        _ = config

    async def disconnect(self) -> None:
        """No-op for in-process paper trading."""

    async def submit_order(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None = None,
        client_order_id: str | None = None,
    ) -> OrderResult:
        """Simulate a paper order against the current real bar."""
        return self._simulate(symbol, direction, quantity, order_type, price, client_order_id, self._current_bar())

    async def submit_order_on_bar(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        bar: OHLCVBar,
        client_order_id: str | None = None,
    ) -> OrderResult:
        """Simulate a market order against the given bar, leaving the shared current-bar context untouched."""
        return self._simulate(symbol, direction, quantity, "MARKET", None, client_order_id, bar)

    def _simulate(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None,
        client_order_id: str | None,
        bar: OHLCVBar,
    ) -> OrderResult:
        intent = self._intent_from_submit_args(symbol, direction, quantity, order_type, price, client_order_id, bar)
        fill = self._fill_sim.simulate_fill(intent, bar, quantity=quantity)
        if fill is None:
            return OrderResult(
                order_id=str(intent.intent_id),
                client_order_id=client_order_id,
                symbol=symbol,
                direction=direction.upper(),
                quantity=quantity,
                status="EXPIRED",
                timestamp=bar.timestamp,
            )
        return OrderResult(
            order_id=fill.order_id or str(intent.intent_id),
            client_order_id=client_order_id,
            symbol=symbol,
            direction=direction.upper(),
            quantity=quantity,
            filled_quantity=fill.quantity,
            status="FILLED",
            fill_price=fill.fill_price,
            commission=fill.commission,
            timestamp=fill.timestamp,
        )

    async def cancel_order(self, adapter_order_id: str) -> bool:
        """Paper orders are resolved synchronously and cannot be cancelled."""
        _ = adapter_order_id
        return False

    async def get_open_orders(self) -> list[Any]:
        """Paper adapter owns no broker-side working-order store."""
        return []

    async def get_positions(self) -> list[Any]:
        """Delegate position reads to the shared PortfolioBook."""
        return self._portfolio.get_positions()

    async def get_account(self) -> Any:
        """Return a synthetic account snapshot from the shared PortfolioBook."""
        snapshot = self._portfolio.snapshot(consume_intent_buffer=False)
        return {
            "cash": snapshot.cash,
            "equity": snapshot.equity,
            "positions": snapshot.positions,
        }

    def _current_bar(self) -> OHLCVBar:
        return self._current_bar_provider.current_bar()

    def _intent_from_submit_args(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None,
        client_order_id: str | None,
        bar: OHLCVBar,
    ) -> OrderIntent:
        normalized_order_type = order_type.upper()
        normalized_direction = direction.upper()
        return OrderIntent(
            timestamp=bar.timestamp,
            symbol=symbol,
            direction=normalized_direction,
            quantity=quantity,
            order_type=normalized_order_type,
            limit_price=price if normalized_order_type == "LIMIT" else None,
            reason="paper_order_submit",
            tag="rule",
            metadata={"client_order_id": client_order_id} if client_order_id is not None else None,
        )
