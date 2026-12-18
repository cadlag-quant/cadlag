# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Cadlag CE — Fill simulator with spread, slippage, and commission model."""

from __future__ import annotations

from typing import Any, cast

from cadlag_ce.core.domain import FillResult, FillSimConfig, OHLCVBar, OrderIntent

__all__ = [
    "FillSimulator",
    "resolve_fill_simulator",
]


def resolve_fill_simulator(
    config: FillSimConfig | None = None,
    registry: Any | None = None,
) -> FillSimulator:
    """Resolve a registered fill simulator provider, falling back to CE.

    Pro-only config fields are ignored by the CE implementation.
    """
    if registry is None:
        from cadlag_ce.core.extensions import ExtensionRegistry

        registry = ExtensionRegistry()
        registry.discover()

    provider = registry.get("cadlag.execution", "fill_simulator")
    if provider is not None:
        return cast("FillSimulator", provider.create(config))

    return FillSimulator(config)


class FillSimulator:
    """Simulates order fills for backtesting and paper trading.

    MARKET orders always fill at the execution bar open plus spread and slippage.
    LIMIT orders fill only when the bar crosses the limit price.
    """

    def __init__(self, config: FillSimConfig | None = None) -> None:
        self.config = config or FillSimConfig()

    def simulate_fill(
        self,
        intent: OrderIntent,
        current_bar: OHLCVBar,
        quantity: float | None = None,
    ) -> FillResult | None:
        """Simulate a fill for the given intent and bar.

        Returns ``None`` when a LIMIT order does not cross the current bar.
        """
        fill_qty = quantity if quantity is not None else intent.quantity

        if intent.order_type == "MARKET":
            reference = current_bar.open
        elif intent.order_type == "LIMIT":
            if intent.limit_price is None:
                raise ValueError("LIMIT order requires limit_price")
            if intent.direction == "BUY":
                if current_bar.low > intent.limit_price:
                    return None
            else:  # SELL
                if current_bar.high < intent.limit_price:
                    return None
            reference = intent.limit_price
        else:
            raise ValueError(f"Unsupported order_type: {intent.order_type!r}")

        spread_adj = reference * self.config.spread_bps * 0.0001
        slippage_adj = reference * self.config.slippage_bps * 0.0001

        if intent.direction == "BUY":
            fill_price = reference + spread_adj + slippage_adj
        else:
            fill_price = reference - spread_adj - slippage_adj

        commission = (fill_qty / self.config.lot_size) * self.config.commission_per_lot

        return FillResult(
            fill_price=fill_price,
            quantity=fill_qty,
            direction=intent.direction,
            commission=commission,
            spread_cost_bps=self.config.spread_bps,
            slippage_cost_bps=self.config.slippage_bps,
            timestamp=current_bar.timestamp,
            order_id=str(intent.intent_id),
        )
