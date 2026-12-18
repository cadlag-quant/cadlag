# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""SMA crossover rule strategy for Starter demos."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.strategies.base import BaseStrategy, OrderIntent


class SMACrossoverStrategy(BaseStrategy):
    """Turn the engine's SMA-cross rule signals into orders."""

    def on_prediction(
        self,
        prediction: Any,
        bar: Any,
        positions: list[Any],
        portfolio: Any,
    ) -> list[OrderIntent]:
        """Prediction input is ignored; this strategy trades rule signals only."""
        return []

    def on_rule_signal(
        self,
        signal: Any,
        bar: Any,
        positions: list[Any],
        portfolio: Any,
    ) -> list[OrderIntent]:
        """Open a buy or sell order for a BUY or SELL rule signal; a HOLD signal opens nothing."""
        direction = str(_get(signal, "direction", "HOLD"))
        if direction not in {"BUY", "SELL"}:
            return []
        resolved = self.context.get_params(_get(bar, "timestamp")) if self.context is not None else {}
        merged = {**self.get_default_params(), **resolved}
        if not self.validate_params(merged):
            raise ValueError("Invalid SMA crossover parameters")
        return [
            OrderIntent(
                timestamp=_get(bar, "timestamp"),
                symbol=str(_get(bar, "symbol", merged.get("symbol", "CADLAGDEMO"))),
                direction=direction,
                quantity=float(merged["quantity"]),
                order_type=str(merged.get("order_type", "MARKET")),
                reason="sma_cross_above" if direction == "BUY" else "sma_cross_below",
                tag="rule",
                metadata={
                    "rule_name": str(_get(signal, "rule_name", "")),
                    "strength": float(_get(signal, "strength", 0.0)),
                },
            )
        ]

    @classmethod
    def get_default_params(cls) -> dict[str, Any]:
        """Return default SMA crossover parameters."""
        return {"quantity": 1.0, "order_type": "MARKET"}

    @classmethod
    def get_strategy_info(cls) -> dict[str, Any]:
        """Return public strategy metadata."""
        return {
            "name": "sma_crossover",
            "version": "1.0.0",
            "description": "Fast/slow SMA crossover strategy for Starter feature recipes.",
        }

    @classmethod
    def validate_params(cls, params: dict[str, Any]) -> bool:
        """Validate SMA crossover parameters."""
        try:
            quantity = float(params["quantity"])
        except (KeyError, TypeError, ValueError):
            return False
        return quantity > 0.0


def crossover_signal(
    *,
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
) -> str | None:
    """Return BUY/SELL when the fast line crosses the slow line."""
    if previous_fast <= previous_slow and current_fast > current_slow:
        return "BUY"
    if previous_fast >= previous_slow and current_fast < current_slow:
        return "SELL"
    return None


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


__all__ = ["SMACrossoverStrategy", "crossover_signal"]
