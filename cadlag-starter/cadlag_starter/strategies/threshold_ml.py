# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Regression-threshold strategy for Starter ML demos."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.strategies.base import BaseStrategy, OrderIntent


class ThresholdMLStrategy(BaseStrategy):
    """Convert regression predictions into buy/sell order intents.

    Parameters come from the platform context (``selected_params`` of the
    registered strategy version), over the defaults below.
    """

    def on_prediction(
        self,
        prediction: Any,
        bar: Any,
        positions: list[Any],
        portfolio: Any,
    ) -> list[OrderIntent]:
        """Open a buy or sell order when thresholds and confidence pass."""
        merged = self._params_at(_get(bar, "timestamp"))
        if not self.validate_params(merged):
            raise ValueError("Invalid threshold strategy parameters")
        confidence = float(_get(prediction, "confidence", 1.0))
        if confidence < float(merged["min_confidence"]):
            return []
        value = _prediction_value(prediction)
        if value >= float(merged["buy_threshold"]):
            return [_order("BUY", "threshold_buy", prediction, bar, merged, value, confidence)]
        if value <= float(merged["sell_threshold"]):
            return [_order("SELL", "threshold_sell", prediction, bar, merged, value, confidence)]
        return []

    def _params_at(self, timestamp: Any) -> dict[str, Any]:
        """Return the defaults overridden by the parameters in force at *timestamp*."""
        resolved = self.context.get_params(timestamp) if self.context is not None else {}
        return {**self.get_default_params(), **resolved}

    @classmethod
    def get_default_params(cls) -> dict[str, Any]:
        """Return default threshold parameters."""
        return {
            "buy_threshold": 0.01,
            "sell_threshold": -0.01,
            "min_confidence": 0.0,
            "quantity": 1.0,
            "order_type": "MARKET",
            "model_set_key": "starter-threshold",
        }

    @classmethod
    def get_strategy_info(cls) -> dict[str, Any]:
        """Return public strategy metadata."""
        return {
            "name": "threshold_ml",
            "version": "1.0.0",
            "description": "Regression-threshold strategy for Starter model predictions.",
        }

    @classmethod
    def validate_params(cls, params: dict[str, Any]) -> bool:
        """Validate threshold strategy parameters."""
        try:
            buy_threshold = float(params["buy_threshold"])
            sell_threshold = float(params["sell_threshold"])
            confidence = float(params["min_confidence"])
            quantity = float(params["quantity"])
        except (KeyError, TypeError, ValueError):
            return False
        return sell_threshold < buy_threshold and 0.0 <= confidence <= 1.0 and quantity > 0.0

    @classmethod
    def get_optimizable_params(cls) -> dict[str, Any]:
        """Return small sweep ranges for public demos."""
        return {"buy_threshold": [0.005, 0.01, 0.02], "sell_threshold": [-0.005, -0.01, -0.02]}


def _order(
    direction: str,
    reason: str,
    prediction: Any,
    bar: Any,
    params: dict[str, Any],
    value: float,
    confidence: float,
) -> OrderIntent:
    model_key = str(params.get("model_set_key") or _get(prediction, "model_version", "starter-threshold"))
    return OrderIntent(
        timestamp=_get(bar, "timestamp"),
        symbol=str(_get(bar, "symbol", params.get("symbol", "CADLAGDEMO"))),
        direction=direction,
        quantity=float(params["quantity"]),
        order_type=str(params.get("order_type", "MARKET")),
        reason=reason,
        tag=f"ml:{model_key}",
        metadata={"prediction_value": value, "confidence": confidence},
    )


def _prediction_value(prediction: Any) -> float:
    value = _get(prediction, "predicted_value", None)
    if value is None:
        raw_output = _get(prediction, "raw_output", None)
        if isinstance(raw_output, list | tuple) and raw_output:
            value = raw_output[0]
    if value is None:
        raise ValueError("prediction must provide predicted_value or raw_output")
    return float(value)


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


__all__ = ["ThresholdMLStrategy"]
