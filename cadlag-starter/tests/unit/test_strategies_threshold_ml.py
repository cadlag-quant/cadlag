# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the Starter threshold strategy on the engine's strategy hook surface."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from cadlag_sdk import BaseStrategy, OrderIntent
from cadlag_starter.strategies.threshold_ml import ThresholdMLStrategy

_TS = datetime(2026, 1, 1, tzinfo=UTC)


class _Context:
    def __init__(self, params: dict[str, Any]) -> None:
        self._params = params

    def get_params(self, timestamp: datetime) -> dict[str, Any]:
        return dict(self._params)


def _bar() -> SimpleNamespace:
    return SimpleNamespace(timestamp=_TS, symbol="EURUSD", close=1.1)


def _prediction(value: float, confidence: float = 0.8) -> SimpleNamespace:
    return SimpleNamespace(predicted_value=value, confidence=confidence, model_version="m1", raw_output=None)


def _strategy(params: dict[str, Any] | None = None) -> ThresholdMLStrategy:
    strategy = ThresholdMLStrategy()
    strategy.on_init(_Context(params or {}))
    return strategy


def test_threshold_strategy_extends_base_strategy() -> None:
    assert issubclass(ThresholdMLStrategy, BaseStrategy)


def test_threshold_strategy_opens_above_buy_threshold() -> None:
    orders = _strategy().on_prediction(_prediction(0.02), _bar(), [], object())

    assert len(orders) == 1
    assert isinstance(orders[0], OrderIntent)
    assert orders[0].direction == "BUY"
    assert orders[0].tag == "ml:starter-threshold"


def test_threshold_strategy_sells_below_sell_threshold() -> None:
    orders = _strategy().on_prediction(_prediction(-0.02), _bar(), [], object())

    assert len(orders) == 1
    assert orders[0].direction == "SELL"
    assert orders[0].reason == "threshold_sell"


def test_threshold_strategy_holds_below_confidence() -> None:
    orders = _strategy({"min_confidence": 0.5}).on_prediction(_prediction(0.02, 0.2), _bar(), [], object())

    assert orders == []


def test_threshold_strategy_reads_parameters_from_the_context() -> None:
    orders = _strategy({"buy_threshold": 0.5}).on_prediction(_prediction(0.02), _bar(), [], object())

    assert orders == []
