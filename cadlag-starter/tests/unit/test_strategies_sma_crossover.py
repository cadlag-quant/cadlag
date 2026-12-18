# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the Starter SMA crossover strategy on the engine's strategy hook surface."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

from cadlag_sdk import BaseStrategy, OrderIntent
from cadlag_starter.strategies.sma_crossover import SMACrossoverStrategy, crossover_signal

_TS = datetime(2026, 1, 1, tzinfo=UTC)


class _Context:
    def get_params(self, timestamp: datetime) -> dict[str, Any]:
        return {}


def _bar() -> SimpleNamespace:
    return SimpleNamespace(timestamp=_TS, symbol="EURUSD")


def _signal(direction: str) -> SimpleNamespace:
    return SimpleNamespace(direction=direction, strength=1.0, rule_name="sma_cross", metadata=None)


def _strategy() -> SMACrossoverStrategy:
    strategy = SMACrossoverStrategy()
    strategy.on_init(_Context())
    return strategy


def test_sma_crossover_extends_base_strategy() -> None:
    assert issubclass(SMACrossoverStrategy, BaseStrategy)


def test_sma_crossover_emits_buy_for_a_buy_rule_signal() -> None:
    orders = _strategy().on_rule_signal(_signal("BUY"), _bar(), [], object())

    assert len(orders) == 1
    assert isinstance(orders[0], OrderIntent)
    assert orders[0].direction == "BUY"
    assert orders[0].tag == "rule"


def test_sma_crossover_emits_sell_for_a_sell_rule_signal() -> None:
    orders = _strategy().on_rule_signal(_signal("SELL"), _bar(), [], object())

    assert [order.direction for order in orders] == ["SELL"]
    assert orders[0].reason == "sma_cross_below"


def test_sma_crossover_holds_on_a_hold_signal() -> None:
    assert _strategy().on_rule_signal(_signal("HOLD"), _bar(), [], object()) == []


def test_crossover_signal_helper_is_unchanged() -> None:
    assert crossover_signal(previous_fast=9.0, previous_slow=10.0, current_fast=11.0, current_slow=10.0) == "BUY"


def test_sma_crossover_validates_default_params() -> None:
    params = SMACrossoverStrategy.get_default_params()

    assert SMACrossoverStrategy.validate_params(params)
    assert not SMACrossoverStrategy.validate_params({**params, "quantity": 0})
