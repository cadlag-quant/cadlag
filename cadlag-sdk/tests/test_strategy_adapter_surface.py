# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""``BaseStrategy`` carries the engine's ``StrategyAdapter`` hook surface, with defaults, and an order intent type."""

from __future__ import annotations

import dataclasses
import inspect
from datetime import UTC, datetime
from typing import Any

import pytest

import cadlag_sdk
from cadlag_sdk import BaseStrategy, OrderIntent

_HOOKS = {
    "on_init": ["context"],
    "on_prediction": ["prediction", "bar", "positions", "portfolio"],
    "on_rule_signal": ["signal", "bar", "positions", "portfolio"],
    "on_bar_without_prediction": ["bar", "positions", "portfolio"],
}


class _Strategy(BaseStrategy):
    def on_prediction(self, prediction: Any, bar: Any, positions: Any, portfolio: Any) -> list[Any]:
        return []

    @classmethod
    def get_default_params(cls) -> dict[str, Any]:
        return {}

    @classmethod
    def get_strategy_info(cls) -> dict[str, Any]:
        return {"name": "t", "version": "1", "description": "d"}

    @classmethod
    def validate_params(cls, params: dict[str, Any]) -> bool:
        return True


@pytest.mark.parametrize(("hook", "arguments"), _HOOKS.items())
def test_base_strategy_hooks_take_the_adapter_arguments(hook: str, arguments: list[str]) -> None:
    parameters = list(inspect.signature(getattr(BaseStrategy, hook)).parameters)

    assert parameters == ["self", *arguments]


def test_base_strategy_declares_the_adapter_capability_key() -> None:
    assert BaseStrategy.CAPABILITY_KEY == "strategy_adapter"


def test_default_hooks_do_nothing() -> None:
    strategy = _Strategy()

    strategy.on_init(object())
    assert strategy.on_rule_signal(None, object(), [], object()) == []
    assert strategy.on_bar_without_prediction(object(), [], object()) == []
    assert strategy.get_optimizable_params() == {}


def test_sdk_exports_an_order_intent_with_the_engine_fields() -> None:
    assert "OrderIntent" in cadlag_sdk.__all__
    names = {field.name for field in dataclasses.fields(OrderIntent)}

    assert {"timestamp", "symbol", "direction", "quantity", "tag", "order_type", "reason"} <= names
    assert {"limit_price", "stop_loss", "metadata"} <= names
    assert not {"strategy_version", "chain_id", "take_profit"} & names


def test_sdk_order_intent_refuses_a_take_profit() -> None:
    with pytest.raises(TypeError, match="take_profit"):
        OrderIntent(  # type: ignore[call-arg]
            timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            symbol="EURUSD",
            direction="BUY",
            quantity=1.0,
            tag="rule",
            take_profit=1.2,
        )


def test_sdk_order_intent_documents_what_it_does_and_does_not_promise() -> None:
    doc = " ".join((OrderIntent.__doc__ or "").split())

    assert "in units of the instrument" in doc
    assert "places no order" in doc
    assert "lasts one bar" in doc
    assert "rests until" in doc


def test_sdk_order_intent_defaults_match_the_engine() -> None:
    intent = OrderIntent(
        timestamp=datetime(2026, 1, 1, tzinfo=UTC), symbol="EURUSD", direction="BUY", quantity=1.0, tag="rule"
    )

    assert (intent.order_type, intent.reason, intent.limit_price, intent.metadata) == ("MARKET", "", None, None)
