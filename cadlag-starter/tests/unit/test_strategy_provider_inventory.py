# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the public strategy provider inventory."""

from __future__ import annotations

from importlib.metadata import entry_points

from cadlag_sdk.strategies.base import BaseStrategy


def test_list_strategies_is_lightweight() -> None:
    from cadlag_starter.strategies import list_strategies

    strategies = list_strategies()

    assert {strategy["name"] for strategy in strategies} == {"threshold_ml", "sma_crossover"}


def test_entry_point_inventory_resolves_public_strategies() -> None:
    from cadlag_starter.strategies import get_strategy

    assert issubclass(get_strategy("threshold_ml"), BaseStrategy)
    assert issubclass(get_strategy("sma_crossover"), BaseStrategy)

    strategy_entry_points = [entry for entry in entry_points(group="cadlag.strategies") if entry.name == "starter"]
    assert strategy_entry_points
    list_strategies = strategy_entry_points[0].load()
    assert len(list_strategies()) == 2
