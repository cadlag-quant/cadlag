# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Lightweight public strategy provider inventory for Cadlag Starter."""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass
from typing import Any

from cadlag_sdk.strategies.base import BaseStrategy


@dataclass(frozen=True)
class StrategySpec:
    name: str
    class_path: str
    mode: str
    description: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


_STRATEGY_SPECS: tuple[StrategySpec, ...] = (
    StrategySpec(
        name="threshold_ml",
        class_path="cadlag_starter.strategies.threshold_ml:ThresholdMLStrategy",
        mode="prediction",
        description="Regression-threshold strategy for model predictions.",
    ),
    StrategySpec(
        name="sma_crossover",
        class_path="cadlag_starter.strategies.sma_crossover:SMACrossoverStrategy",
        mode="rule",
        description="Rule strategy for fast/slow simple moving average crosses.",
    ),
)
_STRATEGY_BY_NAME = {spec.name: spec for spec in _STRATEGY_SPECS}


def list_strategies() -> list[dict[str, Any]]:
    """Return public Starter strategy metadata."""
    return [spec.as_dict() for spec in _STRATEGY_SPECS]


def get_strategy(name: str) -> type[BaseStrategy]:
    """Resolve a public Starter strategy class by inventory name."""
    try:
        spec = _STRATEGY_BY_NAME[name]
    except KeyError as exc:
        known = ", ".join(sorted(_STRATEGY_BY_NAME))
        raise ValueError(f"Unknown Starter strategy {name!r}. Available strategies: {known}") from exc
    module_name, class_name = spec.class_path.split(":", maxsplit=1)
    module = importlib.import_module(module_name)
    strategy_class = getattr(module, class_name)
    if not isinstance(strategy_class, type) or not issubclass(strategy_class, BaseStrategy):
        raise TypeError(f"Inventory entry {name!r} does not resolve to a BaseStrategy subclass")
    return strategy_class


__all__ = ["StrategySpec", "get_strategy", "list_strategies"]
