# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Entry-point smoke tests for the public Starter distribution."""

from __future__ import annotations

import sys
from collections.abc import Callable
from importlib.metadata import entry_points, version
from typing import Any, cast

HEAVY_MODULE_PREFIXES = ("tensorflow", "torch", "sklearn")


def _entry_point(group: str, name: str) -> Callable[[], list[dict[str, Any]]]:
    matches = [entry for entry in entry_points(group=group) if entry.name == name]
    assert matches
    loaded = matches[0].load()
    assert callable(loaded)
    return cast("Callable[[], list[dict[str, Any]]]", loaded)


def _new_heavy_modules(before: set[str]) -> set[str]:
    added = set(sys.modules) - before
    return {
        module_name
        for module_name in added
        if module_name in HEAVY_MODULE_PREFIXES
        or any(module_name.startswith(f"{prefix}.") for prefix in HEAVY_MODULE_PREFIXES)
    }


def test_cadlag_models_starter_entry_point_loads() -> None:
    before = set(sys.modules)
    list_models = _entry_point("cadlag.models", "starter")

    models = list_models()

    assert {model["name"] for model in models} == {
        "tensorflow_basic_lstm",
        "pytorch_basic_lstm",
        "sklearn_random_forest",
    }
    assert _new_heavy_modules(before) == set()


def test_cadlag_strategies_starter_entry_point_loads() -> None:
    before = set(sys.modules)
    list_strategies = _entry_point("cadlag.strategies", "starter")

    strategies = list_strategies()

    assert {strategy["name"] for strategy in strategies} == {"threshold_ml", "sma_crossover"}
    assert _new_heavy_modules(before) == set()


def test_cadlag_features_starter_entry_point_loads() -> None:
    from cadlag_sdk.features import BaseFeatureBuilder

    before = set(sys.modules)
    list_feature_builders = cast("Callable[[], list[Any]]", _entry_point("cadlag.features", "starter"))

    builders = list_feature_builders()

    assert all(isinstance(builder, BaseFeatureBuilder) for builder in builders)
    assert {prefix for builder in builders for prefix in builder.prefixes} >= {"raw_", "ta_"}
    assert _new_heavy_modules(before) == set()


def test_import_cadlag_starter_is_lightweight() -> None:
    before = set(sys.modules)

    import cadlag_starter

    assert cadlag_starter.__version__ == version("cadlag-starter")
    assert _new_heavy_modules(before) == set()
