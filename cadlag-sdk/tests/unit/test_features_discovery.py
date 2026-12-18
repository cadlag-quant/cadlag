# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for feature builder discovery and group-key resolution."""



from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd
import pytest

from cadlag_sdk.features import (
    BaseFeatureBuilder,
    FeatureBuilderConflictError,
    FeatureBuilderNotFoundError,
    FeatureBuilderSet,
    FeatureSettingDef,
    compose_features,
    discover_feature_builders,
)


class _Builder(BaseFeatureBuilder):
    def __init__(self, *prefixes: str) -> None:
        self.prefixes = prefixes

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        return pd.DataFrame({name: data["close"] for s in settings for name in s.name}, index=data.index)


class _Broad(_Builder):
    prefixes: tuple[str, ...] = ("ta_",)


@dataclass
class _EntryPoint:
    name: str
    value: str
    target: Any

    def load(self) -> Any:
        if isinstance(self.target, BaseException):
            raise self.target
        return self.target


def _frame() -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
    return pd.DataFrame({"close": [1.0, 2.0, 3.0, 4.0]}, index=index)


def test_longest_prefix_wins() -> None:
    broad, narrow = _Builder("ta_"), _Builder("ta_MACD")
    builders = FeatureBuilderSet.from_builders([broad, narrow])

    assert builders.resolve("ta_MACD") is narrow
    assert builders.resolve("ta_MACDEXT") is narrow
    assert builders.resolve("ta_RSI") is broad


def test_unregistered_group_fails_closed() -> None:
    builders = FeatureBuilderSet.from_builders([_Builder("ta_")])
    config = {"groups": {"ta_RSI": {"settings": [{"name": ["rsi"]}]}, "ohlcv_ratios": {"settings": [{"name": ["hl"]}]}}}

    with pytest.raises(FeatureBuilderNotFoundError, match="'ohlcv_ratios'"):
        builders.resolve("ohlcv_ratios")
    with pytest.raises(FeatureBuilderNotFoundError, match="'ohlcv_ratios'"):
        compose_features(_frame(), config, builders)
    with pytest.raises(FeatureBuilderNotFoundError):
        compose_features(_frame(), config, FeatureBuilderSet({}))


def test_duplicate_prefix_fails_closed() -> None:
    with pytest.raises(FeatureBuilderConflictError, match="'ta_'"):
        FeatureBuilderSet.from_builders([_Builder("ta_"), _Builder("raw_", "ta_")])

    entry_points = [
        _EntryPoint("one", "pkg_one:builders", lambda: [_Builder("ta_")]),
        _EntryPoint("two", "pkg_two:builders", lambda: [_Builder("ta_")]),
    ]
    with pytest.raises(FeatureBuilderConflictError):
        discover_feature_builders(entry_points)


def test_discovery_reports_broken_provider_when_group_needs_it() -> None:
    entry_points = [
        _EntryPoint("good", "pkg_good:builders", lambda: [_Builder("raw_")]),
        _EntryPoint("broken_import", "pkg_missing:builders", ModuleNotFoundError("No module named 'pkg_missing'")),
        _EntryPoint("not_callable", "pkg_bad:VALUE", 42),
        _EntryPoint("wrong_items", "pkg_bad:builders", lambda: ["not a builder"]),
    ]

    builders = discover_feature_builders(entry_points)

    assert builders.prefixes == ["raw_"]
    assert set(builders.broken_providers) == {
        "broken_import (pkg_missing:builders)",
        "not_callable (pkg_bad:VALUE)",
        "wrong_items (pkg_bad:builders)",
    }
    assert isinstance(builders.resolve("raw_pct"), _Builder)
    with pytest.raises(FeatureBuilderNotFoundError) as excinfo:
        builders.resolve("ta_RSI")
    message = str(excinfo.value)
    assert "'ta_RSI'" in message
    assert "broken_import (pkg_missing:builders): ModuleNotFoundError" in message
    assert "wrong_items" in message


def test_injected_mapping_is_keyed_by_prefix() -> None:
    builder = _Broad()
    builders = FeatureBuilderSet({"custom_": builder})

    assert builders.resolve("custom_x") is builder
    with pytest.raises(ValueError, match="non-empty"):
        FeatureBuilderSet({"": builder})
