# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the feature builder conformance check."""



from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest

from cadlag_sdk.features import (
    BaseFeatureBuilder,
    FeatureConformanceError,
    FeatureSettingDef,
    check_builder_conformance,
)
from cadlag_sdk.testing import DeterministicFeatureBuilder


def _frame(rows: int = 40) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    close = 100.0 + np.cumsum(np.random.default_rng(7).normal(0.0, 1.0, rows))
    return pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1.0}, index=index
    )


class _LookAhead(BaseFeatureBuilder):
    prefixes: tuple[str, ...] = ("peek_",)

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        # Centered smoothing reads the next row.
        return pd.DataFrame({"smooth": data["close"].rolling(3, center=True).mean().ffill()}, index=data.index)


class _Infinite(BaseFeatureBuilder):
    prefixes: tuple[str, ...] = ("inf_",)

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        return pd.DataFrame({"ratio": data["volume"] / (data["close"] - data["close"].iloc[5])}, index=data.index)


def test_conformance_accepts_causal_builder() -> None:
    group = {"settings": [{"name": ["mean_5"], "window": 5}, {"name": ["raw"]}]}

    check_builder_conformance(DeterministicFeatureBuilder(), _frame(), "test_mean", group)
    check_builder_conformance(DeterministicFeatureBuilder(), _frame(), "test_mean", group, cut_points=range(1, 41))


def test_conformance_rejects_lookahead_builder() -> None:
    with pytest.raises(FeatureConformanceError, match="change when later rows are added"):
        check_builder_conformance(_LookAhead(), _frame(), "peek_x", {"settings": [{"name": ["smooth"]}]})


def test_conformance_rejects_invalid_feature_values() -> None:
    with pytest.raises(FeatureConformanceError, match="infinite"):
        check_builder_conformance(_Infinite(), _frame(), "inf_x", {"settings": [{"name": ["ratio"]}]})


def test_conformance_rejects_undeclared_output_and_foreign_group() -> None:
    with pytest.raises(FeatureConformanceError, match="declared names"):
        check_builder_conformance(_LookAhead(), _frame(), "peek_x", {"settings": [{"name": ["other"]}]})
    with pytest.raises(FeatureConformanceError, match="prefixes"):
        check_builder_conformance(_LookAhead(), _frame(), "ta_x", {"settings": [{"name": ["smooth"]}]})
