# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Example feature builders published through the ``cadlag.features`` entry point.

The two builders defined here need only pandas and numpy. The provider also
lists the TA-Lib and scikit-learn examples, which import their library only
when they compute a feature.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from cadlag_sdk.features import BaseFeatureBuilder, FeatureBuildError
from cadlag_starter.features.sklearn_builders import SklearnFeatureBuilder
from cadlag_starter.features.talib_builders import TalibFeatureBuilder

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from cadlag_sdk.features import FeatureSettingDef


class ReturnsFeatureBuilder(BaseFeatureBuilder):
    """Bar-to-bar percent change of an input column, for group keys starting with ``raw_``.

    A setting's ``source`` lists one input column per declared name, paired
    in order, and each name may be any label. Without ``source``, each name
    is ``<column>_pct``, where ``<column>`` is one of ``open``, ``high``,
    ``low``, ``close`` or ``volume``, and that column is read. The first row
    is warmup.
    """

    prefixes: tuple[str, ...] = ("raw_",)
    _COLUMNS: ClassVar[frozenset[str]] = frozenset({"open", "high", "low", "close", "volume"})

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        """Compute the percent change of each declared name's source column."""
        output = pd.DataFrame(index=data.index)
        for setting in settings:
            for name, column in zip(setting.name, self._source_columns(group_key, setting), strict=True):
                if column not in data.columns:
                    raise FeatureBuildError(
                        f"group {group_key!r}: feature {name!r} reads source column {column!r}, which the input lacks"
                    )
                output[name] = data[column].astype("float64").pct_change(fill_method=None)
        return output

    def _source_columns(self, group_key: str, setting: FeatureSettingDef) -> list[str]:
        if setting.source:
            if len(setting.source) != len(setting.name):
                raise FeatureBuildError(
                    f"group {group_key!r}: source {setting.source} must list one column per name in {setting.name}"
                )
            return list(setting.source)
        columns: list[str] = []
        for name in setting.name:
            column = name.removesuffix("_pct")
            if not name.endswith("_pct") or column not in self._COLUMNS:
                raise FeatureBuildError(
                    f"group {group_key!r}: unsupported feature {name!r}; use <column>_pct with an OHLCV column, "
                    "or declare its source"
                )
            columns.append(column)
        return columns


def _sma(values: pd.Series, period: int) -> pd.Series:
    return values.rolling(period, min_periods=period).mean()


def _rsi(values: pd.Series, period: int) -> pd.Series:
    # Wilder's smoothing, seeded with the simple mean of the first `period` changes.
    prices = values.to_numpy(dtype="float64")
    result = np.full(len(prices), np.nan)
    if len(prices) <= period:
        return pd.Series(result, index=values.index)
    changes = np.diff(prices)
    gains = np.where(changes > 0.0, changes, 0.0)
    losses = np.where(changes < 0.0, -changes, 0.0)
    avg_gain = float(gains[:period].sum()) / period
    avg_loss = float(losses[:period].sum()) / period
    for index in range(period, len(prices)):
        if index > period:
            avg_gain = (avg_gain * (period - 1) + gains[index - 1]) / period
            avg_loss = (avg_loss * (period - 1) + losses[index - 1]) / period
        total = avg_gain + avg_loss
        result[index] = 100.0 * avg_gain / total if total != 0.0 else 0.0
    return pd.Series(result, index=values.index)


class TechnicalFeatureBuilder(BaseFeatureBuilder):
    """Moving average and RSI indicators, for group keys starting with ``ta_``.

    The text after ``ta_`` names the indicator: ``SMA`` (simple moving
    average) or ``RSI`` (relative strength index, Wilder smoothing). Each
    setting declares one name and a ``timeperiod``, and reads its ``source``
    column (default ``close``).
    """

    prefixes: tuple[str, ...] = ("ta_",)
    _INDICATORS: ClassVar[dict[str, Callable[[pd.Series, int], pd.Series]]] = {"SMA": _sma, "RSI": _rsi}

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        """Compute the indicator named by *group_key* for every setting."""
        indicator = self._INDICATORS.get(group_key.removeprefix("ta_"))
        if indicator is None:
            raise FeatureBuildError(
                f"group {group_key!r}: unsupported indicator; supported groups are "
                f"{', '.join('ta_' + name for name in self._INDICATORS)}"
            )
        output = pd.DataFrame(index=data.index)
        for setting in settings:
            if len(setting.name) != 1:
                raise FeatureBuildError(f"group {group_key!r}: each setting declares exactly one name")
            output[setting.name[0]] = indicator(
                self.source_column(data, setting), self.parameter(setting, "timeperiod")
            )
        return output


def list_feature_builders() -> list[BaseFeatureBuilder]:
    """Return the Starter feature builders (the ``cadlag.features`` provider)."""
    return [ReturnsFeatureBuilder(), TechnicalFeatureBuilder(), TalibFeatureBuilder(), SklearnFeatureBuilder()]


__all__ = ["ReturnsFeatureBuilder", "TechnicalFeatureBuilder", "list_feature_builders"]
