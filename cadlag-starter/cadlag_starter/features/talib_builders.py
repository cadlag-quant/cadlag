# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Example feature builder that wraps TA-Lib, installed with ``cadlag-starter[ta]``.

TA-Lib is imported only when a feature is computed, so importing this module,
or discovering the Starter builders, works without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import pandas as pd

from cadlag_sdk.features import BaseFeatureBuilder, FeatureBuildError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cadlag_sdk.features import FeatureSettingDef


def _import_talib(group_key: str) -> Any:
    try:
        import talib
    except ImportError as exc:
        raise FeatureBuildError(f"group {group_key!r} needs TA-Lib; install it with cadlag-starter[ta]") from exc
    return talib


def _positive_number(setting: FeatureSettingDef, name: str) -> float:
    value = (setting.model_extra or {}).get(name)
    if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
        raise FeatureBuildError(f"feature {setting.name} needs a positive number {name!r}, got {value!r}")
    return float(value)


class TalibFeatureBuilder(BaseFeatureBuilder):
    """MACD, ATR and Bollinger Bands computed by TA-Lib.

    Its prefixes are longer than ``ta_``, so these three group keys resolve
    here even when the core ``ta_`` builder is installed:

    - ``ta_MACD``: three names (MACD, signal, histogram) and the parameters
      ``fastperiod``, ``slowperiod`` and ``signalperiod``. Reads one
      ``source`` column (default ``close``).
    - ``ta_ATR``: one name and ``timeperiod``. Reads the high, low and close
      columns, or the three columns that ``source`` lists in that order.
    - ``ta_BBANDS``: three names (upper, middle, lower band) and the
      parameters ``timeperiod``, ``nbdevup`` and ``nbdevdn``, over a simple
      moving average. Reads one ``source`` column (default ``close``).
    """

    prefixes: tuple[str, ...] = ("ta_MACD", "ta_ATR", "ta_BBANDS")
    _OUTPUTS: ClassVar[dict[str, int]] = {"ta_MACD": 3, "ta_ATR": 1, "ta_BBANDS": 3}

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        """Compute the indicator named by *group_key* for every setting."""
        outputs = self._OUTPUTS.get(group_key)
        if outputs is None:
            raise FeatureBuildError(
                f"group {group_key!r}: unsupported indicator; supported groups are {', '.join(self._OUTPUTS)}"
            )
        for setting in settings:
            if len(setting.name) != outputs:
                raise FeatureBuildError(f"group {group_key!r}: each setting declares exactly {outputs} name(s)")
        talib = _import_talib(group_key)
        output = pd.DataFrame(index=data.index)
        for setting in settings:
            for name, values in zip(setting.name, self._compute(talib, data, group_key, setting), strict=True):
                output[name] = pd.Series(values, index=data.index, dtype="float64")
        return output

    def _compute(self, talib: Any, data: pd.DataFrame, group_key: str, setting: FeatureSettingDef) -> tuple[Any, ...]:
        if group_key == "ta_ATR":
            high, low, close = self._ohlc_columns(data, group_key, setting)
            return (talib.ATR(high, low, close, timeperiod=self.parameter(setting, "timeperiod")),)
        source = self.source_column(data, setting).to_numpy()
        if group_key == "ta_MACD":
            return tuple(
                talib.MACD(
                    source,
                    fastperiod=self.parameter(setting, "fastperiod"),
                    slowperiod=self.parameter(setting, "slowperiod"),
                    signalperiod=self.parameter(setting, "signalperiod"),
                )
            )
        return tuple(
            talib.BBANDS(
                source,
                timeperiod=self.parameter(setting, "timeperiod"),
                nbdevup=_positive_number(setting, "nbdevup"),
                nbdevdn=_positive_number(setting, "nbdevdn"),
                matype=talib.MA_Type.SMA,
            )
        )

    @staticmethod
    def _ohlc_columns(data: pd.DataFrame, group_key: str, setting: FeatureSettingDef) -> list[Any]:
        columns = list(setting.source) if setting.source else ["high", "low", "close"]
        if len(columns) != 3:
            raise FeatureBuildError(f"group {group_key!r}: source {columns} must list the high, low and close columns")
        for column in columns:
            if column not in data.columns:
                raise FeatureBuildError(
                    f"group {group_key!r}: feature {setting.name} reads source column {column!r}, which the input lacks"
                )
        return [data[column].astype("float64").to_numpy() for column in columns]


__all__ = ["TalibFeatureBuilder"]
