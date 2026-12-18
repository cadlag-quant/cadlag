# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Example feature builder that fits a scikit-learn estimator, installed with ``cadlag-starter[sklearn]``.

scikit-learn is imported only when a feature is computed, so importing this
module, or discovering the Starter builders, works without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from cadlag_sdk.features import BaseFeatureBuilder, FeatureBuildError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cadlag_sdk.features import FeatureSettingDef


def _import_linear_regression(group_key: str) -> Any:
    try:
        from sklearn.linear_model import LinearRegression
    except ImportError as exc:
        raise FeatureBuildError(
            f"group {group_key!r} needs scikit-learn; install it with cadlag-starter[sklearn]"
        ) from exc
    return LinearRegression


class SklearnFeatureBuilder(BaseFeatureBuilder):
    """Rolling linear trend fitted with scikit-learn, for group keys starting with ``sk_``.

    ``sk_TREND`` declares two names, the slope and the R² of a
    ``LinearRegression`` of the ``source`` column (default ``close``) on the
    bar position, fitted over the trailing ``window`` bars (at least 2). Each
    row is fitted only on that row and the bars before it, so the feature is
    causal; the first ``window - 1`` rows are warmup.
    """

    prefixes: tuple[str, ...] = ("sk_",)
    _INDICATORS: ClassVar[frozenset[str]] = frozenset({"sk_TREND"})

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        """Compute the trend slope and R² for every setting."""
        if group_key not in self._INDICATORS:
            raise FeatureBuildError(
                f"group {group_key!r}: unsupported indicator; supported groups are {', '.join(sorted(self._INDICATORS))}"
            )
        for setting in settings:
            if len(setting.name) != 2:
                raise FeatureBuildError(f"group {group_key!r}: each setting declares a slope name and an R² name")
        linear_regression = _import_linear_regression(group_key)
        output = pd.DataFrame(index=data.index)
        for setting in settings:
            window = self.parameter(setting, "window")
            if window < 2:
                raise FeatureBuildError(f"feature {setting.name} needs a 'window' of at least 2, got {window}")
            slope, r_squared = self._rolling_trend(linear_regression, self.source_column(data, setting), window)
            output[setting.name[0]] = slope
            output[setting.name[1]] = r_squared
        return output

    @staticmethod
    def _rolling_trend(linear_regression: Any, values: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
        prices = values.to_numpy(dtype="float64")
        positions = np.arange(window, dtype="float64").reshape(-1, 1)
        slope = np.full(len(prices), np.nan)
        r_squared = np.full(len(prices), np.nan)
        for end in range(window, len(prices) + 1):
            target = prices[end - window : end]
            if not np.isfinite(target).all():
                continue
            model = linear_regression().fit(positions, target)
            slope[end - 1] = float(model.coef_[0])
            r_squared[end - 1] = float(model.score(positions, target))
        return pd.Series(slope, index=values.index), pd.Series(r_squared, index=values.index)


__all__ = ["SklearnFeatureBuilder"]
