# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for batch and per-bar feature composition."""




from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cadlag_sdk.features import (
    BaseFeatureBuilder,
    FeatureBuildError,
    FeatureSettingDef,
    compose_features,
    compose_features_for_bar,
)
from cadlag_sdk.testing import DeterministicFeatureBuilder

Transform = Callable[[pd.DataFrame, str, Sequence[FeatureSettingDef]], Any]


class _FnBuilder(BaseFeatureBuilder):
    prefixes: tuple[str, ...] = ("fn_",)

    def __init__(self, fn: Transform) -> None:
        self.fn = fn
        self.seen: list[tuple[str, list[FeatureSettingDef], int]] = []

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> Any:
        self.seen.append((group_key, list(settings), len(data)))
        return self.fn(data, group_key, settings)


def _frame(rows: int = 8) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC", name="timestamp")
    close = np.arange(1.0, rows + 1.0)
    return pd.DataFrame(
        {"open": close - 0.1, "high": close + 0.5, "low": close - 0.5, "close": close, "volume": close * 10},
        index=index,
    )


def _declared(settings: Sequence[FeatureSettingDef]) -> list[str]:
    return [name for setting in settings for name in setting.name]


def _values(values: list[float]) -> Transform:
    def fn(data: pd.DataFrame, _key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        return pd.DataFrame({name: values for name in _declared(settings)}, index=data.index)

    return fn


def _config(*names: str, group: str = "fn_x") -> dict[str, Any]:
    return {"groups": {group: {"settings": [{"name": [name]} for name in names]}}}


def _builders(fn: Transform) -> dict[str, BaseFeatureBuilder]:
    return {"fn_": _FnBuilder(fn)}


def _bars(rows: int) -> list[dict[str, Any]]:
    return [{"timestamp": ts, **row} for ts, row in _frame(rows).to_dict("index").items()]


def test_batch_output_is_ohlcv_plus_declared_features_in_config_order() -> None:
    config = {
        "groups": {
            "test_b": {"settings": [{"name": ["second"], "window": 2}]},
            "test_a": {"settings": [{"name": ["third", "fourth"], "window": 1}, {"name": ["first"], "window": 3}]},
        }
    }

    result = compose_features(_frame(), config, {"test_": DeterministicFeatureBuilder()})

    assert list(result.frame.columns) == [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "second",
        "third",
        "fourth",
        "first",
    ]
    assert result.feature_names == ["second", "third", "fourth", "first"]
    assert result.lookback == 2
    assert result.frame.index.equals(_frame().index[2:])
    assert result.frame["first"].tolist() == [2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


def test_output_must_match_declared_names() -> None:
    def extra(data: pd.DataFrame, _key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        frame = pd.DataFrame({name: data["close"] for name in _declared(settings)}, index=data.index)
        frame["undeclared"] = 1.0
        return frame

    with pytest.raises(FeatureBuildError, match="expected the declared names"):
        compose_features(_frame(), _config("a"), _builders(extra))
    with pytest.raises(FeatureBuildError, match="expected the declared names"):
        compose_features(
            _frame(), _config("a", "b"), _builders(lambda d, _k, _s: d[["close"]].rename(columns={"close": "a"}))
        )
    with pytest.raises(FeatureBuildError, match="not a DataFrame"):
        compose_features(_frame(), _config("a"), _builders(lambda d, _k, _s: d["close"]))
    with pytest.raises(FeatureBuildError, match="not numeric"):
        compose_features(_frame(), _config("a"), _builders(lambda d, _k, _s: pd.DataFrame({"a": "x"}, index=d.index)))


def test_output_name_collision_rejected() -> None:
    same = _builders(lambda d, _k, s: pd.DataFrame({n: d["close"] for n in _declared(s)}, index=d.index))

    with pytest.raises(FeatureBuildError, match="collide"):
        compose_features(_frame(), _config("close"), same)
    with pytest.raises(FeatureBuildError, match="collide"):
        compose_features(
            _frame(), {"groups": {"fn_a": _config("x")["groups"]["fn_x"], "fn_b": _config("x")["groups"]["fn_x"]}}, same
        )
    with pytest.raises(FeatureBuildError, match="duplicate"):
        compose_features(_frame(), _config("x", "x"), same)


def test_output_index_must_match_input() -> None:
    def shifted(data: pd.DataFrame, _key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        return pd.DataFrame({name: data["close"] for name in _declared(settings)}, index=data.index).iloc[1:]

    with pytest.raises(FeatureBuildError, match="index"):
        compose_features(_frame(), _config("a"), _builders(shifted))


def test_every_builder_receives_the_full_input() -> None:
    builder = _FnBuilder(_values([np.nan, np.nan, 1, 2, 3, 4, 5, 6]))
    other = _FnBuilder(_values([np.nan, 1, 2, 3, 4, 5, 6, 7]))

    compose_features(
        _frame(),
        {"groups": {"fn_a": _config("a")["groups"]["fn_x"], "gn_b": _config("b")["groups"]["fn_x"]}},
        {"fn_": builder, "gn_": other},
    )

    assert builder.seen[0][2] == 8
    assert other.seen[0][2] == 8


def test_infinite_feature_value_rejected() -> None:
    values = [np.nan, 1.0, np.inf, 3.0, 4.0, 5.0, 6.0, 7.0]

    with pytest.raises(FeatureBuildError, match=r"'a' is infinite at 2024-01-01 02:00:00\+00:00"):
        compose_features(_frame(), _config("a"), _builders(_values(values)))
    with pytest.raises(FeatureBuildError, match="infinite"):
        compose_features(_frame(), _config("a"), _builders(_values([-np.inf, *values[1:2], *[1.0] * 6])))


def test_interior_nan_rejected() -> None:
    values = [np.nan, 1.0, 2.0, np.nan, 4.0, 5.0, 6.0, 7.0]

    with pytest.raises(FeatureBuildError, match=r"'a' is NaN at 2024-01-01 03:00:00\+00:00"):
        compose_features(_frame(), _config("a"), _builders(_values(values)))


def test_trailing_nan_rejected() -> None:
    values = [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, np.nan]

    with pytest.raises(FeatureBuildError, match=r"'a' is NaN at 2024-01-01 07:00:00\+00:00"):
        compose_features(_frame(), _config("a"), _builders(_values(values)))


def test_only_leading_nan_warmup_is_trimmed() -> None:
    def staggered(data: pd.DataFrame, _key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        a = [np.nan, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
        b = [np.nan, np.nan, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0]
        return pd.DataFrame({"a": a, "b": b}, index=data.index)

    result = compose_features(_frame(), _config("a", "b"), _builders(staggered))

    assert result.lookback == 3
    assert result.frame.index.equals(_frame().index[3:])
    assert not result.frame[["a", "b"]].isna().any().any()


def test_all_warmup_returns_empty() -> None:
    result = compose_features(_frame(3), _config("a"), {"fn_": DeterministicFeatureBuilder(("fn_",))})
    assert result.lookback == 0

    warm = compose_features(
        _frame(3),
        {"groups": {"test_a": {"settings": [{"name": ["a"], "window": 5}]}}},
        {"test_": DeterministicFeatureBuilder()},
    )

    assert warm.frame.empty
    assert warm.lookback == 3


def test_for_bar_returns_empty_before_warmup() -> None:
    config = {"groups": {"test_a": {"settings": [{"name": ["a"], "window": 3}]}}}
    builders = {"test_": DeterministicFeatureBuilder()}
    bars = _bars(4)

    assert compose_features_for_bar(bars[0], [], config, builders) == {}
    assert compose_features_for_bar(bars[1], bars[:1], config, builders) == {}

    ready = compose_features_for_bar(bars[2], bars[:2], config, builders)

    assert ready["a"] == pytest.approx(2.0)
    assert ready["close"] == 3.0


def test_for_bar_never_returns_an_earlier_row() -> None:
    def gap_at_last(data: pd.DataFrame, _key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        values = data["close"].copy()
        values.iloc[-1] = np.nan
        return pd.DataFrame({"a": values}, index=data.index)

    bars = _bars(5)

    with pytest.raises(FeatureBuildError, match="NaN at 2024-01-01 04:00:00"):
        compose_features_for_bar(bars[-1], bars[:-1], _config("a"), _builders(gap_at_last))
    with pytest.raises(FeatureBuildError, match="unique and increasing"):
        compose_features_for_bar(bars[-1], bars, _config("a"), {"fn_": DeterministicFeatureBuilder(("fn_",))})


def test_group_defaults_propagate_to_settings() -> None:
    builder = _FnBuilder(_values([1.0] * 8))
    config = {
        "groups": {
            "fn_x": {
                "normalizer": "minmax",
                "range_info": [0.0, 1.0],
                "settings": [
                    {"name": ["a"]},
                    {"name": ["b"], "normalizer": "zscore", "range_info": [-1.0, 1.0]},
                ],
            }
        }
    }

    compose_features(_frame(), config, {"fn_": builder})

    _key, settings, _rows = builder.seen[0]
    assert (settings[0].normalizer, settings[0].range_info) == ("minmax", [0.0, 1.0])
    assert (settings[1].normalizer, settings[1].range_info) == ("zscore", [-1.0, 1.0])


def test_input_without_datetime_index_rejected() -> None:
    with pytest.raises(FeatureBuildError, match="DatetimeIndex"):
        compose_features(_frame().reset_index(), _config("a"), {"fn_": DeterministicFeatureBuilder(("fn_",))})
