# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the Starter core feature builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cadlag_sdk.features import (
    FeatureBuildError,
    check_builder_conformance,
    compose_features,
    compose_features_for_bar,
    discover_feature_builders,
    feature_config_hash,
)
from cadlag_starter.data import load_sample_ohlcv
from cadlag_starter.features import (
    ReturnsFeatureBuilder,
    TechnicalFeatureBuilder,
    feature_config_payload,
    list_feature_builders,
)

_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "starting_point_feature_values.json"


def _golden() -> dict[str, Any]:
    return dict(json.loads(_GOLDEN.read_text(encoding="utf-8")))


def _sample() -> pd.DataFrame:
    return load_sample_ohlcv().set_index("timestamp")[["open", "high", "low", "close", "volume"]]


def _builders() -> dict[str, Any]:
    return {prefix: builder for builder in list_feature_builders() for prefix in builder.prefixes}


def _single(group: str, setting: dict[str, Any]) -> pd.Series:
    config = {"groups": {group: {"settings": [setting]}}}
    result = compose_features(_sample(), config, _builders())
    return result.frame[setting["name"][0]].reindex(_sample().index)


def _assert_matches(actual: pd.Series, expected: list[float | None]) -> None:
    expected_values = np.array([np.nan if value is None else value for value in expected])
    np.testing.assert_allclose(actual.to_numpy(), expected_values, rtol=0.0, atol=1e-9, equal_nan=True)


def test_starter_builders_match_starting_point_golden_values() -> None:
    golden = _golden()
    assert golden["sample_timestamps"] == [ts.isoformat() for ts in _sample().index]

    _assert_matches(_single("raw_pct", {"name": ["close_pct"]}), golden["core"]["close_pct"])
    _assert_matches(_single("ta_SMA", {"name": ["sma_10"], "timeperiod": 10}), golden["core"]["sma_10"])
    _assert_matches(_single("ta_SMA", {"name": ["sma_30"], "timeperiod": 30}), golden["core"]["sma_30"])
    _assert_matches(_single("ta_RSI", {"name": ["rsi_14"], "timeperiod": 14}), golden["core"]["rsi_14"])
    assert feature_config_hash(feature_config_payload()["feature_config"]) == golden["starter_recipe_feature_hash"]


def test_starter_builders_pass_sdk_conformance() -> None:
    sample = _sample()
    check_builder_conformance(
        ReturnsFeatureBuilder(), sample, "raw_pct", {"settings": [{"name": ["close_pct", "volume_pct"]}]}
    )
    check_builder_conformance(
        TechnicalFeatureBuilder(),
        sample,
        "ta_SMA",
        {"settings": [{"name": ["sma_fast"], "timeperiod": 10}, {"name": ["sma_slow"], "timeperiod": 30}]},
    )
    check_builder_conformance(
        TechnicalFeatureBuilder(), sample, "ta_RSI", {"settings": [{"name": ["rsi"], "timeperiod": 14}]}
    )


def test_ta_builder_rejects_unsupported_indicator() -> None:
    config = {"groups": {"ta_momentum": {"settings": [{"name": ["rsi_14"], "timeperiod": 14}]}}}

    with pytest.raises(FeatureBuildError, match="'ta_momentum': unsupported indicator"):
        compose_features(_sample(), config, _builders())


def test_ta_builder_uses_declared_source() -> None:
    on_open = _single("ta_RSI", {"name": ["rsi"], "timeperiod": 14, "source": ["open"]})
    on_close = _single("ta_RSI", {"name": ["rsi"], "timeperiod": 14})
    sma_high = _single("ta_SMA", {"name": ["sma"], "timeperiod": 5, "source": ["high"]})

    assert not np.allclose(on_open.dropna(), on_close.dropna())
    expected_high = _sample()["high"].rolling(5).mean()
    np.testing.assert_allclose(sma_high.to_numpy(), expected_high.to_numpy(), atol=1e-9, equal_nan=True)


def test_ta_builder_rejects_missing_source_column() -> None:
    with pytest.raises(FeatureBuildError, match="source column 'vwap'"):
        _single("ta_SMA", {"name": ["sma"], "timeperiod": 5, "source": ["vwap"]})


def test_returns_builder_rejects_unknown_name() -> None:
    with pytest.raises(FeatureBuildError, match="'hl_ratio'"):
        _single("raw_pct", {"name": ["hl_ratio"]})


def test_returns_builder_uses_declared_source() -> None:
    sample = _sample()
    config = {
        "groups": {
            "raw_pct": {
                "settings": [
                    {"name": ["close_pct"], "source": ["open"]},
                    {"name": ["high_ret", "low_ret"], "source": ["high", "low"]},
                ]
            }
        }
    }

    batch = compose_features(sample, config, discover_feature_builders()).frame.reindex(sample.index)

    for name, column in (("close_pct", "open"), ("high_ret", "high"), ("low_ret", "low")):
        expected = sample[column].pct_change(fill_method=None)
        np.testing.assert_allclose(batch[name].to_numpy(), expected.to_numpy(), rtol=0.0, atol=1e-12, equal_nan=True)
    assert not np.allclose(batch["close_pct"].iloc[1:], sample["close"].pct_change(fill_method=None).iloc[1:])

    records = sample.reset_index().to_dict("records")
    per_bar = compose_features_for_bar(records[-1], records[:-1], config, discover_feature_builders())
    for name in ("close_pct", "high_ret", "low_ret"):
        assert per_bar[name] == pytest.approx(batch[name].iloc[-1], abs=1e-12)


def test_returns_builder_rejects_missing_source_column() -> None:
    with pytest.raises(FeatureBuildError, match="source column 'vwap'"):
        _single("raw_pct", {"name": ["close_pct"], "source": ["vwap"]})

    records = _sample().reset_index().to_dict("records")
    config = {"groups": {"raw_pct": {"settings": [{"name": ["close_pct"], "source": ["vwap"]}]}}}
    with pytest.raises(FeatureBuildError, match="source column 'vwap'"):
        compose_features_for_bar(records[-1], records[:-1], config, discover_feature_builders())


def test_returns_builder_rejects_source_name_count_mismatch() -> None:
    with pytest.raises(FeatureBuildError, match="one column per name"):
        _single("raw_pct", {"name": ["open_pct", "close_pct"], "source": ["open"]})


def test_starter_provider_is_discovered() -> None:
    builders = discover_feature_builders()

    assert isinstance(builders.resolve("raw_pct"), ReturnsFeatureBuilder)
    assert isinstance(builders.resolve("ta_RSI"), TechnicalFeatureBuilder)
