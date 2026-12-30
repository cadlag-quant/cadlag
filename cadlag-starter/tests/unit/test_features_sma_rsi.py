# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the Starter SMA/RSI feature recipe."""

from __future__ import annotations

import pandas as pd
import pytest

from cadlag_sdk.features import FeatureConfig, compose_features, compose_features_for_bar
from cadlag_starter.features.sma_rsi import build_sma_rsi_feature_config, feature_config_payload


def test_build_sma_rsi_feature_config_returns_sdk_feature_config() -> None:
    config = build_sma_rsi_feature_config(fast_window=5, slow_window=20, rsi_window=7)

    assert isinstance(config, FeatureConfig)
    assert set(config.groups) == {"ta_SMA", "ta_RSI"}
    assert config.extras["feature_names"] == ["sma_fast", "sma_slow", "rsi"]
    assert not hasattr(config, "target_column")
    assert "target_column" not in config.model_dump(mode="json")


def test_feature_config_payload_uses_public_feature_names() -> None:
    payload = feature_config_payload(name="starter_demo_features", fast_window=5, slow_window=20, rsi_window=7)
    feature_config = payload["feature_config"]

    assert payload["name"] == "starter_demo_features"
    assert feature_config["extras"]["feature_names"] == ["sma_fast", "sma_slow", "rsi"]


def test_feature_config_payload_carries_no_target_column() -> None:
    payload = feature_config_payload(name="starter_demo_features", fast_window=5, slow_window=20, rsi_window=7)

    assert "target_column" not in payload
    assert "target_column" not in payload["feature_config"]


def test_invalid_windows_are_rejected() -> None:
    with pytest.raises(ValueError, match="slow_window"):
        build_sma_rsi_feature_config(fast_window=10, slow_window=10)
    with pytest.raises(ValueError, match="fast_window"):
        build_sma_rsi_feature_config(fast_window=1, slow_window=10)
    with pytest.raises(ValueError, match="rsi_window"):
        build_sma_rsi_feature_config(rsi_window=1)


def test_sma_rsi_feature_config_executes_through_sdk_engine() -> None:
    config = build_sma_rsi_feature_config(fast_window=5, slow_window=20, rsi_window=7)
    frame = _ohlcv_frame(rows=32)

    result = compose_features(frame, config)

    assert result.feature_names == ["sma_fast", "sma_slow", "rsi"]
    assert result.lookback == 19
    assert list(result.frame.columns[-3:]) == ["sma_fast", "sma_slow", "rsi"]
    assert not result.frame[["sma_fast", "sma_slow", "rsi"]].isna().any().any()
    assert result.frame["sma_fast"].iloc[0] == frame["close"].iloc[15:20].mean()


def test_the_demo_windows_trim_the_slow_window_less_one() -> None:
    payload = feature_config_payload(fast_window=10, slow_window=30, rsi_window=14)
    frame = _ohlcv_frame(rows=40)

    result = compose_features(frame, FeatureConfig.model_validate(payload["feature_config"]))

    assert result.lookback == 29
    assert len(result.frame) == 40 - 29


def test_sma_rsi_feature_config_supports_single_bar_computation() -> None:
    rows = _ohlcv_frame(rows=22).reset_index()
    records = rows.rename(columns={"index": "timestamp"}).to_dict("records")
    config = build_sma_rsi_feature_config(fast_window=5, slow_window=20)

    result = compose_features_for_bar(records[-1], records[:-1], config)

    assert {"sma_fast", "sma_slow", "rsi"}.issubset(result)
    assert compose_features_for_bar(records[5], records[:5], config) == {}


def _ohlcv_frame(*, rows: int) -> pd.DataFrame:
    index = pd.date_range("2024-01-01T00:00:00Z", periods=rows, freq="h")
    close = pd.Series([100.0 + float(i) for i in range(rows)], index=index)
    return pd.DataFrame(
        {
            "open": close - 0.2,
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": [1000.0 + float(i) for i in range(rows)],
        },
        index=index,
    )
