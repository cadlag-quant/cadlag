# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the Starter TA-Lib and scikit-learn example feature builders."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cadlag_sdk.features import (
    FeatureBuildError,
    check_builder_conformance,
    compose_features,
    discover_feature_builders,
)
from cadlag_starter.data import load_sample_ohlcv
from cadlag_starter.features import TechnicalFeatureBuilder
from cadlag_starter.features.sklearn_builders import SklearnFeatureBuilder
from cadlag_starter.features.talib_builders import TalibFeatureBuilder

_GOLDEN = Path(__file__).resolve().parent / "fixtures" / "starting_point_feature_values.json"

_MACD = {"name": ["macd", "macdsignal", "macdhist"], "fastperiod": 12, "slowperiod": 26, "signalperiod": 9}
_ATR = {"name": ["atr_14"], "timeperiod": 14}
_BBANDS = {"name": ["bb_upper", "bb_middle", "bb_lower"], "timeperiod": 20, "nbdevup": 2, "nbdevdn": 2}
_TREND = {"name": ["trend_slope", "trend_r2"], "window": 20}


def _sample() -> pd.DataFrame:
    return load_sample_ohlcv().set_index("timestamp")[["open", "high", "low", "close", "volume"]]


def _compose(group: str, setting: dict[str, Any]) -> pd.DataFrame:
    sample = _sample()
    config = {"groups": {group: {"settings": [setting]}}}
    return compose_features(sample, config, discover_feature_builders()).frame.reindex(sample.index)


def test_talib_builders_match_starting_point_golden_values() -> None:
    pytest.importorskip("talib")
    golden = dict(json.loads(_GOLDEN.read_text(encoding="utf-8")))["talib"]

    for group, setting in (("ta_MACD", _MACD), ("ta_ATR", _ATR), ("ta_BBANDS", _BBANDS)):
        frame = _compose(group, setting)
        for name in setting["name"]:
            expected = np.array([np.nan if value is None else value for value in golden[name]])
            np.testing.assert_allclose(frame[name].to_numpy(), expected, rtol=0.0, atol=1e-9, equal_nan=True)


def test_talib_builder_reads_declared_source() -> None:
    pytest.importorskip("talib")
    sample = _sample()
    on_open = _compose("ta_BBANDS", {**_BBANDS, "source": ["open"]})
    expected_middle = sample["open"].rolling(20).mean()

    np.testing.assert_allclose(
        on_open["bb_middle"].to_numpy(), expected_middle.to_numpy(), rtol=0.0, atol=1e-9, equal_nan=True
    )
    with pytest.raises(FeatureBuildError, match="source column 'vwap'"):
        _compose("ta_MACD", {**_MACD, "source": ["vwap"]})
    with pytest.raises(FeatureBuildError, match="high, low and close"):
        _compose("ta_ATR", {**_ATR, "source": ["close"]})


def test_longest_prefix_routes_ta_macd_to_talib_builder() -> None:
    builders = discover_feature_builders()

    for group in ("ta_MACD", "ta_ATR", "ta_BBANDS"):
        assert isinstance(builders.resolve(group), TalibFeatureBuilder)
    assert isinstance(builders.resolve("ta_SMA"), TechnicalFeatureBuilder)
    assert isinstance(builders.resolve("ta_RSI"), TechnicalFeatureBuilder)
    assert isinstance(builders.resolve("sk_TREND"), SklearnFeatureBuilder)
    with pytest.raises(FeatureBuildError, match="'ta_MACDEXT': unsupported indicator"):
        _compose("ta_MACDEXT", _MACD)


def test_sklearn_trend_matches_closed_form_ols() -> None:
    pytest.importorskip("sklearn")
    sample = _sample()
    window = _TREND["window"]
    frame = _compose("sk_TREND", _TREND)

    closes = sample["close"].to_numpy(dtype="float64")
    positions = np.arange(window, dtype="float64")
    centered = positions - positions.mean()
    for end in range(window, len(closes) + 1):
        target = closes[end - window : end]
        slope = float(centered @ (target - target.mean()) / (centered @ centered))
        r_squared = float(np.corrcoef(positions, target)[0, 1] ** 2)
        assert frame["trend_slope"].iloc[end - 1] == pytest.approx(slope, rel=1e-9, abs=1e-12)
        assert frame["trend_r2"].iloc[end - 1] == pytest.approx(r_squared, rel=1e-9, abs=1e-12)
    assert frame["trend_slope"].iloc[: window - 1].isna().all()
    assert frame["trend_r2"].iloc[: window - 1].isna().all()


def test_sklearn_builder_rejects_unsupported_indicator() -> None:
    # The builder rejects the indicator before it imports scikit-learn, so this needs no extra.
    with pytest.raises(FeatureBuildError, match="'sk_CLUSTER': unsupported indicator"):
        _compose("sk_CLUSTER", _TREND)


def test_sklearn_builder_rejects_short_window() -> None:
    pytest.importorskip("sklearn")
    with pytest.raises(FeatureBuildError, match="at least 2"):
        _compose("sk_TREND", {**_TREND, "window": 1})


def test_optional_builders_pass_sdk_conformance() -> None:
    pytest.importorskip("talib")
    pytest.importorskip("sklearn")
    sample = _sample()

    for group, setting in (("ta_MACD", _MACD), ("ta_ATR", _ATR), ("ta_BBANDS", _BBANDS)):
        check_builder_conformance(TalibFeatureBuilder(), sample, group, {"settings": [setting]})
    check_builder_conformance(
        SklearnFeatureBuilder(),
        sample,
        "sk_TREND",
        {"settings": [_TREND, {"name": ["open_slope", "open_r2"], "window": 5, "source": ["open"]}]},
    )


def test_talib_builder_reports_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "talib", None)

    with pytest.raises(FeatureBuildError, match=r"'ta_MACD' needs TA-Lib; install it with cadlag-starter\[ta\]"):
        _compose("ta_MACD", _MACD)


def test_sklearn_builder_reports_missing_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "sklearn", None)
    monkeypatch.setitem(sys.modules, "sklearn.linear_model", None)

    with pytest.raises(
        FeatureBuildError, match=r"'sk_TREND' needs scikit-learn; install it with cadlag-starter\[sklearn\]"
    ):
        _compose("sk_TREND", _TREND)


def test_discovery_imports_no_optional_library() -> None:
    # A fresh interpreter, because this process may already have imported the libraries.
    script = (
        "import sys\n"
        "import cadlag_starter\n"
        "from cadlag_sdk.features import discover_feature_builders\n"
        "builders = discover_feature_builders()\n"
        "for group in ('raw_pct', 'ta_RSI', 'ta_MACD', 'sk_TREND'):\n"
        "    builders.resolve(group)\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in {'talib', 'sklearn'})\n"
        "print(','.join(loaded))\n"
    )

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, check=False)

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
