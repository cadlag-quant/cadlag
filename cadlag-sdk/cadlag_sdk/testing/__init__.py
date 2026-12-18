# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Cadlag SDK — pytest fixtures for contract testing.

Exposed via ``cadlag.testing`` entry point so CE and extension test suites
can share canonical test objects without duplicating fixture code.
"""





from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from cadlag_sdk.features import BaseFeatureBuilder

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cadlag_sdk.features import FeatureSettingDef


@pytest.fixture()
def sample_ohlcv_bar() -> dict[str, Any]:
    """Return a single OHLCV bar as a plain dict.

    Suitable for unit tests that need a minimal market data payload without
    requiring live data or a real QuestDB connection.
    """
    return {
        "symbol": "BTCUSDT",
        "timestamp": pd.Timestamp("2024-01-01 00:00:00", tz="UTC"),
        "open": 42_000.0,
        "high": 42_500.0,
        "low": 41_800.0,
        "close": 42_200.0,
        "volume": 1_234.56,
    }


@pytest.fixture()
def sample_ohlcv_dataframe() -> pd.DataFrame:
    """Return 100 bars of synthetic OHLCV data with a UTC DatetimeIndex."""
    rng = np.random.default_rng(0)
    n = 100
    close = 40_000.0 + np.cumsum(rng.normal(0, 100, n))
    high = close + rng.uniform(50, 300, n)
    low = close - rng.uniform(50, 300, n)
    open_ = close + rng.normal(0, 50, n)
    volume = rng.uniform(500, 5_000, n)
    idx = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


@pytest.fixture()
def sample_prediction_output() -> dict[str, Any]:
    """Return a minimal PredictionOutput-compatible dict.

    Fields match the canonical PredictionOutput domain model.
    Discriminated by ``output_type="classification"``.
    """



    return {
        "output_type": "classification",
        "predicted_class": 1,
        "probabilities": {0: 0.25, 1: 0.75},
        "predicted_value": None,
        "predicted_values": None,
        "raw_output": {"logits": [0.25, 0.75]},
        "confidence": 0.75,
        "model_version": "test-model-v1.0",
        "timestamp": datetime(2024, 1, 1, 1, 0, 0, tzinfo=UTC),
        "metadata": None,
    }


@pytest.fixture()
def mock_model_runtime() -> MagicMock:
    """Return a MagicMock that satisfies the ModelRuntime protocol.

    Stubs ``predict()`` to return a canonical PredictionOutput-shaped dict
    (classification, confidence=0.80).
    """

    runtime = MagicMock()
    runtime.predict.return_value = {
        "output_type": "classification",
        "predicted_class": 1,
        "probabilities": {0: 0.20, 1: 0.80},
        "predicted_value": None,
        "predicted_values": None,
        "raw_output": {},
        "confidence": 0.80,
        "model_version": "mock-model-v1.0",
        "timestamp": datetime(2024, 1, 1, 1, 0, 0, tzinfo=UTC),
        "metadata": None,
    }
    return runtime


class DeterministicFeatureBuilder(BaseFeatureBuilder):
    """Deterministic, causal feature builder for tests.

    Handles group keys starting with ``"test_"`` by default. Each setting
    outputs the trailing mean of its ``source`` column (default ``close``) over
    ``window`` rows (default 1), so the first ``window - 1`` rows are warmup.
    Every declared name of a setting receives the same values.
    """

    prefixes: tuple[str, ...] = ("test_",)

    def __init__(self, prefixes: tuple[str, ...] | None = None) -> None:
        if prefixes is not None:
            self.prefixes = prefixes

    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        """Compute trailing means of each setting's source column."""
        output = pd.DataFrame(index=data.index)
        for setting in settings:
            window = int((setting.model_extra or {}).get("window", 1))
            values = self.source_column(data, setting).rolling(window, min_periods=window).mean()
            for name in setting.name:
                output[name] = values
        return output
