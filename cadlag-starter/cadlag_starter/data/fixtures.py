# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Deterministic synthetic OHLCV fixtures for demos and tests."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
import pyarrow as pa

_FIXTURE_NAME: Final = "sample_ohlcv"
_METADATA: Final[dict[str, str]] = {
    "fixture_name": _FIXTURE_NAME,
    "fixture_kind": "public_synthetic_ohlcv",
    "symbol": "CADLAGDEMO",
    "interval": "H1",
}


def sample_asset_path(name: str = _FIXTURE_NAME) -> Path:
    """Return the path to a bundled sample asset."""
    if name != _FIXTURE_NAME:
        raise ValueError(f"Unknown Cadlag Starter fixture: {name}")
    return Path(__file__).resolve().parent / "assets" / f"{_FIXTURE_NAME}.parquet"


def load_sample_ohlcv(name_or_path: str | Path = _FIXTURE_NAME) -> pd.DataFrame:
    """Load the bundled synthetic OHLCV sample or a compatible Parquet file."""
    path = (
        sample_asset_path(name_or_path)
        if isinstance(name_or_path, str) and name_or_path == _FIXTURE_NAME
        else Path(name_or_path)
    )
    if not path.exists():
        raise ValueError(f"OHLCV fixture does not exist: {path}")
    # Arrow opens the file itself: a Python file that its threads still hold at exit can abort the process.
    with pa.OSFile(str(path)) as source:
        frame = pd.read_parquet(source)
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame.attrs.update(_METADATA)
    return frame


def write_sample_ohlcv(path: str | Path, *, rows: int = 240) -> Path:
    """Write a deterministic public synthetic OHLCV Parquet fixture."""
    if rows < 32:
        raise ValueError("rows must be at least 32")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Each series draws from its own stream of the one seed, so a shorter sample is exactly the first rows of a
    # longer one, and ingesting both stores the same bar at each shared timestamp.
    returns_rng, open_rng, wick_rng, volume_rng = (
        np.random.default_rng(stream) for stream in np.random.SeedSequence(20260523).spawn(4)
    )
    # Microsecond timestamps, so pandas 2 and pandas 3 write the same file schema.
    timestamp = pd.date_range("2025-07-01T00:00:00Z", periods=rows, freq="h", unit="us")
    # Hourly log returns from a Student-t of 4 degrees of freedom, scaled to a 0.25 % standard deviation:
    # most bars move 0.05 % to 0.5 % and a few move more than 1 %, as in a liquid market.
    returns = returns_rng.standard_t(4, size=rows) * (0.0025 / np.sqrt(2.0))
    close = 100.0 * np.exp(np.cumsum(returns))
    previous_close = np.concatenate(([100.0], close[:-1]))
    # Each bar opens near the previous close, and its high and low reach a little past its open and close.
    open_ = previous_close * np.exp(open_rng.normal(loc=0.0, scale=0.0003, size=rows))
    wicks = np.abs(wick_rng.normal(loc=0.0, scale=0.0012, size=(rows, 2)))
    high = np.maximum(open_, close) * (1.0 + wicks[:, 0])
    low = np.minimum(open_, close) * (1.0 - wicks[:, 1])
    volume = volume_rng.integers(900, 3200, size=rows)

    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "symbol": _METADATA["symbol"],
            "interval": _METADATA["interval"],
            "open": open_.round(5),
            "high": high.round(5),
            "low": low.round(5),
            "close": close.round(5),
            "volume": volume.astype("int64"),
            "provider": "synthetic",
            "data_type": "ohlcv",
        }
    )
    frame.attrs.update(_METADATA)
    frame.to_parquet(output_path, index=False)
    return output_path
