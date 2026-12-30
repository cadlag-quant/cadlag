# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for public synthetic data fixtures."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

from cadlag_sdk.labels import LabelSpec, check_label_builder_conformance, compose_labels
from cadlag_starter.data import load_sample_ohlcv, sample_asset_path, write_sample_ohlcv

if TYPE_CHECKING:
    from pathlib import Path

# An ordinary threshold for hourly bars: a one-bar move of 0.2 % in either direction.
_LARGE_MOVE: dict[str, Any] = {"source": "close", "threshold": 0.002, "bars_ahead": 2, "name": "large_move"}


def _sample_frame(rows: int | None, tmp_path: Path) -> pd.DataFrame:
    """Return the packaged sample when *rows* is None, else a freshly generated one of *rows* rows."""
    frame = (
        load_sample_ohlcv()
        if rows is None
        else load_sample_ohlcv(write_sample_ohlcv(tmp_path / "s.parquet", rows=rows))
    )
    return frame.set_index("timestamp")[["open", "high", "low", "close", "volume"]]


def test_load_sample_ohlcv_from_packaged_parquet() -> None:
    frame = load_sample_ohlcv()

    assert sample_asset_path().exists()
    assert len(frame) >= 200
    assert list(frame.columns[:8]) == ["timestamp", "symbol", "interval", "open", "high", "low", "close", "volume"]
    assert frame["timestamp"].is_monotonic_increasing
    assert set(frame["symbol"]) == {"CADLAGDEMO"}


def test_load_sample_ohlcv_opens_no_python_file(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError(f"opened a Python file: {args}")

    # Arrow's threads can still hold a Python file when the interpreter exits, which aborts the process.
    monkeypatch.setattr("builtins.open", refuse)

    assert len(load_sample_ohlcv()) >= 200


def test_fixture_accessor_rejects_unknown_fixture() -> None:
    with pytest.raises(ValueError, match="Unknown Cadlag Starter fixture"):
        sample_asset_path("missing")


def test_sample_fixture_has_public_synthetic_metadata(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = write_sample_ohlcv(tmp_path / "sample.parquet", rows=40)
    frame = load_sample_ohlcv(path)

    assert frame.attrs["fixture_kind"] == "public_synthetic_ohlcv"
    assert set(frame["provider"]) == {"synthetic"}
    assert set(frame["data_type"]) == {"ohlcv"}


def test_sample_symbol_is_cadlagdemo(tmp_path) -> None:  # type: ignore[no-untyped-def]
    shipped = load_sample_ohlcv()
    fresh = load_sample_ohlcv(write_sample_ohlcv(tmp_path / "sample.parquet", rows=40))

    for frame in (shipped, fresh):
        assert set(frame["symbol"]) == {"CADLAGDEMO"}
        assert frame.attrs["symbol"] == "CADLAGDEMO"


def test_sample_asset_matches_generator_and_has_no_retired_symbol(tmp_path) -> None:  # type: ignore[no-untyped-def]
    shipped_path = sample_asset_path()
    shipped = pd.read_parquet(shipped_path)
    fresh = pd.read_parquet(write_sample_ohlcv(tmp_path / "sample.parquet", rows=len(shipped)))

    # Built from parts so the retired name appears in no product file.
    retired = b"qos" + b"demo"
    assert retired not in shipped_path.read_bytes().lower()
    pd.testing.assert_frame_equal(shipped, fresh, check_exact=True)


def test_sample_is_the_first_rows_of_a_longer_sample(tmp_path: Path) -> None:
    shipped = pd.read_parquet(sample_asset_path())
    longer = pd.read_parquet(write_sample_ohlcv(tmp_path / "longer.parquet", rows=720))

    pd.testing.assert_frame_equal(shipped, longer.head(len(shipped)), check_exact=True)


@pytest.mark.parametrize("rows", [None, 720], ids=["packaged", "rows_720"])
def test_sample_has_large_moves_of_both_directions_at_an_ordinary_threshold(rows: int | None, tmp_path: Path) -> None:
    frame = _sample_frame(rows, tmp_path)
    spec = LabelSpec(name="large_move", builder="cadlag_starter.labels:LargeMoveDirection", params=_LARGE_MOVE)

    checked = check_label_builder_conformance(frame, spec, check_rows=40)
    labels = compose_labels(frame, spec)["large_move"].dropna()
    change = frame["close"].pct_change(fill_method=None)

    assert len(checked) == 40
    assert set(labels.astype(int)) == {0, 1}
    assert (change >= _LARGE_MOVE["threshold"]).sum() >= 10
    assert (change <= -_LARGE_MOVE["threshold"]).sum() >= 10


@pytest.mark.parametrize("rows", [None, 720], ids=["packaged", "rows_720"])
def test_sample_bars_have_market_like_moves_and_ranges(rows: int | None, tmp_path: Path) -> None:
    frame = _sample_frame(rows, tmp_path)
    move = frame["close"].pct_change(fill_method=None).abs().dropna()
    bar_range = (frame["high"] - frame["low"]) / frame["close"]

    # Hourly moves and bar ranges of a liquid market: about 0.05 % to 1 % of the price.
    assert 0.0005 <= float(move.median()) <= 0.01
    assert 0.0005 <= float(bar_range.median()) <= 0.01
    assert float(bar_range.median()) <= 5 * float(move.median())
    assert (frame["high"] >= np.maximum(frame["open"], frame["close"])).all()
    assert (frame["low"] <= np.minimum(frame["open"], frame["close"])).all()
    assert (frame["low"] > 0).all()
