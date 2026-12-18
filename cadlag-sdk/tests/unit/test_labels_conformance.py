# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the label builder look-ahead conformance check and the label value comparison."""




from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cadlag_sdk.labels import (
    BaseLabelBuilder,
    LabelBuildError,
    LabelConformanceError,
    LabelSchema,
    LabelSpec,
    check_label_builder_conformance,
)
from cadlag_sdk.labels.conformance import _values_match

Build = Callable[[pd.DataFrame], pd.DataFrame]


class Programmable(BaseLabelBuilder):
    """Test builder whose schema and build come from its params."""

    version = "1"

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        result: LabelSchema = params["schema"]
        return result

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        result: pd.DataFrame = params["build"](data)
        return result


PATH = f"{__name__}:Programmable"
CLOSE = [100.0, 102.0, 99.0, 99.0, 101.0, 100.0]


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-05", periods=n, freq="h", tz="UTC", name="timestamp")


def _data(n: int = 6) -> pd.DataFrame:
    close = (CLOSE * (n // len(CLOSE) + 1))[:n]
    return pd.DataFrame({"close": close, "provider": "test", "data_type": "ohlcv"}, index=_index(n))


def _schema(
    column_type: str = "float", *, horizon: int = 1, sampling: str = "every_bar", name: str = "y"
) -> LabelSchema:
    column: dict[str, Any] = {"name": name, "type": column_type}
    if column_type == "class":
        column["n_classes"] = 3
    return LabelSchema.model_validate({"columns": [column], "horizon": horizon, "sampling": sampling})


def _spec(schema: LabelSchema, build: Build) -> LabelSpec:
    return LabelSpec(name="lbl", builder=PATH, params={"schema": schema, "build": build})


def _forward(horizon: int, calls: list[int] | None = None) -> Build:
    def build(data: pd.DataFrame) -> pd.DataFrame:
        if calls is not None:
            calls.append(len(data))
        return pd.DataFrame({"y": data["close"].shift(-horizon)}, index=data.index)

    return build


def _forward_spec(horizon: int = 1, calls: list[int] | None = None) -> LabelSpec:
    return _spec(_schema(horizon=horizon), _forward(horizon, calls))


def _ts(n: int, position: int) -> str:
    return re.escape(str(_index(n)[position]))


def _by_length(full_n: int, full: Build, truncated: Build) -> Build:
    """A build that computes *full* on the whole input and *truncated* on any shorter input."""
    return lambda data: full(data) if len(data) == full_n else truncated(data)


def _const(values: list[Any], dtype: str = "float64") -> Build:
    return lambda data: pd.DataFrame({"y": pd.array(values[: len(data)], dtype=dtype)}, index=data.index)


# --- positions --------------------------------------------------------------------------------


@pytest.mark.parametrize(("n", "horizon", "check_rows"), [(100, 0, 7), (100, 3, 5), (40, 1, 9), (1000, 5, 64)])
def test_positions_follow_the_integer_spread_formula(n: int, horizon: int, check_rows: int) -> None:
    calls: list[int] = []
    positions = check_label_builder_conformance(_data(n), _forward_spec(horizon, calls), check_rows)

    first, last = 0, n - 1 - horizon
    assert positions == [first + i * (last - first) // (check_rows - 1) for i in range(check_rows)]
    assert len(set(positions)) == check_rows
    # one full computation, then one per position on the input truncated after t + horizon
    assert calls == [n] + [t + horizon + 1 for t in positions]


def test_positions_include_first_sample_and_last_eligible_row() -> None:
    positions = check_label_builder_conformance(_data(50), _forward_spec(2), 5)

    assert positions[0] == 0
    assert positions[-1] == 50 - 1 - 2
    assert positions == sorted(positions)


def test_positions_are_python_ints() -> None:
    positions = check_label_builder_conformance(_data(30), _forward_spec(1), 4)

    assert all(type(position) is int for position in positions)


def test_short_range_checks_every_position() -> None:
    assert check_label_builder_conformance(_data(6), _forward_spec(1), 10) == [0, 1, 2, 3, 4]
    assert check_label_builder_conformance(_data(6), _forward_spec(1), 5) == [0, 1, 2, 3, 4]
    assert check_label_builder_conformance(_data(6), _forward_spec(1), 2) == [0, 4]


def test_empty_range_raises() -> None:
    # events sampling: the only sample is at row 5, within the last 2 rows
    spec = _spec(_schema(horizon=2, sampling="events"), _const([np.nan] * 5 + [1.0]))

    with pytest.raises(LabelBuildError, match="no row to check") as caught:
        check_label_builder_conformance(_data(6), spec, 4)
    assert not isinstance(caught.value, LabelConformanceError)


def test_events_builder_first_sample_starts_the_range() -> None:
    def build(data: pd.DataFrame) -> pd.DataFrame:
        label = data["close"].shift(-1)
        label.iloc[:3] = np.nan
        return pd.DataFrame({"y": label}, index=data.index)

    spec = _spec(_schema(horizon=1, sampling="events"), build)

    assert check_label_builder_conformance(_data(20), spec, 100) == list(range(3, 19))
    assert check_label_builder_conformance(_data(20), spec, 3) == [3, 3 + 15 // 2, 18]


# --- look-ahead and statelessness ------------------------------------------------------------


def test_builder_reading_past_horizon_fails_naming_column_and_timestamp() -> None:
    def build(data: pd.DataFrame) -> pd.DataFrame:
        close = data["close"]
        # reads t + 2 while declaring horizon 1, falling back to t + 1 at the end
        label = close.shift(-2).fillna(close.shift(-1))
        return pd.DataFrame({"ret": label}, index=data.index)

    spec = _spec(_schema(horizon=1, name="ret"), build)

    with pytest.raises(LabelConformanceError, match=rf"label column 'ret' at {_ts(6, 0)}"):
        check_label_builder_conformance(_data(6), spec, 5)


def test_builder_fitting_on_whole_input_fails() -> None:
    def build(data: pd.DataFrame) -> pd.DataFrame:
        close = data["close"]
        return pd.DataFrame({"y": close - close.mean()}, index=data.index)

    spec = _spec(_schema(horizon=0), build)

    with pytest.raises(LabelConformanceError, match=rf"'y' at {_ts(6, 0)}.*the whole input"):
        check_label_builder_conformance(_data(6), spec, 3)


def test_truncated_rule_error_is_reported_as_conformance_error() -> None:
    # on a truncated input the builder returns +Inf, which breaks label rule 2
    full = _const([1.0, 2.0, 3.0, 4.0, 5.0, np.nan])
    spec = _spec(_schema(), _by_length(6, full, _const([math.inf] * 6)))

    with pytest.raises(LabelConformanceError, match=rf"checking {_ts(6, 0)}.*infinite") as caught:
        check_label_builder_conformance(_data(6), spec, 3)
    assert isinstance(caught.value.__cause__, LabelBuildError)


def test_events_null_rows_inside_the_range_are_checked() -> None:
    # events: rows 2 and 4 are samples; row 3 is null in the full and the truncated computation
    values = [np.nan, np.nan, 1.0, np.nan, 2.0, np.nan]
    spec = _spec(_schema(horizon=1, sampling="events"), _const(values))

    assert check_label_builder_conformance(_data(6), spec, 10) == [2, 3, 4]


# --- value comparison -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b"),
    [
        (1.0, 1.0 + 1e-10),
        (1e-3, 1e-3 + 1.5e-12),
        (1e9, 1e9 + 0.5),
        (1e9, 1e9 + 2.0),
        (0.0, 1e-12),
        (0.0, 2e-12),
        (-5.0, -5.0 - 6e-9),
    ],
)
def test_float_comparison_is_symmetric_math_isclose(a: float, b: float) -> None:
    expected = math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)

    assert _values_match(a, b, "float") is expected
    assert _values_match(b, a, "float") is expected


def test_float_comparison_is_not_numpy_isclose() -> None:
    # numpy adds the tolerances (1e-12 + 1e-9 * |b|, about 2e-12 here); math.isclose takes the larger
    a, b = 1e-3, 1e-3 + 1.5e-12
    assert np.isclose(a, b, rtol=1e-9, atol=1e-12)
    assert not _values_match(a, b, "float")

    spec = _spec(_schema(horizon=0), _by_length(6, _const([a] * 6), _const([b] * 6)))
    with pytest.raises(LabelConformanceError, match="'y'"):
        check_label_builder_conformance(_data(6), spec, 2)


@pytest.mark.parametrize(("offset", "passes"), [(0.9e-9, True), (1.1e-9, False)])
def test_float_comparison_tolerance_boundary(offset: float, passes: bool) -> None:
    base = 1000.0
    full = _const([base] * 6)
    spec = _spec(_schema(horizon=0), _by_length(6, full, _const([base * (1 + offset)] * 6)))

    if passes:
        assert check_label_builder_conformance(_data(6), spec, 3) == [0, 2, 5]
    else:
        with pytest.raises(LabelConformanceError, match=rf"'y' at {_ts(6, 0)}"):
            check_label_builder_conformance(_data(6), spec, 3)


def test_float_comparison_absolute_tolerance_near_zero() -> None:
    assert _values_match(0.0, 1e-12, "float")
    assert not _values_match(0.0, 1.01e-12, "float")
    assert _values_match(np.float64(2.0), 2.0, "float")


def test_class_and_null_positions_must_match_exactly() -> None:
    assert _values_match(np.nan, pd.NA, "float")
    assert _values_match(None, pd.NA, "class")
    assert not _values_match(np.nan, 0.0, "float")
    assert not _values_match(1, pd.NA, "class")
    assert _values_match(np.int64(2), 2, "class")
    assert not _values_match(2, 1, "class")

    # a class value that changes under truncation
    classes = _spec(_schema("class", horizon=0), _by_length(6, _const([1] * 6, "int64"), _const([2] * 6, "int64")))
    with pytest.raises(LabelConformanceError, match=rf"'y' at {_ts(6, 0)}.*gives 1.*gives 2"):
        check_label_builder_conformance(_data(6), classes, 2)

    # a null that becomes a value under truncation (events sampling allows the null)
    full = _const([1.0, np.nan, 3.0, 4.0, 5.0, 6.0])
    nulls = _spec(_schema(horizon=0, sampling="events"), _by_length(6, full, _const([1.0] * 6)))
    with pytest.raises(LabelConformanceError, match=rf"'y' at {_ts(6, 1)}.*gives None.*gives 1\.0"):
        check_label_builder_conformance(_data(6), nulls, 10)


# --- arguments and the conforming case -------------------------------------------------------


@pytest.mark.parametrize(
    "check_rows", [1, 0, -3, True, False, np.bool_(True), np.int64(1), 2.0, np.float64(5.0), "5", None]
)
def test_check_rows_below_two_is_refused(check_rows: Any) -> None:
    calls: list[int] = []

    with pytest.raises(ValueError, match="check_rows must be an integer of at least 2"):
        check_label_builder_conformance(_data(6), _forward_spec(1, calls), check_rows)
    assert calls == []


@pytest.mark.parametrize("check_rows", [np.int64(3), np.int32(3), np.uint8(3)])
def test_check_rows_accepts_numpy_integers(check_rows: Any) -> None:
    positions = check_label_builder_conformance(_data(6), _forward_spec(1), check_rows)

    assert positions == [0, 2, 4]
    assert all(type(position) is int for position in positions)


def test_check_rows_error_names_the_received_type() -> None:
    check_rows: Any = np.int64(1)

    with pytest.raises(ValueError, match=r"got 1 \(int64\)"):
        check_label_builder_conformance(_data(6), _forward_spec(1), check_rows)


def test_builder_exception_on_truncated_input_is_a_conformance_error() -> None:
    def build(data: pd.DataFrame) -> pd.DataFrame:
        if len(data) < 5:
            raise IndexError("needs 5 rows")
        return _forward(1)(data)

    spec = _spec(_schema(horizon=1), build)

    with pytest.raises(
        LabelConformanceError, match=rf"truncated after {_ts(6, 1)}, checking {_ts(6, 0)}: IndexError: needs 5 rows"
    ) as caught:
        check_label_builder_conformance(_data(6), spec, 3)
    assert isinstance(caught.value.__cause__, IndexError)


def test_full_input_rule_error_is_a_build_error() -> None:
    spec = _spec(_schema(), _const([1.0, np.nan, 3.0, 4.0, 5.0, np.nan]))

    with pytest.raises(LabelBuildError, match="is null at") as caught:
        check_label_builder_conformance(_data(6), spec, 3)
    assert not isinstance(caught.value, LabelConformanceError)


def test_conforming_builder_returns_checked_positions() -> None:
    data = _data(60)

    assert check_label_builder_conformance(data, _forward_spec(3), 4) == [0, 18, 37, 56]
    # the caller's frame is left untouched, provenance columns included
    assert list(data.columns) == ["close", "provider", "data_type"]
    assert len(data) == 60
