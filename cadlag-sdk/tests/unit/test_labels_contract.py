# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the label spec types, builder resolution, composition and the sampling helper."""




from __future__ import annotations

import datetime
import re
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from cadlag_sdk.labels import (
    BaseLabelBuilder,
    LabelBuildError,
    LabelColumn,
    LabelSchema,
    LabelSpec,
    compose_labels,
    sample_window_ends,
)

Build = Callable[[pd.DataFrame], Any]
SchemaSource = LabelSchema | Callable[[], Any]


class Programmable(BaseLabelBuilder):
    """Test builder whose schema and build come from its params."""

    version = "1"

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        source = params["schema"]
        result: LabelSchema = source() if callable(source) else source
        return result

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        result: pd.DataFrame = params["build"](data)
        return result


class NotABuilder:
    version = "1"


class NoVersion(BaseLabelBuilder):
    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        raise AssertionError

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        raise AssertionError


class StillAbstract(BaseLabelBuilder):
    version = "1"

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        raise AssertionError


class NeedsArgument(Programmable):
    def __init__(self, scale: float) -> None:
        self.scale = scale


def not_a_class() -> None:
    """A function, not a builder class."""


_MODULE = __name__
PATH = f"{_MODULE}:Programmable"
CLOSE = [100.0, 102.0, 99.0, 99.0, 101.0, 100.0]


def _index(n: int, tz: Any = "UTC", name: str | None = "timestamp") -> pd.DatetimeIndex:
    return pd.date_range("2026-01-05", periods=n, freq="h", tz=tz, name=name)


def _data(n: int = 6, **extra: Any) -> pd.DataFrame:
    close = (CLOSE * (n // len(CLOSE) + 1))[:n]
    return pd.DataFrame({"close": close, **extra}, index=_index(n))


def _schema(
    *columns: tuple[str, str] | tuple[str, str, int], horizon: int = 1, sampling: str = "every_bar"
) -> LabelSchema:
    cols = [
        {"name": col[0], "type": col[1], **({"n_classes": col[2]} if len(col) == 3 else {})}
        for col in (columns or (("y", "float"),))
    ]
    return LabelSchema.model_validate({"columns": cols, "horizon": horizon, "sampling": sampling})


def _spec(schema: SchemaSource, build: Build, path: str = PATH) -> LabelSpec:
    return LabelSpec(name="lbl", builder=path, params={"schema": schema, "build": build})


def _cols(**values: Any) -> Build:
    """A build that returns the given column values on the input index."""
    return lambda data: pd.DataFrame(values, index=data.index)


def _forward(data: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"y": data["close"].shift(-1)}, index=data.index)


_FORWARD = _spec(_schema(), _forward)


def _ts(n: int, position: int) -> str:
    return re.escape(str(_index(n)[position]))


# --- spec types -------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["ret_5", "5x", "a.b-c_D", "a" * 128, "Z"])
def test_label_spec_name_rule_accepts_and_refuses(name: str) -> None:
    assert LabelSpec(name=name, builder=PATH, params={}).name == name
    for bad in ("", "_x", "-x", ".x", "a" * 129, "a b", "é", "a/b", "x\n"):
        with pytest.raises(ValidationError, match="label set name"):
            LabelSpec(name=bad, builder=PATH, params={})


def test_label_spec_name_is_case_sensitive() -> None:
    lower = LabelSpec(name="ret_5", builder=PATH, params={})
    upper = LabelSpec(name="RET_5", builder=PATH, params={})

    assert (lower.name, upper.name) == ("ret_5", "RET_5")
    assert lower != upper


def test_label_spec_refuses_unknown_and_missing_keys() -> None:
    with pytest.raises(ValidationError, match="extra"):
        LabelSpec.model_validate({"name": "a", "builder": PATH, "params": {}, "horizon": 1})
    for missing in ("name", "builder", "params"):
        payload = {"name": "a", "builder": PATH, "params": {}}
        del payload[missing]
        with pytest.raises(ValidationError, match=missing):
            LabelSpec.model_validate(payload)


def test_label_column_class_needs_n_classes_at_least_two() -> None:
    assert LabelColumn(name="c", type="class", n_classes=2).n_classes == 2
    for n_classes in (None, 0, 1, -3):
        with pytest.raises(ValidationError, match="n_classes of at least 2"):
            LabelColumn(name="c", type="class", n_classes=n_classes)
    with pytest.raises(ValidationError):
        LabelColumn.model_validate({"name": "c", "type": "class", "n_classes": True})


def test_label_column_float_refuses_n_classes() -> None:
    assert LabelColumn(name="f", type="float").n_classes is None
    with pytest.raises(ValidationError, match="takes no n_classes"):
        LabelColumn(name="f", type="float", n_classes=3)
    with pytest.raises(ValidationError):
        LabelColumn.model_validate({"name": "f", "type": "int"})


def test_label_schema_refuses_zero_or_duplicate_columns() -> None:
    with pytest.raises(ValidationError, match="at least 1"):
        LabelSchema(columns=[], horizon=1, sampling="every_bar")
    with pytest.raises(ValidationError, match="more than once"):
        _schema(("y", "float"), ("y", "class", 2))
    with pytest.raises(ValidationError):
        LabelSchema.model_validate({"columns": [{"name": "y", "type": "float"}], "horizon": 1, "sampling": "daily"})


def test_label_schema_refuses_negative_horizon() -> None:
    assert _schema(horizon=0).horizon == 0
    for horizon in (-1, True, 1.0):
        with pytest.raises(ValidationError):
            LabelSchema.model_validate(
                {"columns": [{"name": "y", "type": "float"}], "horizon": horizon, "sampling": "events"}
            )


# --- builder resolution -----------------------------------------------------------------------


def _compose_path(path: str) -> None:
    compose_labels(_data(), _spec(_schema(), _forward, path=path))


@pytest.mark.parametrize(
    "path",
    [
        "Programmable",
        f"{_MODULE}.Programmable",
        f"{_MODULE}:",
        ":Programmable",
        f"{_MODULE}:Programmable:x",
        f"{_MODULE}:Programmable.inner",
        f" {_MODULE}:Programmable",
        "a..b:C",
    ],
)
def test_builder_path_must_be_module_colon_class(path: str) -> None:
    with pytest.raises(LabelBuildError, match=r"must have the form 'package\.module:ClassName'") as info:
        _compose_path(path)
    assert repr(path) in str(info.value)


def test_builder_path_must_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(LabelBuildError, match="does not import") as info:
        _compose_path("no_such_label_pkg.labels:Builder")
    assert "'no_such_label_pkg.labels:Builder'" in str(info.value)

    (tmp_path / "broken_label_module.py").write_text("raise RuntimeError('boom at import')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "broken_label_module", raising=False)
    with pytest.raises(LabelBuildError, match=r"broken_label_module:Builder.*does not import: boom at import"):
        _compose_path("broken_label_module:Builder")


@pytest.mark.parametrize(
    "path",
    [
        f"{_MODULE}:NotABuilder",
        f"{_MODULE}:Missing",
        f"{_MODULE}:not_a_class",
        "cadlag_sdk.features:BaseFeatureBuilder",
    ],
)
def test_builder_path_must_name_a_label_builder(path: str) -> None:
    with pytest.raises(LabelBuildError, match="does not name a BaseLabelBuilder subclass") as info:
        _compose_path(path)
    assert repr(path) in str(info.value)


def test_builder_without_version_is_refused() -> None:
    with pytest.raises(LabelBuildError, match=f"'{_MODULE}:NoVersion' declares no version"):
        _compose_path(f"{_MODULE}:NoVersion")
    with pytest.raises(LabelBuildError, match="declares no version"):
        _compose_path("cadlag_sdk.labels:BaseLabelBuilder")


@pytest.mark.parametrize("version", ["", "1 0", "1\t", " 1", "1\n", 1, 1.0, b"1"])
def test_builder_version_empty_whitespace_or_non_string_is_refused(
    version: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    builder = type("Versioned", (Programmable,), {"version": version})
    monkeypatch.setattr(sys.modules[_MODULE], "Versioned", builder, raising=False)

    with pytest.raises(LabelBuildError, match="must be a non-empty string with no whitespace") as info:
        _compose_path(f"{_MODULE}:Versioned")
    assert f"'{_MODULE}:Versioned'" in str(info.value)


@pytest.mark.parametrize("name", ["StillAbstract", "NeedsArgument"])
def test_builder_that_cannot_be_instantiated_names_the_path(name: str) -> None:
    with pytest.raises(LabelBuildError, match=f"'{_MODULE}:{name}' cannot be created with no arguments"):
        _compose_path(f"{_MODULE}:{name}")


# --- input and output frames ------------------------------------------------------------------


def test_input_frame_needs_utc_unique_increasing_timestamp_index() -> None:
    good = _data()
    for tz in ("UTC", datetime.UTC, "Etc/UTC"):
        compose_labels(good.set_axis(_index(6, tz=tz)), _FORWARD)

    cases: list[tuple[pd.DataFrame, str]] = [
        (good.reset_index(drop=True), "DatetimeIndex"),
        (good.set_axis(_index(6, tz=None)), "timezone-aware UTC"),
        (good.set_axis(_index(6, tz="Europe/London")), "timezone-aware UTC"),
        (good.set_axis(_index(6, name=None)), "named 'timestamp'"),
        (good.set_axis(_index(6, name="time")), "named 'timestamp'"),
        (good.set_axis(_index(6)[[0, 1, 1, 2, 3, 4]]), f"repeats timestamp {_ts(6, 1)}"),
        (good.set_axis(_index(6)[[0, 1, 3, 2, 4, 5]]), f"decreases at timestamp {_ts(6, 2)}"),
    ]
    for position in (0, 2, 5):
        with_nat = _index(6).to_series().reset_index(drop=True)
        with_nat[position] = pd.NaT
        nat_index = pd.DatetimeIndex(with_nat, name="timestamp")
        cases.append((good.set_axis(nat_index), f"holds NaT at row {position};"))
    for frame, message in cases:
        with pytest.raises(LabelBuildError, match=message):
            compose_labels(frame, _FORWARD)


def test_input_frame_refuses_timestamp_and_non_numeric_columns() -> None:
    with_timestamp = _data(timestamp=_index(6).to_numpy())
    with pytest.raises(LabelBuildError, match="'timestamp' column"):
        compose_labels(with_timestamp, _FORWARD)
    with pytest.raises(LabelBuildError, match="column 'sym' is not numeric"):
        compose_labels(_data(sym=["a"] * 6), _FORWARD)


def test_provenance_columns_are_dropped_before_build() -> None:
    seen: list[list[str]] = []

    def build(data: pd.DataFrame) -> pd.DataFrame:
        seen.append(list(data.columns))
        return _forward(data)

    data = _data(provider=["mt5"] * 6, data_type=["ohlcv"] * 6, volume=[1.0] * 6)
    labels = compose_labels(data, _spec(_schema(), build))

    assert seen == [["close", "volume"]]
    assert list(labels.columns) == ["y"]
    assert list(data.columns) == ["close", "provider", "data_type", "volume"]


def test_build_receives_a_copy_of_the_input() -> None:
    data = _data()
    original = data.copy()
    received: list[pd.DataFrame] = []

    def build(frame: pd.DataFrame) -> pd.DataFrame:
        received.append(frame)
        result = _forward(frame)
        frame["close"] = 0.0
        return result

    compose_labels(data, _spec(_schema(), build))

    assert received[0] is not data
    pd.testing.assert_frame_equal(data, original)


def test_schema_error_passes_through_naming_the_key() -> None:
    error = LabelBuildError("unknown param 'bars'")

    def schema() -> LabelSchema:
        raise error

    with pytest.raises(LabelBuildError) as info:
        compose_labels(_data(), _spec(schema, _forward))
    assert info.value is error

    def key_error() -> LabelSchema:
        raise KeyError("source")

    with pytest.raises(KeyError, match="source"):
        compose_labels(_data(), _spec(key_error, _forward))


def test_schema_and_build_return_types_are_checked() -> None:
    with pytest.raises(LabelBuildError, match="schema\\(\\) returned dict, not a LabelSchema"):
        compose_labels(_data(), _spec(lambda: {"columns": [], "horizon": 1}, _forward))
    with pytest.raises(LabelBuildError, match="build\\(\\) returned Series, not a DataFrame"):
        compose_labels(_data(), _spec(_schema(), lambda data: data["close"].shift(-1)))


def test_output_must_hold_exactly_schema_columns_in_order() -> None:
    two = _schema(("a", "float"), ("b", "float"))
    values = [1.0, 2.0, 3.0, 4.0, 5.0, None]
    cases = [
        (_cols(a=values, b=values, c=values), "extra label column 'c'"),
        (_cols(a=values), "missing label column 'b'"),
        (_cols(b=values, a=values), "not in schema order"),
    ]
    for build, message in cases:
        with pytest.raises(LabelBuildError, match=message):
            compose_labels(_data(), _spec(two, build))


def test_output_index_must_equal_input_index() -> None:
    builds: list[Build] = [
        lambda data: _forward(data).set_axis(data.index + pd.Timedelta(minutes=1)),
        lambda data: _forward(data).reset_index(drop=True),
        lambda data: _forward(data).iloc[::-1],
        lambda data: _forward(data).iloc[:-1],
    ]
    for build in builds:
        with pytest.raises(LabelBuildError, match="output index differs from the input index"):
            compose_labels(_data(), _spec(_schema(), build))


# --- label rules ------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["timestamp", "provider", "data_type", "close", "volume"])
def test_label_column_name_colliding_with_data_or_reserved_is_refused(name: str) -> None:
    data = _data(volume=[1.0] * 6)
    with pytest.raises(LabelBuildError, match=f"label column '{name}' collides"):
        compose_labels(data, _spec(_schema((name, "float")), _cols(**{name: [1.0] * 5 + [None]})))


@pytest.mark.parametrize("value", [np.inf, -np.inf])
def test_float_infinity_is_refused(value: float) -> None:
    build = _cols(y=[1.0, 2.0, value, 3.0, 4.0, np.nan])
    with pytest.raises(LabelBuildError, match=f"float label column 'y' is infinite at {_ts(6, 2)}"):
        compose_labels(_data(), _spec(_schema(), build))


def test_nan_and_pd_na_read_as_null_in_float_and_class_columns() -> None:
    float_nan_not_na = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype="Float64")
    float_nan_not_na = float_nan_not_na / float_nan_not_na  # 0/0 stores NaN, not NA, in Float64
    assert not float_nan_not_na.isna().iloc[0]

    schema = _schema(
        ("f", "float"),
        ("g", "float"),
        ("h", "float"),
        ("c", "class", 3),
        ("d", "class", 3),
        horizon=0,
        sampling="events",
    )
    build = _cols(
        f=[np.nan, 1.0, 2.0, 3.0, 4.0, 5.0],
        g=pd.array([1.0, pd.NA, 2.0, 3.0, 4.0, 5.0], dtype="Float64"),
        h=float_nan_not_na.to_numpy(),
        c=[0.0, 1.0, np.nan, 2.0, 1.0, 0.0],
        d=pd.array([0, 1, 2, pd.NA, 1, 0], dtype="Int64"),
    )
    labels = compose_labels(_data(), _spec(schema, build))

    assert labels["f"].isna().tolist() == [True] + [False] * 5
    assert labels["g"].isna().tolist() == [False, True] + [False] * 4
    assert labels["c"].isna().tolist() == [False, False, True, False, False, False]
    assert labels["d"].isna().tolist() == [False, False, False, True, False, False]
    nan_in_float64 = _schema(("h", "float"), horizon=0, sampling="events")
    stored = compose_labels(
        _data(), _spec(nan_in_float64, lambda data: pd.DataFrame({"h": float_nan_not_na.set_axis(data.index)}))
    )
    assert stored["h"].isna().tolist() == [True] + [False] * 5


@pytest.mark.parametrize("value", [-1, 3, 7])
def test_class_values_outside_range_are_refused(value: int) -> None:
    build = _cols(c=pd.array([0, 1, 2, value, 1, pd.NA], dtype="Int64"))
    with pytest.raises(LabelBuildError, match=f"class label column 'c' holds {value} at {_ts(6, 3)}, outside 0 ... 2"):
        compose_labels(_data(), _spec(_schema(("c", "class", 3)), build))


@pytest.mark.parametrize("value", [1.5, 0.0001, np.inf, -np.inf])
def test_non_integral_float_class_value_is_refused(value: float) -> None:
    build = _cols(c=[0.0, value, 1.0, 1.0, 1.0, np.nan])
    with pytest.raises(LabelBuildError, match=f"class label column 'c' holds non-integer .* at {_ts(6, 1)}"):
        compose_labels(_data(), _spec(_schema(("c", "class", 3)), build))


def test_integral_float_class_column_is_stored_as_int64() -> None:
    build = _cols(c=[0.0, 2.0, 1.0, 1.0, 2.0, np.nan])
    labels = compose_labels(_data(), _spec(_schema(("c", "class", 3)), build))

    assert labels["c"].dtype == "Int64"
    assert labels["c"].tolist() == [0, 2, 1, 1, 2, pd.NA]


def test_integer_float_column_is_stored_as_float64() -> None:
    build = _cols(y=np.array([1, 2, 3, 4, 5, 6], dtype="int64"))
    labels = compose_labels(_data(), _spec(_schema(horizon=0), build))

    assert labels["y"].dtype == "Float64"
    assert labels["y"].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    nullable = _cols(y=pd.array([1, 2, 3, 4, 5, pd.NA], dtype="Int64"))
    assert compose_labels(_data(), _spec(_schema(), nullable))["y"].dtype == "Float64"


@pytest.mark.parametrize(
    "values",
    [
        np.array([True, False, True, False, True, False]),
        pd.array([True, False, True, False, True, pd.NA], dtype="boolean"),
        np.array([1.0, 2.0, 3.0, 4.0, 5.0, None], dtype=object),
        pd.array(["1", "2", "3", "4", "5", None], dtype="string"),
    ],
)
def test_bool_and_object_label_columns_are_refused(values: Any) -> None:
    for column_type in (("y", "float"), ("y", "class", 2)):
        with pytest.raises(LabelBuildError, match=r"label column 'y' has dtype .*only integer and floating"):
            compose_labels(_data(), _spec(_schema(column_type), _cols(y=values)))


def test_every_bar_null_before_last_horizon_rows_is_refused() -> None:
    schema = _schema(("a", "float"), ("b", "float"), horizon=2)
    build = _cols(a=[1.0, 2.0, 3.0, 4.0, None, None], b=[1.0, 2.0, None, 4.0, None, None])
    with pytest.raises(LabelBuildError, match=f"label column 'b' is null at {_ts(6, 2)}, before the last 2 rows"):
        compose_labels(_data(), _spec(schema, build))


def test_every_bar_sample_in_last_horizon_rows_is_refused() -> None:
    schema = _schema(("a", "float"), ("b", "float"), horizon=2)
    filled_tail = _cols(a=[1.0] * 6, b=[1.0, 2.0, 3.0, 4.0, None, 6.0])
    with pytest.raises(
        LabelBuildError, match=f"label column 'a' holds a sample at {_ts(6, 5)}, within the last 2 rows"
    ):
        compose_labels(_data(), _spec(schema, filled_tail))

    # a tail row with only some labels set is not a sample, so it is allowed
    partial_tail = _cols(a=[1.0] * 6, b=[1.0, 2.0, 3.0, 4.0, None, None])
    labels = compose_labels(_data(), _spec(schema, partial_tail))
    assert labels["a"].notna().all()


def test_events_sampling_allows_null_rows_as_context() -> None:
    schema = _schema(("e", "class", 2), horizon=1, sampling="events")
    build = _cols(e=[np.nan, 1.0, np.nan, np.nan, 0.0, 1.0])
    labels = compose_labels(_data(), _spec(schema, build))

    assert len(labels) == 6
    assert labels["e"].isna().tolist() == [True, False, True, True, False, False]


def test_zero_samples_fails() -> None:
    events = _schema(horizon=0, sampling="events")
    with pytest.raises(LabelBuildError, match=r"label columns \['y'\] hold no sample row"):
        compose_labels(_data(), _spec(events, _cols(y=[np.nan] * 6)))
    long_horizon = _schema(horizon=6)
    with pytest.raises(LabelBuildError, match="hold no sample row"):
        compose_labels(_data(), _spec(long_horizon, _cols(y=[np.nan] * 6)))
    with pytest.raises(LabelBuildError, match="hold no sample row"):
        compose_labels(_data().iloc[:0], _FORWARD)


def test_output_dtypes_are_float64_and_int64() -> None:
    schema = _schema(("f", "float"), ("c", "class", 2))
    build = _cols(
        f=np.array([1, 2, 3, 4, 5, np.nan], dtype="float32"),
        c=pd.array([0, 1, 0, 1, 0, pd.NA], dtype="Int8"),
    )
    labels = compose_labels(_data(), _spec(schema, build))

    assert labels.dtypes.astype(str).tolist() == ["Float64", "Int64"]
    assert labels.index.equals(_data().index)
    assert labels.index.name == "timestamp"


def test_partition_composed_alone_ends_with_horizon_non_samples() -> None:
    data = _data()
    train, validation = data.iloc[:4], data.iloc[4:]

    full = compose_labels(data, _FORWARD)
    train_labels = compose_labels(train, _FORWARD)
    validation_labels = compose_labels(validation, _FORWARD)

    assert full["y"].iloc[3] == 101.0  # the full frame reads row 4 for row 3
    assert train_labels["y"].isna().tolist() == [False, False, False, True]
    assert validation_labels["y"].isna().tolist() == [False, True]


# --- sampling helper --------------------------------------------------------------------------


def test_sample_window_ends_skips_short_windows_and_non_samples() -> None:
    labels = pd.DataFrame(
        {
            "a": [1.0, 1.0, 1.0, np.nan, 1.0, 1.0, 1.0],
            "b": pd.array([1, 1, 1, 1, pd.NA, 1, 1], dtype="Int64"),
            "feature": [np.nan] * 7,
        },
        index=_index(7),
    )
    ends = sample_window_ends(labels, ["a", "b"], window_size=3)

    assert ends.tolist() == [2, 5, 6]
    assert ends.dtype.kind == "i"
    assert sample_window_ends(labels, ("a",), window_size=7).tolist() == [6]
    assert sample_window_ends(labels, ["a"], window_size=8).tolist() == []


def test_sample_window_ends_window_one_returns_the_sample_rows() -> None:
    labels = pd.DataFrame({"y": [np.nan, 1.0, np.nan, 2.0]}, index=_index(4))
    assert sample_window_ends(labels, ["y"], window_size=1).tolist() == [1, 3]


@pytest.mark.parametrize("window_size", [0, -1, True, False, np.bool_(True), np.int64(0), 2.0, "3"])
def test_sample_window_ends_refuses_bad_window_size(window_size: Any) -> None:
    labels = pd.DataFrame({"y": [1.0, 2.0]}, index=_index(2))
    with pytest.raises(ValueError, match="window_size must be an integer of at least 1"):
        sample_window_ends(labels, ["y"], window_size)


@pytest.mark.parametrize(("window_size", "expected"), [(np.int64(2), [2]), (np.int32(1), [0, 2]), (np.uint8(2), [2])])
def test_sample_window_ends_accepts_numpy_integers(window_size: Any, expected: list[int]) -> None:
    labels = pd.DataFrame({"y": [1.0, np.nan, 2.0]}, index=_index(3))
    assert sample_window_ends(labels, ["y"], window_size).tolist() == expected


def test_sample_window_ends_refuses_absent_or_empty_label_columns() -> None:
    labels = pd.DataFrame({"y": [1.0, 2.0]}, index=_index(2))
    with pytest.raises(ValueError, match="label_columns is empty"):
        sample_window_ends(labels, [], 1)
    with pytest.raises(ValueError, match="label column 'z' is absent"):
        sample_window_ends(labels, ["y", "z"], 1)
    with pytest.raises(ValueError, match="got the string 'y'"):
        sample_window_ends(labels, "y", 1)
