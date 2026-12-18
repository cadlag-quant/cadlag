# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the built-in label builders: worked examples, version pins, params and conformance."""




from __future__ import annotations

import math
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cadlag_sdk.labels as labels_package
from cadlag_sdk.labels import (
    BaseLabelBuilder,
    ForwardBinned,
    ForwardChange,
    ForwardReturn,
    ForwardValue,
    LabelBuildError,
    LabelSpec,
    check_label_builder_conformance,
    compose_labels,
)

CLOSE = [100.0, 102.0, 99.0, 99.0, 101.0, 100.0]
BUILDERS: dict[str, type[BaseLabelBuilder]] = {
    "ForwardValue": ForwardValue,
    "ForwardReturn": ForwardReturn,
    "ForwardChange": ForwardChange,
    "ForwardBinned": ForwardBinned,
}

VALID_PARAMS: dict[str, dict[str, Any]] = {
    "ForwardValue": {"source": "close", "bars_ahead": 1, "name": "y"},
    "ForwardReturn": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "y"},
    "ForwardChange": {"source": "close", "bars_ahead": 1, "name": "y"},
    "ForwardBinned": {"source": "close", "bars_ahead": 1, "measure": "return", "edges": [-0.015, 0.015], "name": "y"},
}


def _index(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2026-01-05", periods=n, freq="h", tz="UTC", name="timestamp")


def _data(close: list[float] | None = None, **extra: Any) -> pd.DataFrame:
    values = CLOSE if close is None else close
    return pd.DataFrame({"close": values, **extra}, index=_index(len(values)))


def _spec(builder: str, params: dict[str, Any]) -> LabelSpec:
    return LabelSpec(name="lbl", builder=f"cadlag_sdk.labels:{builder}", params=params)


def _values(frame: pd.DataFrame) -> list[Any]:
    column = frame.iloc[:, 0]
    return [None if pd.isna(value) else value for value in column.tolist()]


def _assert_close(actual: list[Any], expected: list[Any], places: float = 5e-5) -> None:
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        if want is None:
            assert got is None
        else:
            assert got is not None and math.isclose(got, want, abs_tol=places), (got, want)


def _ts(n: int, position: int) -> str:
    return re.escape(str(_index(n)[position]))


# --- worked examples --------------------------------------------------------------------------


def test_worked_example_1_forward_value() -> None:
    labels = compose_labels(_data(), _spec("ForwardValue", {"source": "close", "bars_ahead": 1, "name": "close_next"}))

    assert list(labels.columns) == ["close_next"]
    assert _values(labels) == [102.0, 99.0, 99.0, 101.0, 100.0, None]


def test_worked_example_2_forward_return_simple() -> None:
    params = {"source": "close", "bars_ahead": 1, "method": "simple", "name": "ret_1"}
    labels = compose_labels(_data(), _spec("ForwardReturn", params))

    _assert_close(_values(labels), [0.0200, -0.0294, 0.0000, 0.0202, -0.0099, None])
    assert ForwardReturn().schema(params).horizon == 1


def test_worked_example_3_forward_return_log() -> None:
    params = {"source": "close", "bars_ahead": 1, "method": "log", "name": "logret_1"}
    labels = compose_labels(_data(), _spec("ForwardReturn", params))

    _assert_close(_values(labels), [0.0198, -0.0299, 0.0000, 0.0200, -0.0100, None])


def test_worked_example_4_forward_change() -> None:
    params = {"source": "close", "bars_ahead": 2, "name": "chg_2"}
    labels = compose_labels(_data(), _spec("ForwardChange", params))

    assert _values(labels) == [-1.0, -3.0, 2.0, 1.0, None, None]
    assert ForwardChange().schema(params).horizon == 2


def test_worked_example_5_forward_binned() -> None:
    params = {"source": "close", "bars_ahead": 1, "measure": "return", "edges": [-0.015, 0.015], "name": "dir3"}
    labels = compose_labels(_data(), _spec("ForwardBinned", params))
    schema = ForwardBinned().schema(params)

    assert _values(labels) == [2, 0, 1, 2, 1, None]
    assert str(labels["dir3"].dtype) == "Int64"
    assert (schema.columns[0].type, schema.columns[0].n_classes, schema.horizon) == ("class", 3, 1)
    assert schema.sampling == "every_bar"


def test_forward_binned_value_exactly_on_edge_falls_in_lower_class() -> None:
    # changes over one bar: +1, +2, -1, -2, +0, then null
    close = [10.0, 11.0, 13.0, 12.0, 10.0, 10.0]
    params = {"source": "close", "bars_ahead": 1, "measure": "change", "edges": [-1, 1], "name": "c"}
    labels = compose_labels(_data(close), _spec("ForwardBinned", params))

    assert _values(labels) == [1, 2, 0, 0, 1, None]

    # just above each edge: +1 + 1e-9 is class 2, -1 + 1e-9 is class 1, and 0 is class 1
    above = [10.0, 11.0 + 1e-9, 10.0 + 2e-9, 10.0 + 2e-9]
    labels = compose_labels(_data(above), _spec("ForwardBinned", params))
    assert _values(labels) == [2, 1, 1, None]


# --- version pins -----------------------------------------------------------------------------

PIN_CLOSE = [100.0, 101.5, 99.25, 98.0, 102.75, 103.0, 101.0, 104.5, 104.5, 100.25, 99.0, 101.75]

# Pinned output per builder version. A change to a builder's output needs a version bump and a new pin.
PINS: dict[str, tuple[str, dict[str, Any], list[Any]]] = {
    "ForwardValue": (
        "1",
        {"source": "close", "bars_ahead": 2, "name": "v"},
        [99.25, 98.0, 102.75, 103.0, 101.0, 104.5, 104.5, 100.25, 99.0, 101.75, None, None],
    ),
    "ForwardReturn": (
        "1",
        {"source": "close", "bars_ahead": 3, "method": "log", "name": "lr"},
        [
            -0.020202707317519466,
            0.012240054894502006,
            0.03708706866233605,
            0.030153038170687457,
            0.016888218028521796,
            0.014458083175229917,
            -0.007453450654580891,
            -0.05406722127027582,
            -0.026668247082161294,
            None,
            None,
            None,
        ],
    ),
    "ForwardChange": (
        "1",
        {"source": "close", "bars_ahead": 2, "name": "c"},
        [-0.75, -3.5, 3.5, 5.0, -1.75, 1.5, 3.5, -4.25, -5.5, 1.5, None, None],
    ),
    "ForwardBinned": (
        "1",
        {"source": "close", "bars_ahead": 1, "measure": "log_return", "edges": [-0.01, 0.0, 0.01], "name": "b"},
        [3, 0, 0, 3, 2, 0, 3, 1, 0, 0, 3, None],
    ),
}

SIMPLE_RETURN_PIN = [
    0.014999999999999902,
    -0.022167487684729092,
    -0.012594458438287104,
    0.04846938775510212,
    0.0024330900243310083,
    -0.01941747572815533,
    0.034653465346534684,
    0.0,
    -0.04066985645933019,
    -0.012468827930174564,
    0.02777777777777768,
    None,
]


@pytest.mark.parametrize("builder", sorted(PINS))
def test_builtin_label_builder_pins_per_version(builder: str) -> None:
    version, params, expected = PINS[builder]
    labels = compose_labels(_data(PIN_CLOSE), _spec(builder, params))

    assert BUILDERS[builder].version == version, (
        f"{builder} version must stay {version}: a built-in never changes within a major release"
    )
    actual = _values(labels)
    if builder == "ForwardBinned":
        assert actual == expected
    else:
        _assert_close(actual, expected, places=1e-12)


def test_every_exported_built_in_is_pinned_and_stays_at_version_1() -> None:

    exported = {
        name
        for name in labels_package.__all__
        if isinstance(getattr(labels_package, name), type)
        and issubclass(getattr(labels_package, name), BaseLabelBuilder)
        and getattr(labels_package, name) is not BaseLabelBuilder
    }

    assert exported == set(PINS), "a built-in label builder needs a pinned output, and a pin is never dropped"
    for name in sorted(exported):
        assert getattr(labels_package, name).version == "1", f"{name} version must stay 1 within a major release"
        assert PINS[name][0] == "1", f"the pin of {name} must stay at version 1"


def test_forward_return_simple_pin() -> None:
    params = {"source": "close", "bars_ahead": 1, "method": "simple", "name": "r"}
    labels = compose_labels(_data(PIN_CLOSE), _spec("ForwardReturn", params))

    assert ForwardReturn.version == "1"
    _assert_close(_values(labels), SIMPLE_RETURN_PIN, places=1e-12)


# --- params -----------------------------------------------------------------------------------


@pytest.mark.parametrize("builder", sorted(VALID_PARAMS))
def test_builtin_label_builder_param_errors_name_the_key(builder: str) -> None:
    instance = BUILDERS[builder]()
    for key in VALID_PARAMS[builder]:
        params = {k: v for k, v in VALID_PARAMS[builder].items() if k != key}
        with pytest.raises(LabelBuildError, match=rf"lack the required key '{key}'"):
            instance.schema(params)
    with pytest.raises(LabelBuildError, match="unknown key 'horizon'"):
        instance.schema({**VALID_PARAMS[builder], "horizon": 1})
    for key in ("source", "name"):
        for bad in ("", 3, None):
            with pytest.raises(LabelBuildError, match=rf"param '{key}' must be a non-empty string"):
                instance.schema({**VALID_PARAMS[builder], key: bad})
    # the error passes through compose_labels unchanged
    with pytest.raises(LabelBuildError, match=rf"{builder} params lack the required key 'source'"):
        params = {k: v for k, v in VALID_PARAMS[builder].items() if k != "source"}
        compose_labels(_data(), _spec(builder, params))


def test_bad_method_or_measure_is_refused() -> None:
    for method in ("Simple", "pct", "", None):
        with pytest.raises(LabelBuildError, match="param 'method' must be one of"):
            ForwardReturn().schema({**VALID_PARAMS["ForwardReturn"], "method": method})
    for measure in ("simple", "Return", "log", None):
        with pytest.raises(LabelBuildError, match="param 'measure' must be one of"):
            ForwardBinned().schema({**VALID_PARAMS["ForwardBinned"], "measure": measure})
    for measure in ("value", "return", "log_return", "change"):
        ForwardBinned().schema({**VALID_PARAMS["ForwardBinned"], "measure": measure})


@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ([], "non-empty list"),
        ("0.1", "non-empty list"),
        (None, "non-empty list"),
        ([0.0, math.inf], "finite number"),
        ([math.nan], "finite number"),
        ([True], "finite number"),
        (["0.1"], "finite number"),
        ([0.1, 0.1], "strictly increasing"),
        ([0.2, 0.1], "strictly increasing"),
    ],
)
def test_edges_empty_non_finite_or_not_increasing_are_refused(edges: Any, message: str) -> None:
    with pytest.raises(LabelBuildError, match=rf"param 'edges'.*{message}"):
        ForwardBinned().schema({**VALID_PARAMS["ForwardBinned"], "edges": edges})


def test_edges_accept_one_edge_and_integers() -> None:
    schema = ForwardBinned().schema({**VALID_PARAMS["ForwardBinned"], "edges": [0]})
    assert schema.columns[0].n_classes == 2
    schema = ForwardBinned().schema({**VALID_PARAMS["ForwardBinned"], "edges": [-2, 0.5, 3]})
    assert schema.columns[0].n_classes == 4


@pytest.mark.parametrize("builder", sorted(VALID_PARAMS))
def test_bars_ahead_must_be_positive_integer(builder: str) -> None:
    instance = BUILDERS[builder]()
    for bad in (0, -1, True, 1.0, "1", None):
        with pytest.raises(LabelBuildError, match="param 'bars_ahead' must be an integer of at least 1"):
            instance.schema({**VALID_PARAMS[builder], "bars_ahead": bad})
    assert instance.schema({**VALID_PARAMS[builder], "bars_ahead": 4}).horizon == 4


@pytest.mark.parametrize("builder", sorted(VALID_PARAMS))
def test_absent_source_is_an_error(builder: str) -> None:
    params = {**VALID_PARAMS[builder], "source": "open"}

    with pytest.raises(LabelBuildError, match=r"param 'source' names column 'open', which is not in the input"):
        compose_labels(_data(), _spec(builder, params))


def test_source_may_be_any_numeric_column() -> None:
    data = _data(volume=[1, 2, 3, 4, 5, 6])
    params = {"source": "volume", "bars_ahead": 1, "name": "vol_next"}

    assert _values(compose_labels(data, _spec("ForwardValue", params))) == [2.0, 3.0, 4.0, 5.0, 6.0, None]


# --- non-finite results -----------------------------------------------------------------------


def test_forward_return_on_zero_source_is_a_rule_error() -> None:
    close = [100.0, 0.0, 99.0, 99.0, 101.0, 100.0]
    params = {"source": "close", "bars_ahead": 1, "method": "simple", "name": "ret"}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(LabelBuildError, match=rf"'ret' is infinite at {_ts(6, 1)}"):
            compose_labels(_data(close), _spec("ForwardReturn", params))
        # 0 / 0 is NaN: a null before the last horizon rows
        zero = [100.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        with pytest.raises(LabelBuildError, match=rf"'ret' is null at {_ts(6, 1)}"):
            compose_labels(_data(zero), _spec("ForwardReturn", params))
        # a binned measure that is not finite gives a null class, reported the same way
        binned = {**VALID_PARAMS["ForwardBinned"], "name": "dir"}
        with pytest.raises(LabelBuildError, match=rf"'dir' is null at {_ts(6, 1)}"):
            compose_labels(_data(close), _spec("ForwardBinned", binned))


def test_log_return_of_non_positive_ratio_is_a_rule_error() -> None:
    params = {"source": "close", "bars_ahead": 1, "method": "log", "name": "lr"}

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        negative = [100.0, -5.0, 99.0, 99.0, 101.0, 100.0]
        with pytest.raises(LabelBuildError, match=rf"'lr' is null at {_ts(6, 0)}"):
            compose_labels(_data(negative), _spec("ForwardReturn", params))
        zero_ahead = [100.0, 0.0, 99.0, 99.0, 101.0, 100.0]
        with pytest.raises(LabelBuildError, match=rf"'lr' is infinite at {_ts(6, 0)}"):
            compose_labels(_data(zero_ahead), _spec("ForwardReturn", params))


# --- resolution and conformance ---------------------------------------------------------------


@pytest.mark.parametrize("builder", sorted(BUILDERS))
def test_builtin_label_builders_resolve_by_import_path(builder: str) -> None:
    labels = compose_labels(_data(), _spec(builder, VALID_PARAMS[builder]))

    assert list(labels.columns) == ["y"]
    assert isinstance(BUILDERS[builder].version, str)
    assert BUILDERS[builder].version == "1"


@pytest.mark.parametrize("builder", sorted(PINS))
def test_builtin_label_builders_pass_conformance_check(builder: str) -> None:
    rng = np.random.default_rng(20261129)
    close = list(100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 400))))
    _, params, _ = PINS[builder]
    horizon = params["bars_ahead"]

    positions = check_label_builder_conformance(_data(close), _spec(builder, params), 25)

    assert positions[0] == 0
    assert positions[-1] == 400 - 1 - horizon
    assert len(positions) == 25
