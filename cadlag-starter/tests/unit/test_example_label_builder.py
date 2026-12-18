# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the example label builder: its pinned output and module bytes, params and conformance."""

from __future__ import annotations

import hashlib
import inspect
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import pytest

from cadlag_sdk.labels import (
    LabelBuildError,
    LabelColumn,
    LabelSpec,
    check_label_builder_conformance,
    compose_labels,
)
from cadlag_starter.labels import LargeMoveDirection

if TYPE_CHECKING:
    from collections.abc import Sequence

# Sixteen bars. With threshold 0.25 and bars_ahead 2 the events are:
#   t=1   80 / 64 - 1 = +0.25 exactly, a change equal to the threshold; 60 is not above 80, so class 0
#   t=3   60 / 80 - 1 = -0.25 exactly, again equal to the threshold; 70 is above 60, so class 1
#   t=7   35 / 70 - 1 = -0.5; the bar two later is 35 again, a flat outcome, so class 0
#   t=11  70 / 35 - 1 = +1.0; 80 is above 70, so class 1
#   t=15  40 / 80 - 1 = -0.5, inside the last two bars, so it has no later bar and no label
PIN_CLOSE = [64.0, 80.0, 80.0, 60.0, 61.0, 70.0, 70.0, 35.0, 36.0, 35.0, 35.0, 70.0, 71.0, 80.0, 80.0, 40.0]
PIN_PARAMS: dict[str, Any] = {"source": "close", "threshold": 0.25, "bars_ahead": 2, "name": "large_move"}
PIN_LABELS: list[int | None] = [None, 0, None, 1, None, None, None, 0, None, None, None, 1, None, None, None, None]

# The module's SHA-256, the params and the labels, per version. A builder's version is bound to one
# source text, so an edit to the module, a comment included, needs a new version and a new pin here.
PINS: dict[str, tuple[str, dict[str, Any], list[int | None]]] = {
    "1": ("1460e4352415006bc8d9372953a34a7e6f547f021d47b53c55aa786f83dc0fc9", PIN_PARAMS, PIN_LABELS),
}


def _frame(close: Sequence[float]) -> pd.DataFrame:
    index = pd.date_range("2026-01-05", periods=len(close), freq="h", tz="UTC", name="timestamp")
    return pd.DataFrame({"close": list(close)}, index=index)


def _spec(params: dict[str, Any]) -> LabelSpec:
    return LabelSpec(name="example_label", builder="cadlag_starter.labels:LargeMoveDirection", params=params)


def _values(frame: pd.DataFrame) -> list[int | None]:
    return [None if pd.isna(value) else int(value) for value in frame.iloc[:, 0].tolist()]


def _module_sha256() -> str:
    module = inspect.getmodule(LargeMoveDirection)
    source_file = inspect.getsourcefile(module) if module is not None else None
    assert source_file is not None
    return hashlib.sha256(Path(source_file).read_bytes()).hexdigest()


def test_example_label_builder_pins_its_output_and_module_for_its_version() -> None:
    version = LargeMoveDirection.version
    assert version in PINS, f"{version!r} has no pin: add its module SHA-256, params and labels to PINS"
    sha256, params, expected = PINS[version]

    actual_sha256 = _module_sha256()
    assert actual_sha256 == sha256, (
        f"the module of version {version!r} changed (SHA-256 {actual_sha256}): "
        "bump LargeMoveDirection.version and add its pin to PINS"
    )
    labels = compose_labels(_frame(PIN_CLOSE), _spec(params))
    assert _values(labels) == expected, (
        f"the labels of version {version!r} changed: bump LargeMoveDirection.version and add its pin to PINS"
    )


def test_example_label_builder_schema_is_one_two_class_column_with_events_sampling() -> None:
    schema = LargeMoveDirection().schema(PIN_PARAMS)

    assert schema.columns == [LabelColumn(name="large_move", type="class", n_classes=2)]
    assert schema.horizon == 2
    assert schema.sampling == "events"


def test_example_label_builder_labels_only_large_moves() -> None:
    threshold = PIN_PARAMS["threshold"]
    # The two edge bars are exactly at the threshold in float64, so they test the rule and not float noise.
    assert PIN_CLOSE[1] / PIN_CLOSE[0] - 1 == threshold
    assert PIN_CLOSE[3] / PIN_CLOSE[2] - 1 == -threshold
    # The flat outcome: the bar two later equals the event bar.
    assert PIN_CLOSE[9] == PIN_CLOSE[7]

    labels = compose_labels(_frame(PIN_CLOSE), _spec(PIN_PARAMS))
    values = _values(labels)

    assert values[1] == 0  # a rise equal to the threshold is an event
    assert values[3] == 1  # a fall equal to the threshold is an event
    assert values[7] == 0  # a flat outcome is class 0
    assert values[0] is None  # the first bar has no earlier bar, so it is never an event
    assert values[15] is None  # an event in the last bars_ahead rows has no later bar
    assert [t for t, value in enumerate(values) if value is not None] == [1, 3, 7, 11]
    assert labels.iloc[:, 0].isna().sum() == len(PIN_CLOSE) - 4  # every other row is null, not a sample


def test_example_label_builder_skips_non_finite_source_values() -> None:
    close = [100.0, 200.0, math.nan, 300.0, 300.0, 100.0]
    params = {**PIN_PARAMS, "bars_ahead": 1, "threshold": 0.5}

    labels = LargeMoveDirection().build(_frame(close), params)

    # t=1 is an event whose next bar is missing, t=3 follows a missing bar, and t=5 is in the last bar.
    assert labels["large_move"].isna().all()


@pytest.mark.parametrize(
    ("missing", "unknown", "named"),
    [
        ("source", None, "source"),
        ("threshold", None, "threshold"),
        ("bars_ahead", None, "bars_ahead"),
        ("name", None, "name"),
        (None, "window", "window"),
    ],
)
def test_example_label_builder_param_errors_name_the_key(missing: str | None, unknown: str | None, named: str) -> None:
    params = {key: value for key, value in PIN_PARAMS.items() if key != missing}
    if unknown is not None:
        params[unknown] = 3
    with pytest.raises(LabelBuildError, match=named):
        LargeMoveDirection().schema(params)
    with pytest.raises(LabelBuildError, match=named):
        LargeMoveDirection().build(_frame(PIN_CLOSE), params)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("threshold", 0),
        ("threshold", -0.25),
        ("threshold", math.inf),
        ("threshold", math.nan),
        ("threshold", True),
        ("threshold", "0.25"),
        ("bars_ahead", 0),
        ("bars_ahead", True),
        ("bars_ahead", 1.0),
        ("source", ""),
        ("name", ""),
    ],
)
def test_example_label_builder_refuses_bad_param_values(key: str, value: Any) -> None:
    params = {**PIN_PARAMS, key: value}
    with pytest.raises(LabelBuildError, match=key):
        LargeMoveDirection().schema(params)
    with pytest.raises(LabelBuildError, match=key):
        LargeMoveDirection().build(_frame(PIN_CLOSE), params)


def test_example_label_builder_absent_source_is_an_error() -> None:
    params = {**PIN_PARAMS, "source": "volume"}
    with pytest.raises(LabelBuildError, match="volume"):
        compose_labels(_frame(PIN_CLOSE), _spec(params))


def test_example_label_builder_resolves_by_import_path() -> None:
    labels = compose_labels(_frame(PIN_CLOSE), _spec(PIN_PARAMS))

    assert list(labels.columns) == ["large_move"]
    assert labels["large_move"].dtype == pd.Int64Dtype()
    assert labels.index.equals(_frame(PIN_CLOSE).index)


def test_example_label_builder_passes_the_conformance_check() -> None:
    frame = _frame(PIN_CLOSE)
    horizon = PIN_PARAMS["bars_ahead"]
    first_sample = 1
    last_checked = len(PIN_CLOSE) - 1 - horizon

    checked = check_label_builder_conformance(frame, _spec(PIN_PARAMS), check_rows=len(PIN_CLOSE))

    assert checked == list(range(first_sample, last_checked + 1))
