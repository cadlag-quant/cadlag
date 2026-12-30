# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The child process of ``cadlag conform``: reads the input file, runs one check and writes its result."""




from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd

from cadlag_sdk.features import BaseFeatureBuilder, FeatureConformanceError, check_builder_conformance
from cadlag_sdk.features.conformance import _default_cut_points
from cadlag_sdk.labels import LabelBuildError, LabelConformanceError, LabelSpec, check_label_builder_conformance
from cadlag_sdk.labels.base import _resolve_builder

if TYPE_CHECKING:
    from collections.abc import Sequence

_BAR_COLUMNS = ("open", "high", "low", "close", "volume")
_CHECK_ERRORS = (FeatureConformanceError, LabelConformanceError, LabelBuildError)


class InputError(Exception):
    """The input file or the builder cannot be used, so there is nothing to check."""


def _error_text(exc: Exception) -> str:
    return f"{type(exc).__name__}: {exc}"


def _utc_index(times: Any, path: str) -> pd.DatetimeIndex:
    # Pandas would read a number as nanoseconds since 1970, whatever its unit.
    if pd.api.types.is_numeric_dtype(times):
        raise InputError(f"the timestamp column of {path} holds numbers, not times")
    try:
        return pd.DatetimeIndex(pd.to_datetime(times, utc=True), name="timestamp")
    except (ValueError, TypeError, OverflowError) as exc:
        raise InputError(f"the times of {path} could not be read: {_error_text(exc)}") from exc


def _check_bars(frame: pd.DataFrame, path: str) -> None:
    missing = [name for name in _BAR_COLUMNS if name not in frame.columns]
    if missing:
        raise InputError(
            f"{path} has no column {', '.join(missing)}; a feature builder is given {', '.join(_BAR_COLUMNS)}"
        )
    index = frame.index
    if not len(index):
        raise InputError(f"{path} holds no row")
    if index.hasnans:
        raise InputError(f"a row of {path} has no time")
    if not index.is_unique:
        raise InputError(f"{path} repeats the time {index[index.duplicated()][0]}")
    if not index.is_monotonic_increasing:
        raise InputError(f"the times of {path} do not increase")


def read_input(path: str, check: str) -> pd.DataFrame:
    """Read a CSV or Parquet file as a frame on a UTC index named ``timestamp``.

    The index is the ``timestamp`` column, or else the time index the file stores; a time without an offset is UTC.
    """
    try:
        frame = pd.read_csv(path) if path.lower().endswith(".csv") else pd.read_parquet(path)
    except Exception as exc:
        raise InputError(f"{path} could not be read: {_error_text(exc)}") from exc
    if "timestamp" in frame.columns:
        index = _utc_index(frame["timestamp"], path)
        frame = frame.drop(columns="timestamp")
    elif isinstance(frame.index, pd.DatetimeIndex):
        index = _utc_index(frame.index, path)
    else:
        raise InputError(f"{path} has no timestamp column and stores no time index")
    frame.index = index
    if check == "feature":  # The label check has input checks and messages of its own.
        _check_bars(frame, path)
    return frame


def load_feature_builder(path: str) -> BaseFeatureBuilder:
    """Import the feature builder that ``package.module:ClassName`` names, and create it with no arguments."""
    module, _, name = path.partition(":")
    try:
        found = getattr(importlib.import_module(module), name, None)
    except Exception as exc:
        raise InputError(f"the builder {path} could not be imported: {_error_text(exc)}") from exc
    if not (isinstance(found, type) and issubclass(found, BaseFeatureBuilder)):
        raise InputError(f"{path} does not name a BaseFeatureBuilder subclass")
    try:
        return found()
    except Exception as exc:
        raise InputError(f"the builder {path} could not be created with no arguments: {_error_text(exc)}") from exc


def _check_feature(request: dict[str, Any]) -> dict[str, object]:
    builder = load_feature_builder(request["builder"])
    frame = read_input(request["data"], "feature")
    given = request["cut_points"]
    points = sorted(set(_default_cut_points(len(frame)) if given is None else given))
    check_builder_conformance(
        builder, frame, request["group_key"], request["body"], cut_points=points, tolerance=request["tolerance"]
    )
    return {"check": "feature", "cut_points": points}


def _check_label(request: dict[str, Any]) -> dict[str, object]:
    spec = LabelSpec.model_validate(request["body"])
    try:
        _resolve_builder(spec.builder)
    except LabelBuildError as exc:  # The check would report it as a problem of the labels.
        raise InputError(str(exc)) from exc
    frame = read_input(request["data"], "label")
    return {"check": "label", "checked_positions": check_label_builder_conformance(frame, spec, request["check_rows"])}


def run(request: dict[str, Any]) -> dict[str, object]:
    """Run the check a request describes, and return how it ended."""
    try:
        found = _check_feature(request) if request["check"] == "feature" else _check_label(request)
    except InputError as exc:
        return {"outcome": "not_completed", "message": f"The check did not run: {exc}"}
    except _CHECK_ERRORS as exc:
        # The narrower label error first: it is a LabelBuildError too.
        kind = next(kind for kind in _CHECK_ERRORS if isinstance(exc, kind))
        return {"outcome": "failed", "type": kind.__name__, "message": str(exc)}
    except Exception as exc:
        return {"outcome": "not_completed", "message": f"The check stopped on an error: {_error_text(exc)}"}
    return {"outcome": "passed", **found}


def main(argv: Sequence[str]) -> int:
    """Read the request file, run its check and write the result file."""
    asked, answered = argv
    result = run(json.loads(Path(asked).read_bytes()))
    Path(answered).write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
