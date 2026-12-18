# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Look-ahead conformance check for label builders and the label value comparison."""





from __future__ import annotations

import math
import numbers
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from cadlag_sdk.labels.base import LabelBuildError, LabelConformanceError
from cadlag_sdk.labels.compose import _compose

if TYPE_CHECKING:
    from collections.abc import Sequence

    from cadlag_sdk.labels.spec import LabelColumn, LabelSpec

_REL_TOL = 1e-9
_ABS_TOL = 1e-12


def _scalar(value: Any) -> float | int | None:
    """Return a label value as a Python ``float`` or ``int``, or ``None`` for a null."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"label value {value!r} is not a number")
    return value


def _values_match(expected: Any, actual: Any, column_type: str) -> bool:
    """Return whether two label values match: nulls and ``class`` values exactly, ``float`` within tolerance."""
    left, right = _scalar(expected), _scalar(actual)
    if left is None or right is None:
        return left is None and right is None
    if column_type == "class":
        return int(left) == int(right)
    return math.isclose(float(left), float(right), rel_tol=_REL_TOL, abs_tol=_ABS_TOL)


def _compare_frames(
    expected: pd.DataFrame, actual: pd.DataFrame, columns: Sequence[LabelColumn]
) -> tuple[str, pd.Timestamp, Any, Any] | None:
    """Return the first mismatch between two label frames on the same index, or ``None``.

    Rows are scanned in index order and, within a row, columns in schema
    order. A mismatch is reported as the column name, the timestamp and the
    two values.
    """
    for row in range(len(expected)):
        for column in columns:
            left = expected[column.name].iloc[row]
            right = actual[column.name].iloc[row]
            if not _values_match(left, right, column.type):
                return column.name, expected.index[row], _scalar(left), _scalar(right)
    return None


def _check_positions(first: int, last: int, check_rows: int) -> list[int]:
    """Spread *check_rows* positions over ``[first, last]``, both ends included, or take all when fewer."""
    if last - first + 1 <= check_rows:
        return list(range(first, last + 1))
    span = last - first
    return [first + i * span // (check_rows - 1) for i in range(check_rows)]


def check_label_builder_conformance(data: pd.DataFrame, spec: LabelSpec, check_rows: int) -> list[int]:
    """Check that the builder of *spec* keeps to its look-ahead bound on *data*.

    The labels are composed on the whole of *data*, as ``compose_labels``
    does. The check range runs from the first sample row to the last row at
    least ``horizon`` rows before the end of *data*, both included. At each
    checked position ``t`` the labels are recomputed on *data* truncated
    after row ``t + horizon``, and row ``t`` must match the full result:
    ``float`` values within ``math.isclose(a, b, rel_tol=1e-9,
    abs_tol=1e-12)``, ``class`` values and nulls exactly.

    When the range holds at most *check_rows* positions, every position in
    it is checked. Otherwise the positions are ``first + i * (last - first)
    // (check_rows - 1)`` for ``i`` in ``0 ... check_rows - 1``.

    Args:
        data: The feature frame, as for ``compose_labels``.
        spec: The label specification.
        check_rows: The number of positions to check, at least 2.

    Returns:
        The row positions checked, in increasing order.

    Raises:
        ValueError: If *check_rows* is not an integer of at least 2.
        LabelBuildError: If the labels on the whole of *data* break a label
            rule, or the check range is empty.
        LabelConformanceError: On the first position whose recomputed label
            differs, naming the column and timestamp, or whose recomputation
            breaks a label rule or raises, naming the timestamp.
    """
    if isinstance(check_rows, (bool, np.bool_)) or not isinstance(check_rows, numbers.Integral) or check_rows < 2:
        raise ValueError(
            f"check_rows must be an integer of at least 2, got {check_rows!r} ({type(check_rows).__name__})"
        )
    rows = int(check_rows)

    full, schema = _compose(data, spec, require_samples=True)
    horizon = schema.horizon
    index = full.index
    first = int(full.notna().all(axis=1).to_numpy().argmax())
    last = len(full) - 1 - horizon
    if last < first:
        raise LabelBuildError(
            f"label builder {spec.builder!r} leaves no row to check: the first sample, at {index[first]}, "
            f"is within the last {horizon} rows of the input"
        )

    positions = _check_positions(first, last, rows)
    for position in positions:
        timestamp = index[position]
        cut = position + horizon + 1
        try:
            partial, _ = _compose(data.iloc[:cut], spec, require_samples=False)
        except LabelBuildError as exc:
            raise LabelConformanceError(
                f"label builder {spec.builder!r} breaks a label rule when the input is truncated after "
                f"{index[cut - 1]}, checking {timestamp}: {exc}"
            ) from exc
        except Exception as exc:  # the builder failed only on the truncated input
            raise LabelConformanceError(
                f"label builder {spec.builder!r} fails when the input is truncated after {index[cut - 1]}, "
                f"checking {timestamp}: {type(exc).__name__}: {exc}"
            ) from exc
        mismatch = _compare_frames(full.iloc[[position]], partial.iloc[[position]], schema.columns)
        if mismatch is not None:
            name, _, expected, actual = mismatch
            raise LabelConformanceError(
                f"label column {name!r} at {timestamp} depends on rows beyond its horizon of {horizon} or on "
                f"the whole input: the full input gives {expected!r}, the input truncated after "
                f"{index[cut - 1]} gives {actual!r}"
            )
    return positions


__all__ = ["check_label_builder_conformance"]
