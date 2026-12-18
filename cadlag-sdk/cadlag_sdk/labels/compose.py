# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Label composition: resolve a builder, run it and apply the label rules."""




from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pandas as pd
from pandas.api import types as ptypes

from cadlag_sdk.labels.base import LabelBuildError, _resolve_builder
from cadlag_sdk.labels.spec import LabelColumn, LabelSchema

if TYPE_CHECKING:
    from cadlag_sdk.labels.spec import LabelSpec

_PROVENANCE_COLUMNS = ("provider", "data_type")
_RESERVED_NAMES = frozenset({"timestamp", *_PROVENANCE_COLUMNS})
_UTC_NAMES = frozenset({"UTC", "Etc/UTC", "tzutc()"})


def _is_utc(tz: datetime.tzinfo | None) -> bool:
    return tz is not None and (tz is datetime.UTC or str(tz) in _UTC_NAMES)


def _check_input(data: pd.DataFrame) -> pd.DataFrame:
    """Return *data* without its provenance columns, refusing a frame that breaks the input rules."""
    if not isinstance(data, pd.DataFrame):
        raise LabelBuildError(f"label input must be a pandas DataFrame, got {type(data).__name__}")
    index = data.index
    if not isinstance(index, pd.DatetimeIndex):
        raise LabelBuildError("label input must have a DatetimeIndex named 'timestamp'")
    if not _is_utc(index.tz):
        raise LabelBuildError(f"label input index must be timezone-aware UTC, got tz={index.tz}")
    if index.name != "timestamp":
        raise LabelBuildError(f"label input index must be named 'timestamp', got {index.name!r}")
    if index.hasnans:
        position = int(np.flatnonzero(index.isna())[0])
        raise LabelBuildError(f"label input index holds NaT at row {position}; every timestamp must be set")
    if not index.is_unique:
        duplicated = index[index.duplicated()][0]
        raise LabelBuildError(f"label input index repeats timestamp {duplicated}")
    if not index.is_monotonic_increasing:
        position = int(np.flatnonzero(np.diff(index.asi8) < 0)[0]) + 1
        raise LabelBuildError(f"label input index decreases at timestamp {index[position]}")
    if "timestamp" in data.columns:
        raise LabelBuildError("label input holds a 'timestamp' column; the timestamp must be the index only")
    frame = data.drop(columns=[name for name in _PROVENANCE_COLUMNS if name in data.columns])
    for name in frame.columns:
        if not ptypes.is_numeric_dtype(frame[name]):
            raise LabelBuildError(f"label input column {name!r} is not numeric (dtype {frame[name].dtype})")
    return frame


def _check_output(output: object, frame: pd.DataFrame, schema: LabelSchema, path: str) -> pd.DataFrame:
    if not isinstance(output, pd.DataFrame):
        raise LabelBuildError(f"label builder {path!r} build() returned {type(output).__name__}, not a DataFrame")
    if not output.index.equals(frame.index):
        raise LabelBuildError(f"label builder {path!r} output index differs from the input index")
    expected = [column.name for column in schema.columns]
    actual = list(output.columns)
    if actual != expected:
        extra = [name for name in actual if name not in expected]
        missing = [name for name in expected if name not in actual]
        if extra:
            detail = f"extra label column {extra[0]!r}"
        elif missing:
            detail = f"missing label column {missing[0]!r}"
        else:
            detail = f"label columns {actual} are not in schema order {expected}"
        raise LabelBuildError(f"label builder {path!r} output does not match its schema: {detail}")
    return output


def _first_timestamp(index: pd.DatetimeIndex, mask: npt.NDArray[np.bool_]) -> pd.Timestamp:
    return index[int(np.flatnonzero(mask)[0])]


def _typed_column(
    series: pd.Series, column: LabelColumn, index: pd.DatetimeIndex
) -> tuple[pd.Series, npt.NDArray[np.bool_]]:
    """Return the column as ``Float64`` or ``Int64`` and its null mask, applying label rule 2."""
    name = column.name
    dtype = series.dtype
    if ptypes.is_bool_dtype(dtype) or not (ptypes.is_integer_dtype(dtype) or ptypes.is_float_dtype(dtype)):
        raise LabelBuildError(f"label column {name!r} has dtype {dtype}; only integer and floating dtypes are accepted")
    values = series.to_numpy(dtype="float64", na_value=np.nan)
    null = np.isnan(values)
    if column.type == "float":
        infinite = np.isinf(values)
        if infinite.any():
            raise LabelBuildError(f"float label column {name!r} is infinite at {_first_timestamp(index, infinite)}")
        typed = pd.arrays.FloatingArray(np.where(null, 0.0, values), null)
        return pd.Series(typed, index=index, name=name), null
    # class column: integral, in 0 ... n_classes - 1
    n_classes = column.n_classes or 0
    with np.errstate(invalid="ignore"):
        non_integral = ~null & (~np.isfinite(values) | (values != np.floor(values)))
    if non_integral.any():
        position = int(np.flatnonzero(non_integral)[0])
        raise LabelBuildError(
            f"class label column {name!r} holds non-integer {values[position]!r} at {index[position]}"
        )
    out_of_range = ~null & ((values < 0) | (values > n_classes - 1))
    if out_of_range.any():
        position = int(np.flatnonzero(out_of_range)[0])
        raise LabelBuildError(
            f"class label column {name!r} holds {int(values[position])} at {index[position]}, "
            f"outside 0 ... {n_classes - 1}"
        )
    typed_int = pd.arrays.IntegerArray(np.where(null, 0, values).astype("int64"), null)
    return pd.Series(typed_int, index=index, name=name), null


def _compose(data: pd.DataFrame, spec: LabelSpec, *, require_samples: bool) -> tuple[pd.DataFrame, LabelSchema]:
    """Compose the labels of *spec* on *data* and return them with the builder's schema.

    The zero-samples rule is skipped when *require_samples* is false.
    """
    frame = _check_input(data)
    path = spec.builder
    builder = _resolve_builder(path)
    schema = builder.schema(spec.params)
    if not isinstance(schema, LabelSchema):
        raise LabelBuildError(f"label builder {path!r} schema() returned {type(schema).__name__}, not a LabelSchema")
    names = [column.name for column in schema.columns]
    for name in names:
        if name in _RESERVED_NAMES or name in frame.columns:
            raise LabelBuildError(f"label column {name!r} collides with a reserved name or a column of the input")

    output = _check_output(builder.build(frame.copy(), spec.params), frame, schema, path)

    index = frame.index
    typed: dict[str, pd.Series] = {}
    nulls: list[npt.NDArray[np.bool_]] = []
    for position, column in enumerate(schema.columns):
        series, null = _typed_column(output.iloc[:, position], column, index)
        typed[column.name] = series
        nulls.append(null)
    null_matrix = np.column_stack(nulls)
    sample = ~null_matrix.any(axis=1)

    if schema.sampling == "every_bar":
        head = max(len(index) - schema.horizon, 0)
        early_null = null_matrix[:head]
        if early_null.any():
            row, col = (int(axis[0]) for axis in np.nonzero(early_null))
            raise LabelBuildError(
                f"label column {names[col]!r} is null at {index[row]}, before the last {schema.horizon} rows "
                "(every_bar sampling)"
            )
        tail_sample = sample[head:]
        if tail_sample.any():
            row = head + int(np.flatnonzero(tail_sample)[0])
            raise LabelBuildError(
                f"label column {names[0]!r} holds a sample at {index[row]}, within the last {schema.horizon} rows "
                "(every_bar sampling)"
            )

    if require_samples and not sample.any():
        raise LabelBuildError(f"label columns {names} hold no sample row: every row has a null label")

    return pd.DataFrame(typed, index=index), schema


def compose_labels(data: pd.DataFrame, spec: LabelSpec) -> pd.DataFrame:
    """Compute the labels of *spec* on *data* and check every label rule.

    The builder named by ``spec.builder`` is imported and created, its
    ``schema(spec.params)`` is read, and ``build()`` runs on a copy of *data*
    with the ``provider`` and ``data_type`` columns dropped. NaN or ``pd.NA``
    in a label column marks a null; a row is a sample when every label
    column is non-null.

    Args:
        data: The feature frame: numeric columns on a unique, increasing UTC
            ``DatetimeIndex`` named ``timestamp``. ``provider`` and
            ``data_type`` columns, when present, are dropped.
        spec: The label specification.

    Returns:
        The label frame on ``data.index``, in schema order, with ``float``
        columns as ``Float64`` and ``class`` columns as ``Int64``.

    Raises:
        LabelBuildError: If the input, the builder or its output breaks a
            label rule. The error names the column and, where there is one,
            the timestamp. An error raised by the builder's ``schema()`` is
            passed through unchanged.
    """
    labels, _ = _compose(data, spec, require_samples=True)
    return labels


__all__ = ["compose_labels"]
