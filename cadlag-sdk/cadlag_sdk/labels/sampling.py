# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Sample-window helper for trainers: the row positions that may end a training window."""




from __future__ import annotations

import numbers
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from pandas.api import types as ptypes

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd


def sample_window_ends(labels: pd.DataFrame, label_columns: Sequence[str], window_size: int) -> npt.NDArray[np.intp]:
    """Return the row positions that end a full window and are samples.

    A position qualifies when it is ``window_size - 1`` or later, so a full
    window of ``window_size`` rows ends there, and every column of
    *label_columns* is non-null in that row. Rows that are not samples stay
    usable as window context; they only never end a window.

    Args:
        labels: A frame holding the label columns, for example the joined
            features-and-labels frame.
        label_columns: The label column names to read; no other column is
            read as a label.
        window_size: The window length, at least 1.

    Returns:
        The qualifying positions, in increasing order, as an integer array.

    Raises:
        ValueError: If *window_size* is not an integer of at least 1, or
            *label_columns* is empty or names a column absent from *labels*.
    """
    if isinstance(window_size, (bool, np.bool_)) or not isinstance(window_size, numbers.Integral) or window_size < 1:
        raise ValueError(
            f"window_size must be an integer of at least 1, got {window_size!r} ({type(window_size).__name__})"
        )
    size = int(window_size)
    if isinstance(label_columns, str):
        raise ValueError(f"label_columns must be a sequence of column names, got the string {label_columns!r}")
    columns = list(label_columns)
    if not columns:
        raise ValueError("label_columns is empty; name the label columns to read")
    missing = [name for name in columns if name not in labels.columns]
    if missing:
        raise ValueError(f"label column {missing[0]!r} is absent from the frame")
    sample = np.ones(len(labels), dtype=bool)
    for name in columns:
        series = labels[name]
        null = series.isna().to_numpy(dtype=bool)
        if ptypes.is_float_dtype(series.dtype):
            # a NaN stored in a nullable Float64 column is not NA, but still a null label
            null |= np.isnan(series.to_numpy(dtype="float64", na_value=np.nan))
        sample &= ~null
    positions = np.flatnonzero(sample)
    return positions[positions >= size - 1]


__all__ = ["sample_window_ends"]
