# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Sliding-window input shaping for ML training and inference."""

from __future__ import annotations

import numbers
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from cadlag_ce.core.protocols import InputShaper

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    import numpy.typing as npt


def sample_window_end_rows(
    df: pl.DataFrame,
    label_columns: Sequence[str],
    window_size: int,
) -> npt.NDArray[np.intp]:
    """Return row indices ``>= window_size - 1`` where every label column is a sample.

    A row is a sample when every column in *label_columns* is non-null and,
    for floating-point columns, not NaN. Returned indices are in increasing order.

    Raises:
        ValueError: If *window_size* is not an integer of at least 1, or
            *label_columns* is empty or names a column absent from *df*.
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
    missing = [name for name in columns if name not in df.columns]
    if missing:
        raise ValueError(f"label column {missing[0]!r} is absent from the frame")

    checks: list[pl.Expr] = []
    for name in columns:
        expr = pl.col(name).is_not_null()
        if df.schema[name].is_float():
            expr = expr & pl.col(name).is_not_nan()
        checks.append(expr)
    sample_mask = df.select(pl.all_horizontal(checks).alias("_sample"))["_sample"].to_numpy()
    rows = np.flatnonzero(sample_mask)
    return rows[rows >= size - 1]


class SlidingWindowShaper(InputShaper):
    """Stateless InputShaper using sliding-window tensor construction.

    Shape rules:
    - window_size > 1: X shape (n_samples, window_size, n_features)
    - window_size == 1: X shape (n_samples, n_features)
    """

    CAPABILITY_KEY: str = "input_shaper"

    def shape_training_data(
        self,
        df: pl.DataFrame,
        model_config: dict[str, Any],
    ) -> tuple[np.ndarray[Any, np.dtype[Any]], np.ndarray[Any, np.dtype[Any]]]:
        """Produce (X, y) arrays for training from a joined features-and-labels DataFrame.

        X is built from ``model_config["feature_list"]`` (or the default feature list).
        y is taken from ``model_config["label_columns"]`` only, emitting a window
        only when its last bar is a sample row.
        """
        window_size = int(model_config.get("window_size", 1))
        target_col = self._label_targets(df.columns, model_config)
        label_list = target_col if isinstance(target_col, list) else [target_col]

        feature_list: list[str] = list(model_config.get("feature_list", []))
        if not feature_list:
            feature_list = default_feature_list(df.columns, model_config)

        n_rows = len(df)
        if n_rows < window_size:
            raise ValueError(f"DataFrame has {n_rows} rows, but window_size requires at least {window_size}")

        missing_features = [c for c in feature_list if c not in df.columns]
        if missing_features:
            raise ValueError(f"Missing feature columns: {missing_features}")

        end_rows = sample_window_end_rows(df, label_list, window_size)
        if len(end_rows) == 0:
            sample_count = len(sample_window_end_rows(df, label_list, 1))
            raise ValueError(f"No window of window_size={window_size} ends on a sample row (samples={sample_count})")

        arr = df.select(feature_list).to_numpy().astype(np.float32)
        if window_size > 1:
            x_arr = np.stack([arr[int(end) - window_size + 1 : int(end) + 1] for end in end_rows])
        else:
            x_arr = arr[end_rows]

        if isinstance(target_col, list):
            y = df.select(target_col).to_numpy().astype(np.float32)[end_rows]
        else:
            y = df[target_col].to_numpy().astype(np.float32)[end_rows]

        return x_arr, y

    def shape_inference_input(
        self,
        feature_buffer: list[dict[str, Any]],
        model_config: dict[str, Any],
    ) -> np.ndarray[Any, np.dtype[Any]]:
        """Shape a rolling feature buffer into a single inference input array.

        Returns unbatched (window_size, n_features) when window_size > 1,
        or (n_features,) when window_size == 1.
        """
        window_size = int(model_config.get("window_size", 1))
        feature_list: list[str] = list(model_config.get("feature_list", []))
        if not feature_list:
            feature_list = [k for k in feature_buffer[0] if k != "timestamp"]

        if len(feature_buffer) < window_size:
            raise ValueError(f"Buffer length {len(feature_buffer)} < window_size {window_size}")

        recent = feature_buffer[-window_size:]
        # Strict keyed access rejects missing configured features.
        arr = np.array(
            [[row[k] for k in feature_list] for row in recent],
            dtype=np.float32,
        )

        if window_size > 1:
            return arr  # (window_size, n_features)
        return np.asarray(arr[-1], dtype=np.float32)  # (n_features,)

    def shape_batch(
        self,
        df: pl.DataFrame,
        model_config: dict[str, Any],
    ) -> tuple[np.ndarray[Any, np.dtype[Any]], list[datetime]]:
        """Produce (X, timestamps) arrays for batch inference or backtest replay.

        Same windowing as training; returns timestamps aligned to each window end.
        """
        window_size = int(model_config.get("window_size", 1))
        feature_list: list[str] = list(model_config.get("feature_list", []))
        if not feature_list:
            feature_list = default_feature_list(df.columns, model_config)

        n_rows = len(df)
        if n_rows < window_size:
            raise ValueError(f"DataFrame has {n_rows} rows, but window_size requires at least {window_size}")

        if "timestamp" not in df.columns:
            raise ValueError("DataFrame must contain a 'timestamp' column")

        missing_features = [c for c in feature_list if c not in df.columns]
        if missing_features:
            raise ValueError(f"Missing feature columns: {missing_features}")

        arr = df.select(feature_list).to_numpy().astype(np.float32)
        ts_col = df["timestamp"].to_list()
        n_samples = n_rows - window_size + 1

        x_arr = np.stack([arr[i : i + window_size] for i in range(n_samples)]) if window_size > 1 else arr[:n_samples]

        timestamps = ts_col[window_size - 1 :]
        return x_arr, timestamps

    @staticmethod
    def _label_targets(columns: list[str], model_config: dict[str, Any]) -> str | list[str]:
        """Determine label column(s) from ``model_config["label_columns"]`` only."""
        raw_labels = model_config.get("label_columns")
        if raw_labels is None or isinstance(raw_labels, str):
            raise ValueError("model_config must specify 'label_columns' as a non-empty sequence of column names")
        labels = [str(c) for c in raw_labels]
        if not labels:
            raise ValueError("model_config['label_columns'] must be non-empty")
        missing = [c for c in labels if c not in columns]
        if missing:
            raise ValueError(f"Label columns {missing} not found")
        if model_config.get("output_type") == "multi_output":
            return labels
        if len(labels) != 1:
            raise ValueError(f"A single-output model needs one label column, got {labels}")
        return labels[0]


def default_feature_list(columns: list[str], model_config: dict[str, Any]) -> list[str]:
    """Every column that is neither ``timestamp`` nor in ``label_columns``."""
    raw_labels = model_config.get("label_columns") or []
    label_set = set() if isinstance(raw_labels, str) else {str(c) for c in raw_labels}
    excluded = {"timestamp", *label_set}
    return [c for c in columns if c not in excluded]
