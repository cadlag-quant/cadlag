# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""An example label builder that labels only the bars after a large move."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from cadlag_sdk.labels import BaseLabelBuilder, LabelBuildError, LabelColumn, LabelSchema

if TYPE_CHECKING:
    from collections.abc import Mapping

_KEYS = ("source", "threshold", "bars_ahead", "name")


class LargeMoveDirection(BaseLabelBuilder):
    """Label whether ``source`` is higher ``bars_ahead`` bars after a large one-bar move.

    A bar is a sample only when the one-bar change into it,
    ``x[t] / x[t - 1] - 1``, is at least ``threshold`` in size, up or down.
    At such a bar the label is 1 when ``source`` is higher ``bars_ahead``
    bars later and 0 when it is equal or lower. Every other bar has no
    label: it is not a sample, but it stays in the frame as context for
    windows. The first bar has no earlier bar to compare with, and a large
    move in the last ``bars_ahead`` bars has no later bar to compare with,
    so neither has a label.

    Params (all required): ``source``, the input column; ``threshold``, a
    finite number above 0; ``bars_ahead``, an integer of at least 1; ``name``,
    the label column's name. The label is one class column with two classes.

    This builder is user code. The platform stores the source text of this
    module when a label set first uses it, so any edit to this module, a
    comment included, needs a new ``version``.
    """

    version = "1"

    def _check(self, params: Mapping[str, Any]) -> None:
        label = type(self).__name__
        for key in _KEYS:
            if key not in params:
                raise LabelBuildError(f"{label} params lack the required key {key!r}")
        for key in params:
            if key not in _KEYS:
                raise LabelBuildError(f"{label} params hold the unknown key {key!r}")
        for key in ("source", "name"):
            value = params[key]
            if not isinstance(value, str) or not value:
                raise LabelBuildError(f"{label} param {key!r} must be a non-empty string, got {value!r}")
        threshold = params["threshold"]
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, int | float)
            or not math.isfinite(threshold)
            or threshold <= 0
        ):
            raise LabelBuildError(f"{label} param 'threshold' must be a finite number above 0, got {threshold!r}")
        bars_ahead = params["bars_ahead"]
        if isinstance(bars_ahead, bool) or not isinstance(bars_ahead, int) or bars_ahead < 1:
            raise LabelBuildError(f"{label} param 'bars_ahead' must be an integer of at least 1, got {bars_ahead!r}")

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        """Validate *params* and return one two-class column with ``events`` sampling.

        Raises:
            LabelBuildError: If a param is missing, unknown or invalid, naming the key.
        """
        self._check(params)
        return LabelSchema(
            columns=[LabelColumn(name=params["name"], type="class", n_classes=2)],
            horizon=params["bars_ahead"],
            sampling="events",
        )

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        """Label the bars that follow a large move, with 1 for higher and 0 for equal or lower.

        Raises:
            LabelBuildError: If a param is invalid, or ``source`` is not a column of *data*.
        """
        self._check(params)
        source = params["source"]
        if source not in data.columns:
            raise LabelBuildError(
                f"{type(self).__name__} param 'source' names column {source!r}, which is not in the input"
            )
        x = data[source].to_numpy(dtype="float64", na_value=np.nan)
        horizon = params["bars_ahead"]
        change = np.full_like(x, np.nan)
        ahead = np.full_like(x, np.nan)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            change[1:] = x[1:] / x[:-1] - 1.0
            event = np.isfinite(change) & (np.abs(change) >= params["threshold"])
        if horizon < len(x):
            ahead[: len(x) - horizon] = x[horizon:]
        usable = event & np.isfinite(x) & np.isfinite(ahead)
        labels = np.where(usable, (ahead > x).astype("float64"), np.nan)
        return pd.DataFrame({params["name"]: labels}, index=data.index)


__all__ = ["LargeMoveDirection"]
