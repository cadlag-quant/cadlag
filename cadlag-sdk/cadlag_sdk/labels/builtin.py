# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Built-in label builders: forward value, return, change and binned class."""





from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import numpy.typing as npt
import pandas as pd

from cadlag_sdk.labels.base import BaseLabelBuilder, LabelBuildError
from cadlag_sdk.labels.spec import LabelColumn, LabelSchema

if TYPE_CHECKING:
    from collections.abc import Mapping

FloatArray = npt.NDArray[np.float64]

_METHODS = ("simple", "log")
_MEASURES = ("value", "return", "log_return", "change")


def _measure(kind: str, x: FloatArray, ahead: FloatArray) -> FloatArray:
    """Return the forward measure *kind* of *x*, where *ahead* holds ``x[t + h]``."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if kind == "value":
            return ahead.copy()
        if kind == "change":
            return ahead - x
        ratio = ahead / x
        if kind == "return":
            return ratio - 1.0
        logged: FloatArray = np.log(ratio)
        return logged


class _ForwardBuilder(BaseLabelBuilder):
    """Shared parameter checks and the forward shift of the built-in label builders."""

    _extra_keys: ClassVar[tuple[str, ...]] = ()

    def _check(self, params: Mapping[str, Any]) -> None:
        label = type(self).__name__
        keys = ("source", "bars_ahead", *self._extra_keys, "name")
        for key in keys:
            if key not in params:
                raise LabelBuildError(f"{label} params lack the required key {key!r}")
        for key in params:
            if key not in keys:
                raise LabelBuildError(f"{label} params hold the unknown key {key!r}")
        for key in ("source", "name"):
            value = params[key]
            if not isinstance(value, str) or not value:
                raise LabelBuildError(f"{label} param {key!r} must be a non-empty string, got {value!r}")
        bars_ahead = params["bars_ahead"]
        if isinstance(bars_ahead, bool) or not isinstance(bars_ahead, int) or bars_ahead < 1:
            raise LabelBuildError(f"{label} param 'bars_ahead' must be an integer of at least 1, got {bars_ahead!r}")
        self._check_extra(params, label)

    def _check_extra(self, params: Mapping[str, Any], label: str) -> None:
        """Check the builder's own params."""

    def _column(self, params: Mapping[str, Any]) -> LabelColumn:
        return LabelColumn(name=params["name"], type="float")

    def _values(self, x: FloatArray, ahead: FloatArray, params: Mapping[str, Any]) -> FloatArray:
        raise NotImplementedError

    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        """Validate *params* and return one label column with ``horizon = bars_ahead`` and ``every_bar`` sampling.

        Raises:
            LabelBuildError: If a param is missing, unknown or invalid, naming the key.
        """
        self._check(params)
        return LabelSchema(columns=[self._column(params)], horizon=params["bars_ahead"], sampling="every_bar")

    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        """Compute the label column from the ``source`` column of *data*.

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
        ahead = np.full_like(x, np.nan)
        if horizon < len(x):
            ahead[: len(x) - horizon] = x[horizon:]
        return pd.DataFrame({params["name"]: self._values(x, ahead, params)}, index=data.index)


class ForwardValue(_ForwardBuilder):
    """The value of ``source`` ``bars_ahead`` bars ahead: ``x[t + h]``.

    Params (all required): ``source``, the input column; ``bars_ahead``, an
    integer of at least 1; ``name``, the label column's name.
    """

    version = "1"

    def _values(self, x: FloatArray, ahead: FloatArray, params: Mapping[str, Any]) -> FloatArray:
        return _measure("value", x, ahead)


class ForwardReturn(_ForwardBuilder):
    """The return of ``source`` over ``bars_ahead`` bars.

    ``method`` ``simple`` gives ``x[t + h] / x[t] - 1`` and ``log`` gives
    ``ln(x[t + h] / x[t])``. Params (all required): ``source``,
    ``bars_ahead``, ``method`` and ``name``. A zero ``source`` value, or a
    non-positive ratio under ``log``, gives a non-finite value, which
    ``compose_labels`` reports naming the column and timestamp.
    """

    version = "1"
    _extra_keys = ("method",)

    def _check_extra(self, params: Mapping[str, Any], label: str) -> None:
        if params["method"] not in _METHODS:
            raise LabelBuildError(f"{label} param 'method' must be one of {list(_METHODS)}, got {params['method']!r}")

    def _values(self, x: FloatArray, ahead: FloatArray, params: Mapping[str, Any]) -> FloatArray:
        return _measure("return" if params["method"] == "simple" else "log_return", x, ahead)


class ForwardChange(_ForwardBuilder):
    """The change of ``source`` over ``bars_ahead`` bars: ``x[t + h] - x[t]``.

    Params (all required): ``source``, ``bars_ahead`` and ``name``.
    """

    version = "1"

    def _values(self, x: FloatArray, ahead: FloatArray, params: Mapping[str, Any]) -> FloatArray:
        return _measure("change", x, ahead)


class ForwardBinned(_ForwardBuilder):
    """A class label: the bin of a forward measure of ``source`` among ``edges``.

    ``measure`` is ``value`` (``x[t + h]``), ``return`` (the simple return),
    ``log_return`` or ``change`` (``x[t + h] - x[t]``). ``edges`` is a
    strictly increasing list of at least one finite number, and the class is
    the number of edges strictly below the measure, so a measure equal to an
    edge falls in the lower class. The column has ``len(edges) + 1`` classes.
    A null or non-finite measure gives a null class. Params (all required):
    ``source``, ``bars_ahead``, ``measure``, ``edges`` and ``name``.
    """

    version = "1"
    _extra_keys = ("measure", "edges")

    def _check_extra(self, params: Mapping[str, Any], label: str) -> None:
        if params["measure"] not in _MEASURES:
            raise LabelBuildError(
                f"{label} param 'measure' must be one of {list(_MEASURES)}, got {params['measure']!r}"
            )
        edges = params["edges"]
        if not isinstance(edges, list | tuple) or not edges:
            raise LabelBuildError(f"{label} param 'edges' must be a non-empty list of numbers, got {edges!r}")
        for edge in edges:
            if isinstance(edge, bool) or not isinstance(edge, int | float) or not math.isfinite(edge):
                raise LabelBuildError(f"{label} param 'edges' holds {edge!r}; every edge must be a finite number")
        for lower, upper in itertools.pairwise(edges):
            if not lower < upper:
                raise LabelBuildError(f"{label} param 'edges' must be strictly increasing, got {list(edges)}")

    def _column(self, params: Mapping[str, Any]) -> LabelColumn:
        return LabelColumn(name=params["name"], type="class", n_classes=len(params["edges"]) + 1)

    def _values(self, x: FloatArray, ahead: FloatArray, params: Mapping[str, Any]) -> FloatArray:
        measure = _measure(params["measure"], x, ahead)
        edges = np.asarray(params["edges"], dtype="float64")
        finite = np.isfinite(measure)
        classes = np.searchsorted(edges, np.where(finite, measure, 0.0), side="left").astype("float64")
        return np.where(finite, classes, np.nan)


__all__ = ["ForwardBinned", "ForwardChange", "ForwardReturn", "ForwardValue"]
