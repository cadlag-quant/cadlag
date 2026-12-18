# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Conformance check for feature builders."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from cadlag_sdk.features.base import BaseFeatureBuilder, FeatureBuildError, FeatureConformanceError
from cadlag_sdk.features.config import FeatureGroupDef
from cadlag_sdk.features.engine import check_group_output, leading_warmup, resolve_group_settings

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    import pandas as pd


def _default_cut_points(rows: int, count: int = 24) -> list[int]:
    return sorted({int(point) for point in np.linspace(1, rows, num=min(count, rows))})


def check_builder_conformance(
    builder: BaseFeatureBuilder,
    data: pd.DataFrame,
    group_key: str,
    group: FeatureGroupDef | Mapping[str, Any],
    *,
    cut_points: Iterable[int] | None = None,
    tolerance: float = 1e-9,
) -> None:
    """Check that *builder* meets the feature builder contract on *data*.

    The check covers the declared output names, alignment with the input
    index, numeric validity (finite after a leading warmup) and prefix
    invariance: computing on the first ``k`` rows must reproduce row ``k - 1``
    of the full computation, so no value depends on later rows.

    Args:
        builder: The builder under test.
        data: Input frame on a unique, increasing ``DatetimeIndex``.
        group_key: A group key the builder handles.
        group: The group configuration to compute.
        cut_points: Prefix lengths to compare; by default about 24 points
            spread over the input.
        tolerance: Absolute and relative tolerance for the prefix comparison.

    Raises:
        FeatureConformanceError: If any part of the contract is broken.
    """
    if not any(group_key.startswith(prefix) for prefix in builder.prefixes):
        raise FeatureConformanceError(f"group key {group_key!r} does not match the builder's prefixes")
    group_def = group if isinstance(group, FeatureGroupDef) else FeatureGroupDef.model_validate(dict(group))
    settings = resolve_group_settings(group_def)
    declared = [name for setting in settings for name in setting.name]

    try:
        full = check_group_output(builder.build(data.copy(), group_key, settings), data, group_key, declared)
        leading_warmup(full)
    except FeatureBuildError as exc:
        raise FeatureConformanceError(str(exc)) from exc

    points = _default_cut_points(len(data)) if cut_points is None else sorted(set(cut_points))
    for point in points:
        if not 1 <= point <= len(data):
            raise ValueError(f"cut point {point} is outside 1..{len(data)}")
        prefix = data.iloc[:point]
        try:
            partial = check_group_output(builder.build(prefix.copy(), group_key, settings), prefix, group_key, declared)
        except FeatureBuildError as exc:
            raise FeatureConformanceError(f"on the first {point} rows: {exc}") from exc
        expected = full.iloc[point - 1].to_numpy(dtype="float64")
        actual = partial.iloc[-1].to_numpy(dtype="float64")
        if not np.allclose(actual, expected, rtol=tolerance, atol=tolerance, equal_nan=True):
            diverging = [
                name
                for name, a, e in zip(declared, actual, expected, strict=True)
                if not np.allclose(a, e, rtol=tolerance, atol=tolerance, equal_nan=True)
            ]
            raise FeatureConformanceError(
                f"features {diverging} at {data.index[point - 1]} change when later rows are added; "
                "a value may depend only on its own and earlier rows"
            )


__all__ = ["check_builder_conformance"]
