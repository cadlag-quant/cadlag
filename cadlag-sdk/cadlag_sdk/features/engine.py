# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Batch and per-bar feature composition with output validation."""





from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from cadlag_sdk.features.base import BaseFeatureBuilder, FeatureBuildError
from cadlag_sdk.features.config import FeatureConfig, FeatureGroupDef, FeatureSettingDef, as_feature_config
from cadlag_sdk.features.discovery import FeatureBuilderSet, discover_feature_builders

if TYPE_CHECKING:
    from collections.abc import Iterable

BuilderSource = FeatureBuilderSet | Mapping[str, BaseFeatureBuilder] | None

_BAR_FIELDS = ("timestamp", "open", "high", "low", "close", "volume")


@dataclass(frozen=True)
class FeatureFrame:
    """Result of a batch feature computation.

    Attributes:
        frame: The input columns plus the declared features, in configuration
            order, without the leading warmup rows.
        lookback: Number of leading input rows trimmed as warmup.
        feature_names: Declared feature names, in configuration order.
    """

    frame: pd.DataFrame
    lookback: int
    feature_names: list[str] = field(default_factory=list)


def resolve_group_settings(group: FeatureGroupDef) -> list[FeatureSettingDef]:
    """Return the group's settings with the group-level defaults applied.

    A setting whose ``normalizer`` is ``"none"`` or whose ``range_info`` is
    ``None`` takes the group's value.
    """
    resolved: list[FeatureSettingDef] = []
    for setting in group.settings:
        updates: dict[str, Any] = {}
        if setting.normalizer == "none" and group.normalizer != "none":
            updates["normalizer"] = group.normalizer
        if setting.range_info is None and group.range_info is not None:
            updates["range_info"] = list(group.range_info)
        resolved.append(setting.model_copy(update=updates, deep=True))
    return resolved


def as_builder_set(builders: BuilderSource) -> FeatureBuilderSet:
    """Return *builders* as a :class:`FeatureBuilderSet`, discovering installed ones when ``None``."""
    if builders is None:
        return discover_feature_builders()
    if isinstance(builders, FeatureBuilderSet):
        return builders
    return FeatureBuilderSet(builders)


def check_group_output(
    output: object,
    data: pd.DataFrame,
    group_key: str,
    declared: Sequence[str],
) -> pd.DataFrame:
    """Check one builder's output against its declared names and the input index.

    Returns:
        The output as float64 columns in declared order.

    Raises:
        FeatureBuildError: If the output is not a frame on the input index with
            exactly the declared, numeric columns.
    """
    if not isinstance(output, pd.DataFrame):
        raise FeatureBuildError(f"builder for group {group_key!r} returned {type(output).__name__}, not a DataFrame")
    if not output.index.equals(data.index):
        raise FeatureBuildError(f"builder for group {group_key!r} returned an index that differs from the input index")
    columns = list(output.columns)
    if len(columns) != len(set(columns)) or set(columns) != set(declared):
        raise FeatureBuildError(
            f"builder for group {group_key!r} returned columns {columns}, expected the declared names {list(declared)}"
        )
    ordered = output[list(declared)]
    for name in declared:
        if not pd.api.types.is_numeric_dtype(ordered[name]) or pd.api.types.is_bool_dtype(ordered[name]):
            raise FeatureBuildError(f"feature {name!r} of group {group_key!r} is not numeric")
    return ordered.astype("float64")


def leading_warmup(features: pd.DataFrame) -> int:
    """Return the number of leading warmup rows, enforcing the validity policy.

    The warmup is the leading block of rows with a NaN in any feature. An input
    whose every row has a NaN is all warmup.

    Raises:
        FeatureBuildError: On ±Inf anywhere, or a NaN after the first fully finite
            row, naming the feature and timestamp.
    """
    values = features.to_numpy(dtype="float64", copy=False)
    if values.size == 0:
        return len(features) if features.shape[1] else 0
    infinite = np.isinf(values)
    if infinite.any():
        row, col = np.argwhere(infinite)[0]
        raise FeatureBuildError(
            f"feature {features.columns[col]!r} is infinite at {features.index[row]}; features must be finite"
        )
    missing = np.isnan(values)
    complete = ~missing.any(axis=1)
    if not complete.any():
        return len(features)
    first = int(np.argmax(complete))
    late = missing[first:]
    if late.any():
        row, col = np.argwhere(late)[0]
        raise FeatureBuildError(
            f"feature {features.columns[col]!r} is NaN at {features.index[first + row]}, after warmup ended at "
            f"{features.index[first]}"
        )
    return first


def _check_input(data: pd.DataFrame) -> None:
    if not isinstance(data.index, pd.DatetimeIndex):
        raise FeatureBuildError("feature input must have a DatetimeIndex")
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        raise FeatureBuildError("feature input timestamps must be unique and increasing")


def compose_features(
    data: pd.DataFrame,
    config: FeatureConfig | Mapping[str, Any],
    builders: BuilderSource = None,
) -> FeatureFrame:
    """Compute every configured feature group and compose the result.

    Each group goes to the builder with the longest matching prefix and
    receives the full input. The composed declared features are validated
    before the leading warmup is trimmed once.

    Args:
        data: Input frame on a unique, increasing ``DatetimeIndex``.
        config: The feature configuration.
        builders: Builders keyed by prefix, a :class:`FeatureBuilderSet`, or
            ``None`` to use the installed ``cadlag.features`` providers.

    Raises:
        FeatureBuildError: If a group has no builder, a builder's output breaks
            the contract, or a feature value is invalid.
    """
    validated = as_feature_config(config)
    builder_set = as_builder_set(builders)
    _check_input(data)

    resolved = [
        (key, builder_set.resolve(key), resolve_group_settings(group)) for key, group in validated.groups.items()
    ]

    feature_names: list[str] = []
    outputs: list[pd.DataFrame] = []
    for group_key, builder, settings in resolved:
        declared = [name for setting in settings for name in setting.name]
        taken = set(data.columns).union(feature_names)
        collisions = [name for name in declared if name in taken]
        if collisions or len(declared) != len(set(declared)):
            raise FeatureBuildError(
                f"group {group_key!r} declares names {declared} that repeat or collide with input or earlier "
                f"feature columns: {collisions or 'duplicate within the group'}"
            )
        output = builder.build(data.copy(), group_key, settings)
        outputs.append(check_group_output(output, data, group_key, declared))
        feature_names.extend(declared)

    features = pd.concat(outputs, axis=1) if outputs else pd.DataFrame(index=data.index)
    lookback = leading_warmup(features)
    frame = pd.concat([data, features], axis=1).iloc[lookback:]
    return FeatureFrame(frame=frame, lookback=lookback, feature_names=feature_names)


def _bar_record(bar: object) -> dict[str, Any]:
    if isinstance(bar, Mapping):
        return dict(bar)
    return {name: getattr(bar, name) for name in _BAR_FIELDS}


def bars_to_frame(bars: Iterable[object]) -> pd.DataFrame:
    """Build a feature input frame from bar mappings or bar objects with OHLCV attributes."""
    frame = pd.DataFrame([_bar_record(bar) for bar in bars])
    if frame.empty:
        return pd.DataFrame(columns=list(_BAR_FIELDS[1:]), index=pd.DatetimeIndex([], tz="UTC", name="timestamp"))
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.set_index("timestamp")


def compose_features_for_bar(
    bar: object,
    history: Sequence[object],
    config: FeatureConfig | Mapping[str, Any],
    builders: BuilderSource = None,
) -> dict[str, Any]:
    """Compute the features of the current bar.

    Args:
        bar: The current bar.
        history: Earlier bars, oldest first, excluding *bar*.
        config: The feature configuration.
        builders: As for :func:`compose_features`.

    Returns:
        The current bar's input fields and features, or ``{}`` while the
        history is too short for every feature to be ready.
    """
    data = bars_to_frame([*history, bar])
    result = compose_features(data, config, builders)
    if result.frame.empty:
        return {}
    current = data.index[-1]
    if result.frame.index[-1] != current:
        raise FeatureBuildError(f"feature row for {current} is missing")
    return dict(result.frame.iloc[-1].to_dict())


__all__ = [
    "FeatureFrame",
    "as_builder_set",
    "bars_to_frame",
    "check_group_output",
    "compose_features",
    "compose_features_for_bar",
    "leading_warmup",
    "resolve_group_settings",
]
