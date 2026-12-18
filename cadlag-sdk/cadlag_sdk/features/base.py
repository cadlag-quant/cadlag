# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Base class and errors for feature builders."""




from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import pandas as pd

    from cadlag_sdk.features.config import FeatureSettingDef


class FeatureBuildError(ValueError):
    """A feature could not be computed, or a builder's output broke the contract."""


class FeatureBuilderNotFoundError(FeatureBuildError):
    """No installed feature builder handles a group key."""


class FeatureBuilderConflictError(FeatureBuildError):
    """Two feature builders declare the same group-key prefix."""


class FeatureConformanceError(FeatureBuildError):
    """A feature builder failed the SDK conformance check."""


class BaseFeatureBuilder(ABC):
    """Base class for a feature builder.

    A builder declares the group-key prefixes it handles in ``prefixes``. A
    group key is computed by the installed builder with the longest prefix
    that the key starts with, so ``"ta_MACD"`` may override ``"ta_"``.

    ``build`` receives the full input frame and returns one column per
    declared feature name, on the same index. Leading rows may be NaN while
    the feature warms up; every later value must be finite. A value must
    depend only on its own row and earlier rows.

    Publish builders from a package through the ``cadlag.features``
    entry-point group: the entry point names a zero-argument callable that
    returns builder instances.
    """

    prefixes: tuple[str, ...] = ()

    @abstractmethod
    def build(self, data: pd.DataFrame, group_key: str, settings: Sequence[FeatureSettingDef]) -> pd.DataFrame:
        """Compute the features of one group.

        Args:
            data: Input frame with a sorted, unique ``DatetimeIndex`` and at least
                ``open``, ``high``, ``low``, ``close`` and ``volume`` columns.
            group_key: The configuration's group key.
            settings: The group's settings, with group-level defaults applied.

        Returns:
            A frame on ``data.index`` with exactly the settings' declared names.
        """

    @staticmethod
    def source_column(data: pd.DataFrame, setting: FeatureSettingDef, default: str = "close") -> pd.Series:
        """Return the setting's first ``source`` column, or *default* when none is declared.

        Raises:
            FeatureBuildError: If the column is not in *data*.
        """
        column = setting.source[0] if setting.source else default
        if column not in data.columns:
            raise FeatureBuildError(f"feature {setting.name} reads source column {column!r}, which the input lacks")
        return data[column].astype("float64")

    @staticmethod
    def parameter(setting: FeatureSettingDef, name: str) -> int:
        """Return a required positive integer parameter of *setting*.

        Raises:
            FeatureBuildError: If the parameter is missing or not a positive integer.
        """
        value = (setting.model_extra or {}).get(name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise FeatureBuildError(f"feature {setting.name} needs a positive integer {name!r}, got {value!r}")
        return value


__all__ = [
    "BaseFeatureBuilder",
    "FeatureBuildError",
    "FeatureBuilderConflictError",
    "FeatureBuilderNotFoundError",
    "FeatureConformanceError",
]
