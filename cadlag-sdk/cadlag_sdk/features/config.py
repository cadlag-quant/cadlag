# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Feature configuration schema and its stable hash."""





from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class FeatureSettingDef(BaseModel):
    """One feature setting within a group.

    Builder-specific parameters (``timeperiod``, ``fastperiod``, ``window`` and
    so on) are accepted as extra fields, so the schema does not enumerate them.
    ``source`` names the input columns a builder reads; builders document their
    default.
    """

    model_config = ConfigDict(extra="allow")

    name: list[str]
    description: str = ""
    normalizer: str | dict[str, str] = "none"
    range_info: list[float] | dict[str, list[float]] | None = None
    source: list[str] | None = None


class FeatureGroupDef(BaseModel):
    """A named group of feature settings.

    The group-level ``normalizer`` and ``range_info`` are defaults for settings
    that leave their own at the default value.
    """

    settings: list[FeatureSettingDef]
    normalizer: str = "none"
    range_info: list[float] | None = None


class FeatureConfig(BaseModel):
    """Top-level feature configuration.

    ``groups`` is keyed by group key (for example ``"ta_RSI"``); the key selects
    the feature builder whose prefix matches it best. Unknown top-level keys are
    refused; use ``extras`` for top-level metadata.
    """

    model_config = ConfigDict(extra="forbid")

    groups: dict[str, FeatureGroupDef]
    extras: dict[str, Any] = Field(default_factory=dict)

    def feature_names(self) -> list[str]:
        """Return every declared feature name in configuration order."""
        return [name for group in self.groups.values() for setting in group.settings for name in setting.name]


def as_feature_config(config: FeatureConfig | Mapping[str, Any]) -> FeatureConfig:
    """Validate *config* as a :class:`FeatureConfig`.

    Raises:
        ValueError: If *config* is a mapping without a ``groups`` key, or fails validation.
    """
    if isinstance(config, FeatureConfig):
        return config
    if not isinstance(config, Mapping) or "groups" not in config:
        raise ValueError("feature configuration must be a FeatureConfig or a mapping with a 'groups' key")
    return FeatureConfig.model_validate(dict(config))


def calculate_feature_hash(
    feature_list: list[str],
    features_info: dict[str, Any],
    feature_settings: dict[str, Any] | None,
    limit: int = 20,
) -> str:
    """Compute a short SHA-256 hash of a feature configuration's parts.

    Args:
        feature_list: Feature names in configuration order.
        features_info: Group key → feature names.
        feature_settings: JSON-mode dump of the groups, or ``None``.
        limit: Number of hex digits to return.

    Returns:
        Truncated hex digest.
    """
    combined = str(feature_list) + str(features_info)
    if feature_settings is not None:
        combined += str(feature_settings)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()[:limit]


def feature_config_hash(config: FeatureConfig | Mapping[str, Any]) -> str:
    """Return the stable hash of a feature configuration.

    The hash covers the declared feature names, their grouping and the groups'
    settings; ``extras`` does not affect it.
    """
    validated = as_feature_config(config)
    features_info: dict[str, list[str]] = {
        group_key: [name for setting in group.settings for name in setting.name]
        for group_key, group in validated.groups.items()
    }
    feature_list = [name for names in features_info.values() for name in names]
    groups = validated.model_dump(mode="json")["groups"]
    return calculate_feature_hash(feature_list, features_info, groups)


__all__ = [
    "FeatureConfig",
    "FeatureGroupDef",
    "FeatureSettingDef",
    "as_feature_config",
    "calculate_feature_hash",
    "feature_config_hash",
]
