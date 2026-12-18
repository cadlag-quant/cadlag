# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Feature configuration, the feature builder contract and its composition engine.

Feature builders are discovered from the ``cadlag.features`` entry-point group.
"""

from __future__ import annotations

from cadlag_sdk.features.base import (
    BaseFeatureBuilder,
    FeatureBuilderConflictError,
    FeatureBuilderNotFoundError,
    FeatureBuildError,
    FeatureConformanceError,
)
from cadlag_sdk.features.config import (
    FeatureConfig,
    FeatureGroupDef,
    FeatureSettingDef,
    as_feature_config,
    calculate_feature_hash,
    feature_config_hash,
)
from cadlag_sdk.features.conformance import check_builder_conformance
from cadlag_sdk.features.discovery import FEATURES_ENTRY_POINT_GROUP, FeatureBuilderSet, discover_feature_builders
from cadlag_sdk.features.engine import (
    FeatureFrame,
    bars_to_frame,
    compose_features,
    compose_features_for_bar,
    resolve_group_settings,
)

__all__ = [
    "FEATURES_ENTRY_POINT_GROUP",
    "BaseFeatureBuilder",
    "FeatureBuildError",
    "FeatureBuilderConflictError",
    "FeatureBuilderNotFoundError",
    "FeatureBuilderSet",
    "FeatureConfig",
    "FeatureConformanceError",
    "FeatureFrame",
    "FeatureGroupDef",
    "FeatureSettingDef",
    "as_feature_config",
    "bars_to_frame",
    "calculate_feature_hash",
    "check_builder_conformance",
    "compose_features",
    "compose_features_for_bar",
    "discover_feature_builders",
    "feature_config_hash",
    "resolve_group_settings",
]
