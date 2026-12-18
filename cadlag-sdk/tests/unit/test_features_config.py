# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the feature configuration schema and its hash."""



from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

import cadlag_sdk.features as features_pkg
from cadlag_sdk.features import FeatureConfig, as_feature_config, feature_config_hash

# Value computed with the SDK feature builder this package replaced, at the
# plan's starting point; FeatureRegistry persists it with every feature set.
_FIXED_CONFIG: dict[str, Any] = {
    "groups": {
        "raw_pct": {"settings": [{"name": ["close_pct", "volume_pct"]}]},
        "ta_RSI": {"settings": [{"name": ["rsi"], "timeperiod": 14, "source": ["close"]}], "normalizer": "minmax"},
    },
}
_FIXED_CONFIG_HASH = "91023512889625171cb5"


def test_feature_config_schema_round_trip() -> None:
    config = FeatureConfig.model_validate(
        {
            "groups": {
                "ta_MACD": {
                    "settings": [
                        {
                            "name": ["macd", "macdsignal", "macdhist"],
                            "fastperiod": 12,
                            "slowperiod": 26,
                            "signalperiod": 9,
                            "normalizer": {"macd": "minmax"},
                            "range_info": {"macd": [-30.0, 30.0]},
                        }
                    ],
                    "range_info": [0.0, 1.0],
                }
            },
            "extras": {"note": "kept"},
        }
    )

    dumped = config.model_dump(mode="json")
    again = FeatureConfig.model_validate(dumped)

    assert again == config
    assert dumped["groups"]["ta_MACD"]["settings"][0]["fastperiod"] == 12
    assert config.feature_names() == ["macd", "macdsignal", "macdhist"]


def test_feature_hash_matches_starting_point_golden() -> None:
    assert feature_config_hash(_FIXED_CONFIG) == _FIXED_CONFIG_HASH
    assert feature_config_hash(FeatureConfig.model_validate(_FIXED_CONFIG)) == _FIXED_CONFIG_HASH


def test_feature_hash_ignores_extras() -> None:
    changed = {**_FIXED_CONFIG, "extras": {"feature_hash": "x"}}

    assert feature_config_hash(changed) == _FIXED_CONFIG_HASH


def test_mapping_without_groups_is_rejected() -> None:
    with pytest.raises(ValueError, match="groups"):
        as_feature_config({"features": ["close"]})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("target", {"kind": "direction", "columns": ["direction"]}),
        ("target_column", "close"),
        ("label", {"name": "y"}),
        ("rule_config", {"indicator": "rsi_threshold"}),
    ],
)
def test_feature_config_refuses_an_unknown_top_level_key(key: str, value: Any) -> None:
    with pytest.raises(ValidationError, match=key):
        FeatureConfig.model_validate({**_FIXED_CONFIG, key: value})


def test_features_package_exports_no_label_specification() -> None:
    assert not hasattr(features_pkg, "TargetSpec")
    assert not hasattr(features_pkg, "specified_label_columns")
    assert "TargetSpec" not in features_pkg.__all__
    assert "specified_label_columns" not in features_pkg.__all__
    assert not hasattr(FeatureConfig, "label_columns")
