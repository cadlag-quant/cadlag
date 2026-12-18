# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""SMA and RSI feature recipe for Starter demos."""

from __future__ import annotations

from typing import Any

from cadlag_sdk.features import FeatureConfig, FeatureGroupDef, FeatureSettingDef


def build_sma_rsi_feature_config(
    *,
    fast_window: int = 10,
    slow_window: int = 30,
    rsi_window: int = 14,
) -> FeatureConfig:
    """Build a public SMA/RSI feature configuration."""
    _validate_windows(fast_window=fast_window, slow_window=slow_window, rsi_window=rsi_window)
    return FeatureConfig(
        groups={
            "ta_SMA": FeatureGroupDef(
                settings=[
                    FeatureSettingDef.model_validate(
                        {
                            "name": ["sma_fast"],
                            "description": f"{fast_window}-bar simple moving average",
                            "timeperiod": fast_window,
                        }
                    ),
                    FeatureSettingDef.model_validate(
                        {
                            "name": ["sma_slow"],
                            "description": f"{slow_window}-bar simple moving average",
                            "timeperiod": slow_window,
                        }
                    ),
                ]
            ),
            "ta_RSI": FeatureGroupDef(
                settings=[
                    FeatureSettingDef.model_validate(
                        {
                            "name": ["rsi"],
                            "description": f"{rsi_window}-bar relative strength index",
                            "source": ["close"],
                            "timeperiod": rsi_window,
                        }
                    )
                ]
            ),
        },
        extras={
            "feature_names": ["sma_fast", "sma_slow", "rsi"],
            "windows": {"fast": fast_window, "slow": slow_window, "rsi": rsi_window},
        },
    )


def feature_config_payload(
    *,
    name: str = "starter_sma_rsi",
    fast_window: int = 10,
    slow_window: int = 30,
    rsi_window: int = 14,
) -> dict[str, Any]:
    """Return a payload shape convenient for SDK feature-set registration."""
    config = build_sma_rsi_feature_config(
        fast_window=fast_window,
        slow_window=slow_window,
        rsi_window=rsi_window,
    )
    return {
        "name": name,
        "description": "Starter SMA/RSI feature recipe",
        "feature_config": config.model_dump(mode="json"),
    }


def _validate_windows(*, fast_window: int, slow_window: int, rsi_window: int) -> None:
    if fast_window < 2:
        raise ValueError("fast_window must be at least 2")
    if slow_window <= fast_window:
        raise ValueError("slow_window must be greater than fast_window")
    if rsi_window < 2:
        raise ValueError("rsi_window must be at least 2")


__all__ = ["build_sma_rsi_feature_config", "feature_config_payload"]
