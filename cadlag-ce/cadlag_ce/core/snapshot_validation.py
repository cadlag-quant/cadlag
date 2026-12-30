# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Internal validation for materialized snapshot replay inputs."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cadlag_ce.core.domain import OHLCVBar


def validate_snapshot_bars(snapshot_bars: list[OHLCVBar], feature_lookback: int) -> None:
    """Reject a negative lookback, non-UTC bar timestamps, or bars that are not unique and strictly increasing.

    Bars are checked as given; they are never sorted or deduplicated.
    """
    if type(feature_lookback) is not int or feature_lookback < 0:
        raise ValueError("snapshot feature_lookback must be a nonnegative integer")

    previous: datetime | None = None
    for bar in snapshot_bars:
        timestamp = bar.timestamp
        _require_utc_datetime(timestamp, "OHLCVBar.timestamp")
        if previous is not None and timestamp <= previous:
            raise ValueError("snapshot bar timestamps must be unique and strictly increasing")
        previous = timestamp


def validate_snapshot_coverage(
    snapshot_bars: list[OHLCVBar],
    snapshot_features: dict[datetime, dict[str, Any]],
    feature_lookback: int,
) -> None:
    """Reject invalid ordering, timestamps, incomplete coverage or empty feature mappings."""
    validate_snapshot_bars(snapshot_bars, feature_lookback)
    for timestamp in snapshot_features:
        _require_utc_datetime(timestamp, "snapshot_features key")

    expected = {bar.timestamp for bar in snapshot_bars[feature_lookback:]}
    actual = set(snapshot_features)
    if actual != expected:
        missing = expected - actual
        unexpected = actual - expected
        raise ValueError(
            "snapshot feature coverage mismatch: "
            f"missing={_counted(missing)}, unexpected={_counted(unexpected)}, "
            f"bars={len(snapshot_bars)}, feature_lookback={feature_lookback}"
        )
    for bar in snapshot_bars[feature_lookback:]:
        if not snapshot_features[bar.timestamp]:
            raise ValueError(f"snapshot feature mapping is empty at {bar.timestamp.isoformat()}")


def _counted(timestamps: set[datetime]) -> str:
    """Return how many timestamps there are, with the first and the last of them."""
    if not timestamps:
        return "0"
    return f"{len(timestamps)} (first {min(timestamps).isoformat()}, last {max(timestamps).isoformat()})"


def _require_utc_datetime(value: datetime, label: str) -> None:
    if type(value) is not datetime or value.tzinfo is None or value.utcoffset() != timedelta(0):
        raise ValueError(f"{label} must be a timezone-aware UTC datetime")
