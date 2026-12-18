# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Broker timezone verification: detects UTC offset from raw server time and compares to config."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from cadlag_ce.core.broker_types import ServerClock

# A server clock is read against UTC on a quarter-hour grid (zones such as +05:45 exist),
# inside the range of UTC offsets in use (-12:00 to +14:00).
_OFFSET_GRID_SECONDS = 900
_MIN_OFFSET_SECONDS = -12 * 3600
_MAX_OFFSET_SECONDS = 14 * 3600


@dataclass(frozen=True)
class TimezoneVerification:
    """Result of a broker timezone verification check."""

    configured_timezone: str
    expected_offset: timedelta
    observed_offset: timedelta
    match: bool
    message: str
    conclusive: bool = True
    reason: str = ""


def detect_utc_offset(raw_server_time: datetime) -> timedelta:
    """Detect the UTC offset implied by the raw server timestamp.

    If the timestamp is timezone-aware, returns its utcoffset directly.
    If naive, compares to current UTC to estimate the offset.
    """
    if raw_server_time.tzinfo is not None:
        offset = raw_server_time.utcoffset()
        return offset if offset is not None else timedelta(0)
    now_utc = datetime.now(UTC)
    diff = raw_server_time - now_utc.replace(tzinfo=None)
    rounded_hours = round(diff.total_seconds() / 3600)
    return timedelta(hours=rounded_hours)


def verify_broker_timezone(
    raw_server_time: datetime,
    configured_timezone: str,
    tolerance_seconds: int = 300,
) -> TimezoneVerification:
    """Verify that the broker's raw server time matches the configured timezone.

    Compares the observed UTC offset in ``raw_server_time`` against the
    expected offset of the clock ``configured_timezone`` names (a zone, with
    an optional whole-hour offset) at the current moment.
    Returns a TimezoneVerification indicating whether they match within
    the given tolerance.
    """
    now_utc = datetime.now(UTC)
    expected_offset = ServerClock.parse(configured_timezone).offset_at(now_utc)
    observed_offset = detect_utc_offset(raw_server_time)

    diff_seconds = abs((expected_offset - observed_offset).total_seconds())
    match = diff_seconds <= tolerance_seconds

    if match:
        message = (
            f"Broker timezone verified: configured={configured_timezone}, "
            f"expected_offset={expected_offset}, observed_offset={observed_offset}"
        )
    else:
        message = (
            f"Broker timezone MISMATCH: configured={configured_timezone} "
            f"(expected_offset={expected_offset}), "
            f"observed_offset={observed_offset}, "
            f"diff={diff_seconds:.0f}s > tolerance={tolerance_seconds}s"
        )

    return TimezoneVerification(
        configured_timezone=configured_timezone,
        expected_offset=expected_offset,
        observed_offset=observed_offset,
        match=match,
        message=message,
    )


def verify_server_clock(
    server_epoch: float,
    previous_epoch: float | None,
    configured_timezone: str,
    *,
    now: datetime | None = None,
    tolerance_seconds: int = 300,
) -> TimezoneVerification:
    """Verify the configured server clock against a broker tick epoch.

    MT5 stamps a tick with the server's wall clock, so ``server_epoch`` minus the
    current UTC time is the server's UTC offset plus the tick's age. The result is
    conclusive only when the tick is live and the difference sits within the
    tolerance of a quarter-hour offset in the range -12:00 to +14:00:

    - ``previous_epoch`` is an earlier sample of the same tick source. A tick whose
      epoch did not advance is stale (market closed, quiet symbol): reason
      ``stale_tick``.
    - A difference off the quarter-hour grid, or outside the range, says nothing
      about the zone: reason ``off_grid``.

    A stale or off-grid tick never reports a mismatch. ``now`` is injectable for tests.
    """
    now_utc = now if now is not None else datetime.now(UTC)
    expected_offset = ServerClock.parse(configured_timezone).offset_at(now_utc)
    diff = server_epoch - now_utc.timestamp()
    nearest = round(diff / _OFFSET_GRID_SECONDS) * _OFFSET_GRID_SECONDS
    observed_offset = timedelta(seconds=nearest)

    reason = ""
    if previous_epoch is None or server_epoch <= previous_epoch:
        reason = "stale_tick"
    elif abs(diff - nearest) > tolerance_seconds or not (_MIN_OFFSET_SECONDS <= nearest <= _MAX_OFFSET_SECONDS):
        reason = "off_grid"
    if reason:
        return TimezoneVerification(
            configured_timezone=configured_timezone,
            expected_offset=expected_offset,
            observed_offset=observed_offset,
            match=False,
            message=(
                f"Broker timezone unverified ({reason}): configured={configured_timezone}, tick minus UTC={diff:.0f}s"
            ),
            conclusive=False,
            reason=reason,
        )

    diff_seconds = abs((expected_offset - observed_offset).total_seconds())
    match = diff_seconds <= tolerance_seconds
    if match:
        message = (
            f"Broker timezone verified: configured={configured_timezone}, "
            f"expected_offset={expected_offset}, observed_offset={observed_offset}"
        )
    else:
        message = (
            f"Broker timezone MISMATCH: configured={configured_timezone} "
            f"(expected_offset={expected_offset}), "
            f"observed_offset={observed_offset}, "
            f"diff={diff_seconds:.0f}s > tolerance={tolerance_seconds}s"
        )
    return TimezoneVerification(
        configured_timezone=configured_timezone,
        expected_offset=expected_offset,
        observed_offset=observed_offset,
        match=match,
        message=message,
    )
