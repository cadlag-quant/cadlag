# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Cadlag CE — Strategy parameter values, dated schedules and the timeline that resolves them.

A strategy version's parameters are a plain mapping or a dated schedule: a mapping
from dates or instants to parameter mappings. ``normalize_parameters`` checks and
normalizes either form, and ``DictBasedParameterTimeline`` resolves the values in
force at a given timestamp with bisect-left inclusive-start semantics.
"""

from __future__ import annotations

import logging
import re
from bisect import bisect_left
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, NamedTuple

from cadlag_ce.core.exceptions import InvalidRequestError

log = logging.getLogger(__name__)

__all__ = [
    "DictBasedParameterTimeline",
    "create_parameter_timeline",
    "normalize_parameters",
]

# A key is date-like when it begins with four digits and a hyphen, or is eight digits
# alone or followed by "T". Only ASCII digits count.
_DATE_LIKE = re.compile(r"[0-9]{4}-|[0-9]{8}(?:T|\Z)")

# The accepted schedule key forms: YYYY-MM-DD, YYYY-MM-DDTHH:MM and YYYY-MM-DDTHH:MM:SS,
# each optionally followed by Z or a +HH:MM / -HH:MM offset.
_SCHEDULE_KEY = re.compile(
    r"(?P<year>[0-9]{4})-(?P<month>[0-9]{2})-(?P<day>[0-9]{2})"
    r"(?:T(?P<hour>[0-9]{2}):(?P<minute>[0-9]{2})(?::(?P<second>[0-9]{2}))?)?"
    r"(?P<zone>Z|(?P<sign>[+-])(?P<zone_hour>[0-9]{2}):(?P<zone_minute>[0-9]{2}))?"
)

_ACCEPTED_FORMS = (
    "YYYY-MM-DD, YYYY-MM-DDTHH:MM or YYYY-MM-DDTHH:MM:SS, each optionally followed by Z or a +HH:MM or -HH:MM offset"
)


def _is_date_like(key: str) -> bool:
    """Return True when the key begins like a date, so a mapping holding it is a dated schedule."""
    return _DATE_LIKE.match(key) is not None


def _schedule_instant(key: str) -> datetime | None:
    """Return the UTC instant a schedule key names, or None when the key cannot be accepted.

    A key without an offset is UTC and a date alone is 00:00 UTC that day. None covers a
    key outside the accepted forms, an impossible date, time or offset, and an instant
    that falls outside the supported years once converted to UTC.
    """
    match = _SCHEDULE_KEY.fullmatch(key)
    if match is None:
        return None
    zone_offset = timedelta(0)
    if match["sign"] is not None:
        zone_minutes = int(match["zone_minute"])
        if zone_minutes > 59:
            return None
        zone_offset = timedelta(hours=int(match["zone_hour"]), minutes=zone_minutes)
        if match["sign"] == "-":
            zone_offset = -zone_offset
    try:
        local = datetime(
            int(match["year"]),
            int(match["month"]),
            int(match["day"]),
            int(match["hour"] or 0),
            int(match["minute"] or 0),
            int(match["second"] or 0),
            tzinfo=timezone(zone_offset),
        )
        return local.astimezone(UTC)
    except (ValueError, OverflowError):
        return None


def normalize_parameters(params: object) -> dict[str, Any]:
    """Check strategy parameters and return them in normalized form.

    ``None`` normalizes to an empty mapping. A mapping with no date-like key is a plain
    mapping and is returned as a copy with its values untouched. A mapping with any
    date-like key is a dated schedule: every key must be one of ``YYYY-MM-DD``,
    ``YYYY-MM-DDTHH:MM`` or ``YYYY-MM-DDTHH:MM:SS``, each optionally followed by ``Z``
    or a ``±HH:MM`` offset, and every value must be a mapping. A key without an offset
    is UTC. The result is keyed by ``YYYY-MM-DDTHH:MM:SS+00:00``, sorted by instant.

    Raises ``InvalidRequestError``, naming the offending key, for a value that is not a
    mapping or ``None`` (a path included), a key that is not a string, a schedule key
    outside the accepted forms or naming an impossible date, time or offset, a schedule
    value that is not a mapping, and two schedule keys that name one instant.
    """
    if params is None:
        return {}
    if not isinstance(params, Mapping):
        raise InvalidRequestError(
            f"Parameters must be a mapping or null, never a path or any other value; got {type(params).__name__}"
        )
    for key in params:
        if not isinstance(key, str):
            raise InvalidRequestError(f"Parameter key {key!r} is not a string; parameter keys must be strings")
    if not any(_is_date_like(key) for key in params):
        return dict(params)

    schedule: dict[datetime, dict[str, Any]] = {}
    named_by: dict[datetime, str] = {}
    for key, value in params.items():
        instant = _schedule_instant(key)
        if instant is None:
            raise InvalidRequestError(
                f"Parameter schedule key {key!r} is not an accepted key form or names an impossible date or time; "
                f"accepted forms: {_ACCEPTED_FORMS}"
            )
        if not isinstance(value, Mapping):
            raise InvalidRequestError(
                f"Parameter schedule key {key!r} must hold a mapping of parameter values; got {type(value).__name__}"
            )
        if instant in named_by:
            raise InvalidRequestError(
                f"Parameter schedule keys {named_by[instant]!r} and {key!r} name the same instant ({instant.isoformat()})"
            )
        named_by[instant] = key
        schedule[instant] = dict(value)
    return {instant.isoformat(): schedule[instant] for instant in sorted(schedule)}


def _as_utc(timestamp: datetime) -> datetime:
    """Read a timestamp without a time zone as UTC, and convert an aware one to UTC."""
    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        return timestamp.replace(tzinfo=UTC)
    return timestamp.astimezone(UTC)


class _Values(NamedTuple):
    """The values a timeline holds: a plain mapping, or a schedule with its sorted change points."""

    plain: dict[str, Any]
    schedule: dict[datetime, dict[str, Any]]
    change_points: list[datetime]


def _arrange(params: Mapping[str, Any] | None) -> _Values:
    """Normalize parameters and arrange them for resolution."""
    normalized = normalize_parameters(params)
    if not any(_is_date_like(key) for key in normalized):
        return _Values(plain=normalized, schedule={}, change_points=[])
    schedule = {datetime.fromisoformat(key): values for key, values in normalized.items()}
    return _Values(plain={}, schedule=schedule, change_points=sorted(schedule))


class DictBasedParameterTimeline:
    """Resolves a strategy version's parameters, a plain mapping or a dated schedule, by timestamp.

    A plain mapping resolves to itself at every timestamp and has no change points. A dated
    schedule resolves by its change points, which are UTC instants with an inclusive start.
    A timestamp without a time zone is read as UTC.
    """

    CAPABILITY_KEY: str = "parameter_timeline"

    def __init__(self, params: Mapping[str, Any] | None = None) -> None:
        self._values = _arrange(params)

    def resolve(self, timestamp: datetime) -> dict[str, Any]:
        """Return a copy of the parameter values in force at the timestamp.

        A timestamp exactly on a change point takes that change point's values. Before the
        first change point the earliest values are returned and a warning is logged; after
        the last, the last values persist.
        """
        values = self._values
        if not values.change_points:
            return values.plain.copy()
        instant = _as_utc(timestamp)
        idx = bisect_left(values.change_points, instant)
        if idx == 0 and instant < values.change_points[0]:
            log.warning(
                "parameter_timeline.before_first_period",
                extra={"timestamp": instant, "earliest": values.change_points[0]},
            )
            return values.schedule[values.change_points[0]].copy()
        if idx < len(values.change_points) and values.change_points[idx] == instant:
            return values.schedule[values.change_points[idx]].copy()
        return values.schedule[values.change_points[idx - 1]].copy()

    def get_change_points(self) -> list[datetime]:
        """Return the schedule's change points as UTC instants; empty for a plain mapping."""
        return list(self._values.change_points)

    @property
    def start_date(self) -> datetime | None:
        """The first change point, or None for a plain mapping."""
        change_points = self._values.change_points
        return change_points[0] if change_points else None

    @property
    def end_date(self) -> datetime | None:
        """The last change point, or None for a plain mapping."""
        change_points = self._values.change_points
        return change_points[-1] if change_points else None

    def replace(self, params: Mapping[str, Any] | None) -> None:
        """Swap the held values in place, from a plain mapping to a schedule or back.

        The new values are normalized first, so a refusal raises ``InvalidRequestError``
        before anything changes. Anything holding this timeline reads the new values from
        its next ``resolve`` call.
        """
        self._values = _arrange(params)


def create_parameter_timeline(params: Mapping[str, Any] | None) -> DictBasedParameterTimeline:
    """Build a timeline from a mapping or None.

    A string, or any other value that is not a mapping, is refused with
    ``InvalidRequestError``: parameters are never read from a path.
    """
    return DictBasedParameterTimeline(params)
