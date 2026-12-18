# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Session calendar: generates valid bar timestamps for Phantom instruments."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING
from zoneinfo import ZoneInfo

if TYPE_CHECKING:
    from cadlag_ce.data.phantom.config import PhantomSessionConfig

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_utc(dt: datetime) -> datetime:
    """Ensure a datetime is UTC-aware."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


_WEEK_SECONDS = 604800


def floor_to_bar_open(ts: datetime, interval_seconds: int) -> datetime:
    """The open time of the bar containing ``ts``: the latest bar boundary at or before it.

    Intervals up to one day align to UTC midnight; a week aligns to Monday 00:00 UTC.
    """
    ts = ts.astimezone(UTC)
    if interval_seconds == _WEEK_SECONDS:
        midnight = ts.replace(hour=0, minute=0, second=0, microsecond=0)
        return midnight - timedelta(days=midnight.weekday())
    seconds = int(ts.timestamp())
    return datetime.fromtimestamp(seconds - seconds % interval_seconds, UTC)


def ceil_to_bar_open(ts: datetime, interval_seconds: int) -> datetime:
    """The earliest bar boundary at or after ``ts``."""
    floor = floor_to_bar_open(ts, interval_seconds)
    return floor if floor == ts else floor + timedelta(seconds=interval_seconds)


def _last_bar_open(close: datetime, interval_seconds: int) -> datetime:
    """The open of the bar that holds the last instant before a session closes at ``close``."""
    return floor_to_bar_open(close - timedelta(microseconds=1), interval_seconds)


def _local_date(dt: datetime, tz: ZoneInfo) -> date:
    """Return the calendar date of *dt* in the given timezone."""
    return dt.astimezone(tz).date()


# ---------------------------------------------------------------------------
# SessionCalendar
# ---------------------------------------------------------------------------


class SessionCalendar:
    """Generates valid bar timestamps for a single Phantom instrument.

    Given a :class:`PhantomSessionConfig` and an IANA timezone string,
    :meth:`next_bar_timestamp` advances ``prev_ts`` by ``interval_seconds``,
    then skips forward until the resulting timestamp is inside the configured
    trading session.  A skip lands on a bar boundary, and
    :meth:`prev_bar_timestamp` retreats to the bar that holds the last instant of
    the session, so bars open on interval boundaries on either side of a closed period.

    Modes:
    - ``always_on`` — every timestamp is valid (no skipping).
    - ``fx_24x5`` — skip weekends: Friday 22:00 UTC → Sunday 22:00 UTC.
    - ``equities_rth`` — skip outside regular trading hours (RTH) in the
      configured IANA timezone, and skip weekends / holidays.
    """

    # UTC hours at which the FX market reopens on Saturday/Sunday
    _FX_WEEKEND_CLOSE_WEEKDAY = 4  # Friday (0=Monday)
    _FX_WEEKEND_CLOSE_HOUR_UTC = 22  # 22:00 UTC Friday market close
    _FX_WEEKEND_REOPEN_WEEKDAY = 6  # Sunday
    _FX_WEEKEND_REOPEN_HOUR_UTC = 22  # 22:00 UTC Sunday market open

    def __init__(self, config: PhantomSessionConfig, timezone_str: str | None = None) -> None:
        tz_name = timezone_str or config.timezone or "UTC"
        self._tz = ZoneInfo(tz_name)
        self._config = config
        self._holidays: set[date] = set(config.holidays)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def next_bar_timestamp(self, prev_ts: datetime, interval_seconds: int) -> datetime:
        """Return the timestamp of the bar that follows *prev_ts*.

        The raw next timestamp is ``prev_ts + interval_seconds``.  For
        ``always_on`` this is returned immediately.  For the other modes the
        timestamp is advanced until it falls inside a valid session window.

        Args:
            prev_ts: UTC-aware (or naive UTC) datetime of the previous bar.
            interval_seconds: Bar duration in seconds.

        Returns:
            UTC-aware datetime of the next bar.
        """
        candidate = _to_utc(prev_ts) + timedelta(seconds=interval_seconds)
        mode = self._config.mode

        if mode == "always_on":
            return candidate

        if mode == "fx_24x5":
            return self._advance_fx(candidate, interval_seconds)

        if mode == "equities_rth":
            return self._advance_rth(candidate, interval_seconds)

        # Fallback: treat as always_on
        return candidate

    def prev_bar_timestamp(self, ts: datetime, interval_seconds: int) -> datetime:
        """Return the timestamp of the bar that precedes *ts*.

        The raw previous timestamp is ``ts - interval_seconds``.  For
        ``always_on`` this is returned immediately.  For the other modes the
        timestamp is retreated until it falls inside a valid session window.

        Args:
            ts: UTC-aware (or naive UTC) datetime of the current bar.
            interval_seconds: Bar duration in seconds.

        Returns:
            UTC-aware datetime of the preceding bar.
        """
        candidate = _to_utc(ts) - timedelta(seconds=interval_seconds)
        mode = self._config.mode

        if mode == "always_on":
            return candidate

        if mode == "fx_24x5":
            return self._retreat_fx(candidate, interval_seconds)

        if mode == "equities_rth":
            return self._retreat_rth(candidate, interval_seconds)

        return candidate

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _advance_fx(self, ts: datetime, interval_seconds: int) -> datetime:
        """Skip the FX weekend (Fri 22:00 UTC - Sun 22:00 UTC)."""
        # Loop at most a small number of times (a bar can never be > 7 days long)
        for _ in range(int(7 * 24 * 3600 // max(interval_seconds, 1)) + 2):
            if self._is_fx_open(ts):
                return ts
            # Advance to the first bar boundary at or after Sunday 22:00 UTC, or to the reopen itself
            # when that boundary is closed too.
            reopen = self._next_fx_open(ts)
            aligned = ceil_to_bar_open(reopen, interval_seconds)
            ts = aligned if self._is_fx_open(aligned) else reopen
        return ts  # safety fallback

    def _retreat_fx(self, ts: datetime, interval_seconds: int) -> datetime:
        """Walk backward past the FX weekend to the most recent open timestamp."""
        for _ in range(int(7 * 24 * 3600 // max(interval_seconds, 1)) + 2):
            if self._is_fx_open(ts):
                return ts
            ts = self._prev_fx_close(ts, interval_seconds)
        return ts  # safety fallback

    def _is_fx_open(self, ts: datetime) -> bool:
        """Return True when the FX market is open at *ts*."""
        # weekday(): 0=Mon, 4=Fri, 5=Sat, 6=Sun
        wd = ts.weekday()
        if wd == 5:  # Saturday: always closed
            return False
        if wd == 6:  # Sunday: closed until 22:00 UTC
            return ts.hour >= self._FX_WEEKEND_REOPEN_HOUR_UTC
        if wd == 4:  # Friday: closed from 22:00 UTC onwards
            return ts.hour < self._FX_WEEKEND_CLOSE_HOUR_UTC
        return True

    def _next_fx_open(self, ts: datetime) -> datetime:
        """Jump a weekend-interior timestamp to the next Sunday 22:00 UTC."""
        wd = ts.weekday()
        if wd == 4 and ts.hour >= self._FX_WEEKEND_CLOSE_HOUR_UTC:
            # Friday after close — jump to Sunday 22:00 UTC
            days_to_sunday = 2
        elif wd == 5:
            # Saturday — jump to Sunday 22:00 UTC
            days_to_sunday = 1
        elif wd == 6 and ts.hour < self._FX_WEEKEND_REOPEN_HOUR_UTC:
            # Sunday before open — stay on Sunday, advance to 22:00
            return ts.replace(hour=self._FX_WEEKEND_REOPEN_HOUR_UTC, minute=0, second=0, microsecond=0)
        else:
            return ts
        # Advance to Sunday 22:00 UTC
        next_sunday = ts + timedelta(days=days_to_sunday)
        return next_sunday.replace(hour=self._FX_WEEKEND_REOPEN_HOUR_UTC, minute=0, second=0, microsecond=0)

    def _prev_fx_close(self, ts: datetime, interval_seconds: int) -> datetime:
        """Jump a weekend-interior timestamp to the open of the bar that holds the previous FX close."""
        wd = ts.weekday()
        if wd == 5:
            # Saturday — return the Friday bar that holds the 22:00 UTC close
            prev_friday = ts - timedelta(days=1)
            return _last_bar_open(
                prev_friday.replace(hour=self._FX_WEEKEND_CLOSE_HOUR_UTC, minute=0, second=0, microsecond=0),
                interval_seconds,
            )
        if wd == 6 and ts.hour < self._FX_WEEKEND_REOPEN_HOUR_UTC:
            # Sunday before open — return the Friday bar that holds the 22:00 UTC close
            prev_friday = ts - timedelta(days=2)
            return _last_bar_open(
                prev_friday.replace(hour=self._FX_WEEKEND_CLOSE_HOUR_UTC, minute=0, second=0, microsecond=0),
                interval_seconds,
            )
        if wd == 4 and ts.hour >= self._FX_WEEKEND_CLOSE_HOUR_UTC:
            # Friday after close — step back to the bar that holds the 22:00 UTC close
            return _last_bar_open(
                ts.replace(hour=self._FX_WEEKEND_CLOSE_HOUR_UTC, minute=0, second=0, microsecond=0), interval_seconds
            )
        return ts

    def _advance_rth(self, ts: datetime, interval_seconds: int) -> datetime:
        """Skip outside equities RTH (incl. weekends and holidays)."""
        for _ in range(int(7 * 24 * 3600 // max(interval_seconds, 1)) + 2):
            if self._is_rth_open(ts):
                return ts
            # The first bar boundary at or after the open, or the open itself when that boundary is closed
            # (a daily or weekly UTC boundary never falls inside an equities session).
            reopen = self._next_rth_open(ts)
            aligned = ceil_to_bar_open(reopen, interval_seconds)
            ts = aligned if self._is_rth_open(aligned) else reopen
        return ts

    def _retreat_rth(self, ts: datetime, interval_seconds: int) -> datetime:
        """Walk backward past equities closed hours to the most recent RTH timestamp."""
        for _ in range(int(7 * 24 * 3600 // max(interval_seconds, 1)) + 2):
            if self._is_rth_open(ts):
                return ts
            ts = self._prev_rth_close(ts, interval_seconds)
        return ts

    def _is_rth_open(self, ts: datetime) -> bool:
        """Return True when equities RTH is open at *ts* (local time)."""
        local = ts.astimezone(self._tz)
        local_date = local.date()

        # Weekend
        if local_date.weekday() in (5, 6):
            return False
        # Holiday
        if local_date in self._holidays:
            return False
        # Outside RTH window
        local_time = local.time()
        rth_open = self._config.rth_open
        rth_close = self._config.rth_close
        if local_time.replace(tzinfo=None) < rth_open.replace(tzinfo=None):
            return False
        return local_time.replace(tzinfo=None) < rth_close.replace(tzinfo=None)

    def _next_rth_open(self, ts: datetime) -> datetime:
        """Advance *ts* to the next RTH open moment in local time."""
        local = ts.astimezone(self._tz)
        local_date = local.date()

        # Move to next trading day if we're at or after the close, on a weekend, or on a holiday
        local_time = local.time()
        rth_close = self._config.rth_close
        on_or_after_close = local_time.replace(tzinfo=None) >= rth_close.replace(tzinfo=None)
        non_trading = local_date.weekday() in (5, 6) or local_date in self._holidays

        if on_or_after_close or non_trading:
            # Advance to the next calendar day and recurse
            next_day = local_date + timedelta(days=1)
            # Build the open datetime for next_day
            open_naive = datetime(
                next_day.year,
                next_day.month,
                next_day.day,
                self._config.rth_open.hour,
                self._config.rth_open.minute,
            )
            candidate = open_naive.replace(tzinfo=self._tz)
            # Convert to UTC and advance until we hit a trading day
            return self._next_rth_open(_to_utc(candidate))

        # Same day, advance to RTH open
        open_naive = datetime(
            local_date.year,
            local_date.month,
            local_date.day,
            self._config.rth_open.hour,
            self._config.rth_open.minute,
        )
        return _to_utc(open_naive.replace(tzinfo=self._tz))

    def _prev_rth_close(self, ts: datetime, interval_seconds: int) -> datetime:
        """Retreat *ts* to the last bar timestamp of the previous RTH session.

        Returns the open of the bar that holds the last instant before ``rth_close`` on the nearest prior
        trading day.
        """
        local = ts.astimezone(self._tz)
        local_date = local.date()
        local_time = local.time()
        rth_open = self._config.rth_open
        rth_close = self._config.rth_close

        before_open = local_time.replace(tzinfo=None) < rth_open.replace(tzinfo=None)
        non_trading = local_date.weekday() in (5, 6) or local_date in self._holidays

        if non_trading or before_open:
            # Find the most recent prior trading day
            target = local_date - timedelta(days=1)
            while target.weekday() in (5, 6) or target in self._holidays:
                target -= timedelta(days=1)
        else:
            # At or after close on a trading day — use same day
            target = local_date

        close_naive = datetime(
            target.year,
            target.month,
            target.day,
            rth_close.hour,
            rth_close.minute,
        )
        return _last_bar_open(_to_utc(close_naive.replace(tzinfo=self._tz)), interval_seconds)
