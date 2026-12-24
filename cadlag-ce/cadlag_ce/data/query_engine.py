# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Unified query interface across QuestDB, Parquet and PostgreSQL."""

from __future__ import annotations

import asyncio
import concurrent.futures
from contextlib import closing
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb
import polars as pl
import psycopg2
import structlog


# attribute do not also replace the exception class used in `except` clauses.
from psycopg2 import Error as PsycopgError

from cadlag_ce.core.exceptions import InvalidRequestError
from cadlag_ce.data.metrics import METRICS
from cadlag_ce.data.ohlcv_manifest import check_symbol, ohlcv_directory, read_listed, read_manifest

if TYPE_CHECKING:
    from cadlag_ce.data.ohlcv_manifest import PendingRange
    from cadlag_ce.data.questdb_writer import QuestDBWriter

log = structlog.get_logger("data")

# Allowlist: interval appears in QuestDB table name (not a bind variable)
_VALID_INTERVALS: frozenset[str] = frozenset({"M1", "M5", "M15", "M30", "H1", "H4", "D1", "W1", "MN1"})


def check_interval(interval: str) -> None:
    """Refuse an interval that is not one of the platform's bar intervals.

    An interval is the name of a directory, as a symbol is, so a read refuses any other value before a path is
    built. Raises ``InvalidRequestError`` naming the interval.
    """

    if interval not in _VALID_INTERVALS:
        raise InvalidRequestError(f"Invalid interval {interval!r}. Must be one of {sorted(_VALID_INTERVALS)}")


_PG_CONNECT_TIMEOUT_S = 5

# The last second of a day: the instant a date-only range end stands for, as for a dataset freeze and a broker ingest.
_END_OF_DAY = time(23, 59, 59)


class QueryEngine:
    """Unified query interface across QuestDB, Parquet, and PostgreSQL.

    Uses fresh ``duckdb.connect()`` per query (~1 ms) to avoid file-handle accumulation.
    OHLCV queries accept platform string intervals only; registry integer-minute
    timeframes are converted before this boundary.
    """

    def __init__(
        self,
        questdb_config: dict[str, Any],
        parquet_root: str,
        pg_pool: Any,
        *,
        hot_days: int = 90,
        questdb_writer: QuestDBWriter | None = None,
        pg_config: dict[str, Any] | None = None,
    ) -> None:
        self.questdb_config = questdb_config
        self.parquet_root = parquet_root
        self.pg_pool = pg_pool
        self._hot_days = hot_days
        self._questdb_writer = questdb_writer
        self.pg_config = pg_config

    def query_ohlcv(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        source: str = "auto",
    ) -> pl.DataFrame:
        """Query OHLCV data. Auto-routes to fastest available source.

        Raises ``InvalidRequestError`` for a symbol that is not safe as a path segment and for an interval that is
        not a platform bar interval, before any path is built or QuestDB is asked.
        """
        check_symbol(symbol)
        check_interval(interval)
        if source == "questdb":
            return self._query_questdb(symbol, interval, start_date, end_date)
        if source == "parquet":
            return self._query_parquet(symbol, interval, start_date, end_date)
        return self._auto_route(symbol, interval, start_date, end_date)

    def _auto_route(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
    ) -> pl.DataFrame:
        """Route to fastest available source based on date range.

        The parts of the range inside a pending range of the symbol and interval are read from Parquet, whatever
        the route; the rest follows the date range.
        """

        cutoff = datetime.now(UTC) - timedelta(days=self._hot_days)
        end_dt = _parse_bound(end_date, end=True)
        start_dt = _parse_bound(start_date)
        windows = self._pending_windows(symbol, interval, start_dt, end_dt)

        if end_dt <= cutoff:
            return self._query_parquet(symbol, interval, start_date, end_date)
        if start_dt > cutoff:
            try:
                hot_only = self._query_questdb(symbol, interval, start_date, end_date)
            except PsycopgError as exc:
                return self._fallback_to_parquet(
                    symbol,
                    interval,
                    start_date,
                    end_date,
                    exc,
                )
            return self._with_pending_windows(hot_only, symbol, interval, windows)

        # Cross-boundary: merge both tiers.
        # Cold rows appear first in the concat and unique() keeps the first row
        # of each timestamp, so the Parquet value wins on overlap (cold tier wins).
        cutoff_str = cutoff.isoformat()
        cold = self._query_parquet(symbol, interval, start_date, cutoff_str)
        try:
            hot = self._query_questdb(symbol, interval, cutoff_str, end_date)
        except PsycopgError as exc:
            return self._fallback_to_parquet(
                symbol,
                interval,
                start_date,
                end_date,
                exc,
            )
        merged = pl.concat([cold, hot], how="vertical_relaxed")
        merged = merged.unique(subset=["timestamp"], keep="first", maintain_order=True).sort("timestamp")
        return self._with_pending_windows(merged, symbol, interval, windows)

    def _pending_windows(
        self,
        symbol: str,
        interval: str,
        lower: datetime,
        upper: datetime,
    ) -> list[tuple[datetime, datetime]]:
        """The pending ranges of the symbol and interval, clipped to ``[lower, upper]`` and merged.

        Bounds are UTC-aware and inclusive on bar open time. A directory with no manifest has no pending range;
        a corrupt directory raises ``OhlcvManifestError``, as for any reader.
        """
        manifest = read_manifest(ohlcv_directory(Path(self.parquet_root), symbol, interval))
        if manifest is None:
            return []
        clipped = sorted(
            (max(p.replace_start, lower), min(p.replace_end, upper))
            for p in manifest.pending_ranges
            if p.replace_start <= upper and p.replace_end >= lower
        )
        windows: list[tuple[datetime, datetime]] = []
        for start, end in clipped:
            if windows and start <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], end))
            else:
                windows.append((start, end))
        return windows

    def _with_pending_windows(
        self,
        frame: pl.DataFrame,
        symbol: str,
        interval: str,
        windows: list[tuple[datetime, datetime]],
    ) -> pl.DataFrame:
        """Replace the rows of ``frame`` inside each window by Parquet's rows of that window."""
        if not windows:
            return frame
        outside = frame
        for start, end in windows:
            outside = outside.filter(~pl.col("timestamp").is_between(start, end))
        parts = [outside]
        parts.extend(
            self._query_parquet(symbol, interval, start.isoformat(), end.isoformat()) for start, end in windows
        )
        return pl.concat(parts, how="vertical_relaxed").sort("timestamp")

    def latest_timestamp(self, symbol: str, interval: str) -> datetime | None:
        """The latest bar open time that an auto-routed read of the symbol and interval sees.

        The later of QuestDB's maximum over unflagged rows outside the pending ranges and Parquet's maximum over
        the manifest-listed files, as a UTC-aware datetime; ``None`` when neither tier holds a bar. When QuestDB
        cannot be read, the result is Parquet's maximum alone.
        """

        check_symbol(symbol)
        if interval not in _VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Must be one of {_VALID_INTERVALS}")
        directory = ohlcv_directory(Path(self.parquet_root), symbol, interval)
        manifest = read_manifest(directory)
        pending = manifest.pending_ranges if manifest is not None else ()

        questdb_max: datetime | None = None
        try:
            questdb_max = self._questdb_max_timestamp(symbol, interval, pending)
        except PsycopgError as exc:
            self._record_questdb_fallback(symbol, interval, exc)

        def read(paths: list[Path]) -> datetime | None:
            with duckdb.connect() as conn:
                conn.execute("SET TimeZone = 'UTC'")
                latest = conn.execute(
                    "SELECT max(timestamp) AS latest FROM read_parquet(?)",
                    [[str(path) for path in paths]],
                ).pl()["latest"][0]
            return None if latest is None else _utc_aware(latest)

        parquet_max = read_listed(directory, read, None)
        known = [value for value in (questdb_max, parquet_max) if value is not None]
        return max(known) if known else None

    def _questdb_max_timestamp(
        self,
        symbol: str,
        interval: str,
        pending: tuple[PendingRange, ...],
    ) -> datetime | None:
        """QuestDB's latest unflagged bar of the symbol outside the pending ranges, as UTC-aware."""
        exclusions = "".join(" AND NOT (timestamp BETWEEN %s AND %s)" for _ in pending)
        params: list[Any] = [symbol]
        for p in pending:
            params.extend(
                (_utc_aware(p.replace_start).replace(tzinfo=None), _utc_aware(p.replace_end).replace(tzinfo=None))
            )
        query = f"SELECT max(timestamp) FROM ohlcv_{interval} WHERE symbol = %s AND removed = false{exclusions}"
        with closing(self._questdb_connect()) as conn, closing(conn.cursor()) as cur:
            cur.execute(query, tuple(params))
            row = cur.fetchone()
        if row is None or row[0] is None:
            return None
        return _utc_aware(row[0])

    def _fallback_to_parquet(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        exc: Exception,
    ) -> pl.DataFrame:
        """Handle QuestDB fallback with observability."""
        self._record_questdb_fallback(symbol, interval, exc)
        return self._query_parquet(symbol, interval, start_date, end_date)

    def _record_questdb_fallback(self, symbol: str, interval: str, exc: Exception) -> None:
        """Run the QuestDB health check, log the fallback warning and count the fallback."""
        health: dict[str, Any] = {"status": "unknown", "error": "health_check itself failed"}
        if self._questdb_writer is not None:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    with concurrent.futures.ThreadPoolExecutor() as pool:
                        health = pool.submit(
                            asyncio.run,
                            self._questdb_writer.health_check(),
                        ).result(timeout=5)
                else:
                    health = asyncio.run(self._questdb_writer.health_check())
            except Exception:
                pass  # keep default health dict

        log.warning(
            "queryengine.questdb_fallback",
            symbol=symbol,
            interval=interval,
            original_error=str(exc),
            questdb_status=health.get("status"),
            questdb_error=health.get("error"),
        )
        METRICS["queryengine_questdb_fallback_total"] += 1

    def _query_parquet(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
    ) -> pl.DataFrame:
        """Query Parquet via DuckDB (parameterized queries, per-query connect).

        Only the files the directory's manifest lists are read. Each timestamp is returned once. When several
        listed files hold the same timestamp, the row from the earliest file is kept: the canonical monthly
        file, then the later files in ascending sequence number.
        """

        directory = ohlcv_directory(Path(self.parquet_root), symbol, interval)
        lower, upper = _parse_bound(start_date), _parse_bound(end_date, end=True)

        def read(paths: list[Path]) -> pl.DataFrame:
            with duckdb.connect() as conn:
                # Bounds and file timestamps are compared as UTC, whatever zone the process runs in.
                conn.execute("SET TimeZone = 'UTC'")

                result = conn.execute(
                    """
                    SELECT timestamp, open, high, low, close, volume,
                           provider, data_type
                    FROM read_parquet(?, filename = true, file_row_number = true)
                    WHERE timestamp BETWEEN ? AND ?
                    QUALIFY row_number() OVER (
                        PARTITION BY timestamp
                        ORDER BY regexp_extract(filename, '([0-9]{4}-[0-9]{2})[^/]*$', 1),
                                 coalesce(try_cast(regexp_extract(filename, '\\.([0-9]+)\\.parquet$', 1) AS BIGINT), 0),
                                 file_row_number
                    ) = 1
                    ORDER BY timestamp
                    """,
                    [[str(path) for path in paths], lower, upper],
                ).pl()

            return result.with_columns(pl.col("timestamp").dt.convert_time_zone("UTC").dt.cast_time_unit("us"))


        return read_listed(directory, read, _empty_ohlcv_frame())

    def _questdb_connect(self) -> Any:
        """Open a PG wire connection to QuestDB that gives up after a few seconds."""
        return psycopg2.connect(
            host=self.questdb_config["host"],
            port=self.questdb_config["pg_port"],
            dbname="qdb",
            user=self.questdb_config.get("pg_user", "admin"),
            password=self.questdb_config.get("pg_password", "quest"),
            connect_timeout=_PG_CONNECT_TIMEOUT_S,
        )

    def _query_questdb(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
    ) -> pl.DataFrame:
        """Query QuestDB via PG wire, unflagged rows only. Interval validated against allowlist."""

        if interval not in _VALID_INTERVALS:
            raise ValueError(f"Invalid interval '{interval}'. Must be one of {_VALID_INTERVALS}")

        query = f"""
            SELECT timestamp, open, high, low, close, volume,
                   provider, data_type
            FROM ohlcv_{interval}
            WHERE symbol = %s
              AND removed = false
              AND timestamp BETWEEN %s AND %s
            ORDER BY timestamp
        """
        with closing(self._questdb_connect()) as conn:
            result = pl.read_database(
                query,
                conn,
                execute_options={"parameters": (symbol, _utc_naive(start_date), _utc_naive(end_date, end=True))},
            )

        # gives an empty result (every column dtype Null) a Datetime dtype that replace_time_zone accepts.
        return result.with_columns(pl.col("timestamp").cast(pl.Datetime("us")).dt.replace_time_zone("UTC"))

    def query_predictions(
        self,
        model_version_id: str,
        start_date: str,
        end_date: str,
        dataset_version_id: str | None = None,
        feature_set_version_id: str | None = None,
    ) -> pl.DataFrame:
        """Query persisted predictions — PostgreSQL first (warm), then Parquet (cold).

        The end is inclusive: a date-only ``end_date`` covers its whole day.
        """
        end_date = _end_bound_text(end_date)
        if self.pg_config is not None:
            try:
                with (
                    closing(psycopg2.connect(**self.pg_config)) as conn,
                    closing(conn.cursor()) as cur,
                ):
                    filters = [
                        "model_version_id = %s",
                        "timestamp BETWEEN %s AND %s",
                    ]
                    params: list[str] = [model_version_id, start_date, end_date]
                    if dataset_version_id is not None:
                        filters.append("dataset_version_id = %s")
                        params.append(dataset_version_id)
                    if feature_set_version_id is not None:
                        filters.append("feature_set_version_id = %s")
                        params.append(feature_set_version_id)
                    cur.execute(
                        f"""
                        SELECT timestamp, output_type, output, confidence
                        FROM predictions WHERE {" AND ".join(filters)}
                        ORDER BY timestamp
                        """,
                        params,
                    )
                    rows = cur.fetchall()
                if rows:
                    cols = ["timestamp", "output_type", "output", "confidence"]
                    return pl.DataFrame([dict(zip(cols, r, strict=False)) for r in rows])
            except PsycopgError as exc:
                log.warning(
                    "queryengine.predictions_pg_fallback",
                    model_version_id=model_version_id,
                    error=str(exc),
                )

        # Fall back to Parquet (cold storage, indefinite)
        if dataset_version_id and feature_set_version_id:
            path = f"{self.parquet_root}/predictions/{model_version_id}/{dataset_version_id}/{feature_set_version_id}/"
        elif dataset_version_id:
            path = f"{self.parquet_root}/predictions/{model_version_id}/{dataset_version_id}/**/"
        else:
            path = f"{self.parquet_root}/predictions/{model_version_id}/**/"
        with duckdb.connect() as conn:
            # Date-string bounds are read as UTC against UTC-aware columns, whatever zone the process runs in.
            conn.execute("SET TimeZone = 'UTC'")
            try:
                result = conn.execute(
                    """
                    SELECT * FROM read_parquet(?)
                    WHERE timestamp BETWEEN ? AND ?
                    ORDER BY timestamp
                    """,
                    [f"{path}/*.parquet", start_date, end_date],
                ).pl()
            except duckdb.IOException as exc:
                if "No files found" not in str(exc):
                    raise
                return _empty_predictions_frame()
            return result


def _last_second_of_day(value: str) -> datetime | None:
    """The last second, in UTC, of the day a date-only ``value`` names; ``None`` for any other value."""
    try:
        return datetime.combine(date.fromisoformat(value), _END_OF_DAY, tzinfo=UTC)
    except ValueError:
        return None


def _end_bound_text(value: str) -> str:
    """A range end as the text a predictions query sends: a date-only end is the last second of its day."""
    last_second = _last_second_of_day(value)
    return value if last_second is None else last_second.isoformat()


def _parse_bound(value: str, *, end: bool = False) -> datetime:
    """Read a range bound as a UTC-aware datetime.

    A date-only or naive bound is taken as UTC; an aware bound is converted to UTC. The end of a range is
    inclusive, so with ``end`` a date-only bound is the last second of that day. An unparseable bound raises
    ``ValueError``.
    """
    if end and (last_second := _last_second_of_day(value)) is not None:
        return last_second
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def check_date_range(start_date: str, end_date: str) -> None:
    """Compare the same UTC bounds the tiers use, including a date-only end."""
    try:
        start = _parse_bound(start_date)
    except (ValueError, OverflowError) as exc:
        raise InvalidRequestError("start_date must be an ISO date or datetime") from exc
    try:
        end = _parse_bound(end_date, end=True)
    except (ValueError, OverflowError) as exc:
        raise InvalidRequestError("end_date must be an ISO date or datetime") from exc
    if end < start:
        raise InvalidRequestError("end_date must be on or after start_date")


def _utc_aware(value: datetime) -> datetime:
    """A datetime as UTC-aware; a naive one (QuestDB's PG wire) is read as UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _utc_naive(value: str, *, end: bool = False) -> datetime:
    """A bound as the UTC wall-clock datetime QuestDB takes: its PG wire rejects a timestamptz parameter."""
    return _parse_bound(value, end=end).replace(tzinfo=None)


def _empty_predictions_frame() -> pl.DataFrame:
    """Return the canonical empty prediction-query result shape."""
    return pl.DataFrame(
        schema={
            "timestamp": pl.Datetime(time_zone="UTC"),
            "output_type": pl.Utf8,
            "output": pl.Object,
            "confidence": pl.Float64,
        }
    )


def _empty_ohlcv_frame() -> pl.DataFrame:
    """No bars, with the column names and types of a Parquet read (UTC-aware microsecond timestamps)."""
    return pl.DataFrame(
        schema={
            "timestamp": pl.Datetime("us", "UTC"),
            "open": pl.Float64,
            "high": pl.Float64,
            "low": pl.Float64,
            "close": pl.Float64,
            "volume": pl.Float64,
            "provider": pl.String,
            "data_type": pl.String,
        }
    )
