# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Unified ingestion router that sends rows to the hot and cold storage tiers."""

from __future__ import annotations

import asyncio
import calendar
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import polars as pl
import structlog

from cadlag_ce.core.broker_types import BrokerBar, BrokerBarQuery, ServerClock
from cadlag_ce.core.domain import DataProvider
from cadlag_ce.core.exceptions import InvalidRequestError
from cadlag_ce.data.ohlcv_locks import run_in_thread_to_completion
from cadlag_ce.data.ohlcv_manifest import as_utc, check_symbol
from cadlag_ce.data.parquet_writer import ParquetWriter, stored_columns
from cadlag_ce.data.questdb_init import SUPPORTED_INTERVALS
from cadlag_ce.data.questdb_writer import QuestDBWriter
from cadlag_ce.data.types import IngestResult

if TYPE_CHECKING:
    from collections.abc import Callable

    from cadlag_ce.core.protocols import DataGateway

log = structlog.get_logger("data")

_VALID_PROVIDERS: frozenset[str] = frozenset(DataProvider.__args__)  # type: ignore[attr-defined]

_VALUE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

_CSV_COLUMNS: frozenset[str] = frozenset({"datetime", *_VALUE_COLUMNS})

_PARQUET_COLUMNS: frozenset[str] = frozenset({"timestamp", *_VALUE_COLUMNS})


_FIXED_INTERVALS: dict[str, timedelta] = {
    "M1": timedelta(minutes=1),
    "M5": timedelta(minutes=5),
    "M15": timedelta(minutes=15),
    "M30": timedelta(minutes=30),
    "H1": timedelta(hours=1),
    "H4": timedelta(hours=4),
    "D1": timedelta(days=1),
    "W1": timedelta(days=7),
}


# The intervals a broker cuts at midnight on its own clock; the shorter ones are fixed spans on any clock.
_CLOCK_INTERVALS = frozenset({"D1", "W1", "MN1"})


def _after_one_interval(moment: datetime, interval: str) -> datetime:
    """``moment`` plus one interval, on the clock ``moment`` is read on; ``MN1`` is a calendar month."""
    span = _FIXED_INTERVALS.get(interval)
    if span is not None:
        return moment + span
    if interval == "MN1":
        year, month_index = divmod(moment.year * 12 + moment.month, 12)  # month_index is the next month, from 0
        month = month_index + 1
        day = min(moment.day, calendar.monthrange(year, month)[1])
        return moment.replace(year=year, month=month, day=day)
    raise ValueError(f"Unsupported interval {interval!r}. Must be one of: {sorted([*_FIXED_INTERVALS, 'MN1'])}")


def interval_end(opened_at: datetime, interval: str, clock: ServerClock | None = None) -> datetime:
    """The instant the bar that opens at ``opened_at`` closes.

    ``M1`` to ``D1`` span a fixed time and ``W1`` seven days; ``MN1`` runs to the same day and time of the next
    calendar month (the last day of it when that month is shorter). With the ``clock`` of a broker that cuts
    its bars on its own clock, a ``D1``, ``W1`` or ``MN1`` bar spans a calendar day, seven days or a calendar
    month of that clock's wall time, so a day with a clock change spans 23 or 25 hours. A naive ``opened_at`` is
    read as UTC. Raises ``ValueError`` for an interval that is not supported.
    """

    opened = as_utc(opened_at)
    if clock is not None and interval in _CLOCK_INTERVALS:
        return clock.utc_time(_after_one_interval(clock.wall_time(opened), interval))
    return _after_one_interval(opened, interval)


def _server_clock(data_gateway: DataGateway | None, interval: str) -> ServerClock | None:
    """The clock a broker gateway declares its bars are cut on, for an interval counted on it; else ``None``."""
    if data_gateway is None or interval not in _CLOCK_INTERVALS:
        return None
    return data_gateway.get_capabilities().server_clock


def _utc_now() -> datetime:
    return datetime.now(UTC)


_BAR_COLUMNS: dict[str, Any] = {
    "timestamp": pl.Datetime("us", "UTC"),
    "open": pl.Float64,
    "high": pl.Float64,
    "low": pl.Float64,
    "close": pl.Float64,
    "volume": pl.Float64,
}


_COMPARED_COLUMNS = ("open", "high", "low", "close", "volume")
_FILE_SOURCES = frozenset({"csv", "parquet"})
_SOURCES = frozenset({"broker", *_FILE_SOURCES})
_EXAMPLE_LIMIT = 10

# A timestamp string that carries an offset: a time of day followed by ``Z`` or a signed hour offset.
_OFFSET_SUFFIX = r"\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?\s?(?:[Zz]|[+-]\d{2}(?::?\d{2})?)$"


@dataclass(frozen=True)
class ValueComparison:
    """Offered bars at timestamps a stored frame also holds, split by whether their values match."""

    unchanged: list[datetime]
    differing: list[datetime]


def _values_match(column: str) -> pl.Expr:
    """True where an offered value equals the stored one: a null equals a null, a NaN equals a NaN, and a null
    does not equal a NaN. Neither a null nor a NaN equals a number."""
    offered, stored = pl.col(column), pl.col(f"{column}_stored")
    both_null = offered.is_null() & stored.is_null()
    both_nan = offered.is_nan().fill_null(False) & stored.is_nan().fill_null(False)
    return both_null | both_nan | (offered == stored).fill_null(False)


def compare_values(offered: pl.DataFrame, stored: pl.DataFrame) -> ValueComparison:
    """Compare offered bars with stored bars at the timestamps both frames hold.

    Both frames take the stored schema (UTC microsecond timestamps, ``Float64`` values), so timestamps compare
    as UTC instants and an integer volume compares by value. A timestamp repeated in ``offered`` is compared
    by its first row. ``open``, ``high``, ``low``, ``close`` and ``volume`` must all match for a bar to be
    unchanged; ``provider`` is not compared. Both lists are ascending.
    """

    first = offered.unique(subset="timestamp", keep="first", maintain_order=True)
    reference = stored.unique(subset="timestamp", keep="first", maintain_order=True)
    joined = first.select(["timestamp", *_COMPARED_COLUMNS]).join(
        reference.select(["timestamp", *_COMPARED_COLUMNS]), on="timestamp", how="inner", suffix="_stored"
    )
    marked = joined.with_columns(pl.all_horizontal(*(_values_match(c) for c in _COMPARED_COLUMNS)).alias("_match"))
    marked = marked.sort("timestamp")
    return ValueComparison(
        unchanged=marked.filter(pl.col("_match"))["timestamp"].to_list(),
        differing=marked.filter(~pl.col("_match"))["timestamp"].to_list(),
    )


def check_ingest_input(source: str, interval: str, file_path: str | None, symbol: str) -> None:
    """Refuse an ingest request that cannot be served, before any fetch, file read or write.

    Raises ``InvalidRequestError`` for a symbol that is not safe as a path segment, an unsupported interval,
    an unknown source, and a CSV or Parquet source without a ``file_path`` or with no file at that path.
    Source ``api`` is reserved and raises ``NotImplementedError``.
    """
    check_symbol(symbol)
    if interval not in SUPPORTED_INTERVALS:
        raise InvalidRequestError(f"Unsupported interval {interval!r}. Must be one of: {sorted(SUPPORTED_INTERVALS)}")
    if source == "api":
        raise NotImplementedError(
            "source='api' is reserved for third-party REST API providers and is not yet implemented."
        )
    if source not in _SOURCES:
        raise InvalidRequestError(f"Unknown source: {source!r}. Must be one of: {sorted(_SOURCES)}")
    if source in _FILE_SOURCES:
        if file_path is None:
            raise InvalidRequestError(f"file_path is required for source={source!r}")
        if not Path(file_path).is_file():
            raise InvalidRequestError(f"No file at file_path {file_path!r} for source={source!r}")


def _no_rows_in_range(start: datetime, end: datetime) -> InvalidRequestError:
    return InvalidRequestError(
        f"The new data has no row in the range {start.isoformat()} to {end.isoformat()}; "
        "a replace never empties a range"
    )


def check_series_provider(symbol: str, interval: str, offered: list[str], stored: str | None) -> None:
    """Refuse data whose provider is not the one the series already holds.

    ``offered`` is the distinct providers of the data and ``stored`` the series' provider (``None`` when the
    series holds no row). A series holds one provider, so data from another is refused, naming both.
    """

    if stored is None or not offered or offered == [stored]:
        return
    named = ", ".join(repr(provider) for provider in offered)
    raise InvalidRequestError(
        f"The {symbol} {interval} series holds provider {stored!r}, and the data to ingest is from {named}. "
        f"A series holds one provider: to correct its bars from a file, name {stored!r} as the request provider"
    )


def _holds_numbers(dtype: pl.DataType, parse_text: bool) -> bool:
    """Whether a column of this type can hold numbers: a number type, nothing but nulls, or text that may parse."""
    return bool(dtype.is_numeric() or dtype == pl.Null or (dtype == pl.String and parse_text))


def _not_finite(values: pl.Series, parse_text: bool) -> pl.Series:
    """Per row, whether the value is not a finite number: a null, NaN, infinity or text that does not parse.

    A column of a type that cannot hold numbers is not finite on every row.
    """
    if not _holds_numbers(values.dtype, parse_text):
        return pl.Series(values.name, [True] * len(values), dtype=pl.Boolean)
    numbers = values.cast(pl.Float64, strict=False)
    return ~numbers.is_finite().fill_null(False)


def _check_value_columns(rows: pl.DataFrame, kind: str, parse_text: bool) -> None:
    """Refuse a file whose open, high, low, close or volume holds a value that is not a finite number.

    The error names the first such row, counting data rows from 1, and its first such column. Text that
    parses as a number counts as one only where ``parse_text`` is true (a CSV cell); a column whose type is
    not numeric is refused at its first row.
    """

    first: tuple[int, str] | None = None
    for column in _VALUE_COLUMNS:
        bad = _not_finite(rows[column], parse_text).arg_true()
        if len(bad) and (first is None or bad[0] < first[0]):
            first = (int(bad[0]), column)
    if first is None:
        return
    index, column = first
    series = rows[column]
    where = f"Row {index + 1} of the {kind} file"
    if not _holds_numbers(series.dtype, parse_text):
        raise InvalidRequestError(f"{where} has {column} in a column of type {series.dtype}, which is not a number")
    if series[index] is None:
        raise InvalidRequestError(f"{where} has no {column} value")
    raise InvalidRequestError(f"{where} has {column} {series[index]!r}, which is not a finite number")


@dataclass
class _TierReport:
    """Rows each tier dropped for one ingest call (the ``IngestResult`` dedup counts)."""

    questdb_deduped: int = 0
    parquet_deduped: int = 0



# dropped counts reach ingest_ohlcv through a per-call report held in the task's context.
_TIER_REPORT: ContextVar[_TierReport | None] = ContextVar("ingest_tier_report", default=None)


_REPLACE_PROVENANCE: ContextVar[dict[str, Any] | None] = ContextVar("ingest_replace_provenance", default=None)


def take_replace_provenance() -> dict[str, Any]:
    """The provenance of the replace rows the calling task last read, cleared on return; ``{}`` when none."""
    provenance = _REPLACE_PROVENANCE.get()
    _REPLACE_PROVENANCE.set(None)
    return provenance or {}


class IngestAdapter:
    """Unified ingestion interface. Routes to source-specific adapters."""



    def __init__(self, questdb_config: dict[str, Any]) -> None:
        self._questdb = QuestDBWriter(questdb_config)
        self._parquet = ParquetWriter(questdb_config.get("parquet_root", "lakehouse"))
        self._now: Callable[[], datetime] = _utc_now

    @overload
    async def ingest_ohlcv(
        self,
        source: str,
        source_id: str,
        symbol: str,
        interval: str,
        start_date: str | None = None,
        end_date: str | None = None,
        file_path: str | None = None,
        data_gateway: DataGateway | None = None,
        provider: str | None = None,
        *,
        on_existing: Literal["keep"] = "keep",
        replace_start: None = None,
        replace_end: None = None,
    ) -> IngestResult: ...

    @overload
    async def ingest_ohlcv(
        self,
        source: str,
        source_id: str,
        symbol: str,
        interval: str,
        start_date: str | None = None,
        end_date: str | None = None,
        file_path: str | None = None,
        data_gateway: DataGateway | None = None,
        provider: str | None = None,
        *,
        on_existing: Literal["replace"],
        replace_start: datetime | None = None,
        replace_end: datetime | None = None,
    ) -> pl.DataFrame: ...

    async def ingest_ohlcv(
        self,
        source: str,
        source_id: str,
        symbol: str,
        interval: str,
        start_date: str | None = None,
        end_date: str | None = None,
        file_path: str | None = None,
        data_gateway: DataGateway | None = None,
        provider: str | None = None,
        *,
        on_existing: Literal["keep", "replace"] = "keep",
        replace_start: datetime | None = None,
        replace_end: datetime | None = None,
    ) -> IngestResult | pl.DataFrame:
        """Ingest OHLCV data from specified source.

        In ``keep`` mode (the default), provenance columns (``provider`` and ``data_type``) are stamped on
        every row before the dual-tier write. A bar at a stored timestamp is never overwritten; the result
        reports each one whose values differ from Parquet's stored bar. With file dates only rows opening
        on those UTC days are offered to the two tiers. An empty selection is refused.

        In ``replace`` mode, nothing is written: the call returns the provider-stamped rows of the inclusive
        range ``[replace_start, replace_end]``, sorted by timestamp, in the stored schema. A bound without a UTC
        offset is read as UTC. It refuses, with ``InvalidRequestError``, a range ending in an interval that has
        not closed, a file row outside the range, a repeated timestamp, and no row in the range.

        In either mode a CSV or Parquet file with a missing column, or with a value in open, high, low, close
        or volume that is not a finite number, is refused with ``InvalidRequestError`` naming its row and
        column.
        """
        if on_existing == "replace":
            return await self._replace_rows(
                source, source_id, symbol, interval, file_path, data_gateway, provider, replace_start, replace_end
            )


        #   csv — the request provider, else "csv"
        #   parquet — per-row provider column if present (must agree with a request provider), else the request provider
        check_ingest_input(source, interval, file_path, symbol)
        if source == "broker":
            data, bar_provider = await self._ingest_broker(data_gateway, symbol, interval, start_date, end_date)
            resolved_provider = provider or bar_provider
            provenance = self._broker_provenance(data_gateway, source_id)
        else:
            data, resolved_provider, provenance = self._read_file_rows(source, file_path, provider)
            if not resolved_provider:
                # Only an empty Parquet file with a provider column and no request provider: no row names one.
                raise InvalidRequestError(
                    "Parquet file has no rows, so its 'provider' column names no provider, and no provider "
                    "argument was supplied. Supply the provider explicitly."
                )

        self._validate_provider(resolved_provider)
        data, source_providers = self._stamp(data, resolved_provider)
        if source_providers:
            stored_provider = await asyncio.to_thread(self._parquet.stored_provider, symbol, interval)
            check_series_provider(symbol, interval, source_providers, stored_provider)

        if not data.is_empty():
            missing = data.with_row_index("_row", offset=1).filter(pl.col("timestamp").is_null())
            if len(missing):
                raise InvalidRequestError(f"Row {missing['_row'][0]} of the new data has no timestamp")
        offered = stored_columns(data) if not data.is_empty() else data
        if source != "broker" and start_date is not None and end_date is not None:
            # Select by UTC day after validating every row, including those outside the range.
            if not offered.is_empty():
                start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
                offered = offered.filter(pl.col("timestamp").dt.date().is_between(start, end))
            if offered.is_empty():
                raise InvalidRequestError(f"No file rows in the range {start_date} to {end_date}")
            data = offered

        comparison = ValueComparison(unchanged=[], differing=[])
        if not offered.is_empty():
            lowest = cast("datetime", offered["timestamp"].min())  # not null: refused above
            highest = cast("datetime", offered["timestamp"].max())
            stored = await asyncio.to_thread(self._parquet.read_stored_bars, symbol, interval, lowest, highest)
            comparison = compare_values(offered, stored)

        report = _TierReport()
        token = _TIER_REPORT.set(report)
        try:
            rows_questdb = await self._write_questdb(data, symbol, interval)
            rows_parquet = await run_in_thread_to_completion(self._write_parquet, data, symbol, interval)
        finally:
            _TIER_REPORT.reset(token)

        log.info(
            "ingest.completed",
            source=source,
            symbol=symbol,
            interval=interval,
            on_existing="keep",
            provider=resolved_provider,
            source_providers=source_providers,
            rows_questdb=rows_questdb,
            rows_parquet=rows_parquet,
            questdb_deduped=report.questdb_deduped,
            parquet_deduped=report.parquet_deduped,
            value_conflicts=len(comparison.differing),
        )

        return IngestResult(
            rows_ingested=len(data),
            questdb_rows=rows_questdb,
            parquet_rows=rows_parquet,
            symbol=symbol,
            interval=interval,
            provider=resolved_provider,
            source_providers=source_providers,
            data_type="ohlcv",
            questdb_deduped=report.questdb_deduped,
            parquet_deduped=report.parquet_deduped,
            on_existing="keep",
            value_conflicts=len(comparison.differing),
            value_conflict_examples=comparison.differing[:_EXAMPLE_LIMIT],
            provenance=provenance,
        )

    @staticmethod
    def _broker_provenance(data_gateway: DataGateway | None, source_id: str) -> dict[str, Any]:
        """The facts a broker ingest records: the instance, the clock and feed facts its gateway declares, UTC times."""
        provenance: dict[str, Any] = {"broker_id": source_id}
        capabilities = data_gateway.get_capabilities() if data_gateway is not None else None
        clock = getattr(capabilities, "server_clock", None)
        feed = getattr(capabilities, "feed", None)
        if clock is not None:
            provenance["server_timezone"] = clock.text
        if feed is not None:
            provenance.update(bar_anchor=feed.bar_anchor, volume_basis=feed.volume_basis, adjustment=feed.adjustment)
        provenance["timestamps"] = "utc"
        return provenance

    @staticmethod
    def _stamp(data: pl.DataFrame, resolved_provider: str) -> tuple[pl.DataFrame, list[str]]:
        """Stamp ``provider`` (unless the rows carry one) and ``data_type`` on every row.

        Returns the stamped rows and their sorted distinct providers.
        """
        stamp_cols: list[pl.Expr] = []
        if "provider" not in data.columns:
            stamp_cols.append(pl.lit(resolved_provider).alias("provider"))
        stamp_cols.append(pl.lit("ohlcv").alias("data_type"))
        data = data.with_columns(stamp_cols)
        return data, sorted({str(provider_value) for provider_value in data["provider"].unique().to_list()})

    async def _ingest_broker(
        self,
        data_gateway: DataGateway | None,
        symbol: str,
        interval: str,
        start_date: str | None,
        end_date: str | None,
    ) -> tuple[pl.DataFrame, str]:
        """Fetch OHLCV bars from broker via DataGateway Protocol.

        Only bars whose interval has closed at the current UTC time are returned; a bar still forming is
        dropped and the number dropped is logged. When every bar is still forming the frame is empty.
        """
        start_dt: datetime | None = None
        end_dt: datetime | None = None
        if start_date is not None:
            if "T" in start_date:
                parsed_start = datetime.fromisoformat(start_date)
                start_dt = parsed_start.astimezone(UTC) if parsed_start.tzinfo else parsed_start.replace(tzinfo=UTC)
            else:
                parts = start_date.split("-")
                start_dt = datetime(int(parts[0]), int(parts[1]), int(parts[2]), tzinfo=UTC)
        if end_date is not None:
            if "T" in end_date:
                parsed_end = datetime.fromisoformat(end_date)
                end_dt = parsed_end.astimezone(UTC) if parsed_end.tzinfo else parsed_end.replace(tzinfo=UTC)
            else:
                parts = end_date.split("-")
                # A date-only end covers its whole day, as the dataset freeze reads it.
                end_dt = datetime(int(parts[0]), int(parts[1]), int(parts[2]), 23, 59, 59, tzinfo=UTC)

        query = BrokerBarQuery(
            symbol=symbol,
            timeframe=interval,
            start=start_dt,
            end=end_dt,
        )

        bars, bar_provider = await self._fetch_bars(data_gateway, query)

        if not bars:
            raise InvalidRequestError(f"No bars returned from broker for {symbol}/{interval}")


        # would freeze it in both tiers, so only closed bars are stored.
        now = as_utc(self._now())
        clock = _server_clock(data_gateway, interval)
        closed = [bar for bar in bars if interval_end(bar.timestamp, interval, clock) <= now]
        if len(closed) < len(bars):
            log.info(
                "ingest.forming_bars_dropped",
                symbol=symbol,
                interval=interval,
                dropped=len(bars) - len(closed),
                now=now.isoformat(),
            )
        if not closed:
            return pl.DataFrame(schema=_BAR_COLUMNS), bar_provider

        return self._bars_frame(closed, [bar.timestamp for bar in closed]), bar_provider

    async def _fetch_bars(self, data_gateway: DataGateway | None, query: BrokerBarQuery) -> tuple[list[BrokerBar], str]:
        """Fetch bars from the broker gateway, with the provider its first bar names (``"broker"`` if none)."""
        if data_gateway is None:
            raise ValueError("data_gateway is required for source='broker'")
        bars = await data_gateway.get_bars(query)
        bar_provider = (bars[0].provider or "broker") if bars else "broker"
        return bars, bar_provider

    @staticmethod
    def _bars_frame(bars: list[BrokerBar], timestamps: list[datetime]) -> pl.DataFrame:
        """Broker bars as an OHLCV frame, with ``timestamps`` as each bar's open time."""
        return pl.DataFrame(
            {
                "timestamp": timestamps,
                "open": [bar.open for bar in bars],
                "high": [bar.high for bar in bars],
                "low": [bar.low for bar in bars],
                "close": [bar.close for bar in bars],
                "volume": [bar.volume for bar in bars],
            }
        )

    async def _replace_rows(
        self,
        source: str,
        source_id: str,
        symbol: str,
        interval: str,
        file_path: str | None,
        data_gateway: DataGateway | None,
        provider: str | None,
        replace_start: datetime | None,
        replace_end: datetime | None,
    ) -> pl.DataFrame:
        """The provider-stamped source rows of a replace range, sorted by timestamp; nothing is written.

        Every refusal is an ``InvalidRequestError`` raised before any tier is touched. The refusals of the
        rows against stored bars belong to the caller, which holds the locks.
        """

        if replace_start is None or replace_end is None:
            raise InvalidRequestError("replace_start and replace_end are required for on_existing='replace'")
        start, end = as_utc(replace_start), as_utc(replace_end)
        check_ingest_input(source, interval, file_path, symbol)

        clock = _server_clock(data_gateway, interval) if source == "broker" else None
        closes_at, now = interval_end(end, interval, clock), as_utc(self._now())
        if closes_at > now:
            raise InvalidRequestError(
                f"replace_end {end.isoformat()} falls in a {interval} bar that closes at {closes_at.isoformat()}, "
                f"after now ({now.isoformat()}); a replace range may hold closed intervals only"
            )

        if source == "broker":
            data, bar_provider = await self._replace_broker_rows(data_gateway, symbol, interval, start, end)
            resolved_provider = provider or bar_provider
            provenance = self._broker_provenance(data_gateway, source_id)
        else:
            data, resolved_provider, provenance = self._read_file_rows(source, file_path, provider)
            if data.is_empty():
                raise _no_rows_in_range(start, end)
        self._validate_provider(resolved_provider)
        data, _ = self._stamp(data, resolved_provider)
        rows = stored_columns(data)

        # A row with no timestamp lies in no range, so it is outside; it is named by its row number.
        outside = rows.with_row_index("_row", offset=1).filter(
            pl.col("timestamp").is_null() | (pl.col("timestamp") < start) | (pl.col("timestamp") > end)
        )
        if len(outside):
            first = outside.row(0, named=True)
            named = (
                f"Row {first['_row']} has no timestamp, so it is"
                if first["timestamp"] is None
                else f"Row at {first['timestamp'].isoformat()} is"
            )
            raise InvalidRequestError(f"{named} outside the replace range {start.isoformat()} to {end.isoformat()}")
        repeated = rows["timestamp"].filter(~rows["timestamp"].is_first_distinct())
        if len(repeated):
            raise InvalidRequestError(f"Timestamp {repeated[0].isoformat()} is repeated in the new data")
        if rows.is_empty():
            raise _no_rows_in_range(start, end)
        _REPLACE_PROVENANCE.set(provenance)
        return rows.sort("timestamp")

    async def _replace_broker_rows(
        self, data_gateway: DataGateway | None, symbol: str, interval: str, start: datetime, end: datetime
    ) -> tuple[pl.DataFrame, str]:
        """Fetch the broker bars of ``[start, end]``; a returned bar outside it is dropped and logged."""
        query = BrokerBarQuery(symbol=symbol, timeframe=interval, start=start, end=end)
        bars, bar_provider = await self._fetch_bars(data_gateway, query)
        opens = [as_utc(bar.timestamp) for bar in bars]
        in_range = [(bar, opened) for bar, opened in zip(bars, opens, strict=True) if start <= opened <= end]
        if len(in_range) < len(bars):
            log.info(
                "ingest.outside_range_dropped",
                symbol=symbol,
                interval=interval,
                dropped=len(bars) - len(in_range),
                replace_start=start.isoformat(),
                replace_end=end.isoformat(),
            )
        if not in_range:
            raise _no_rows_in_range(start, end)
        return self._bars_frame([bar for bar, _ in in_range], [opened for _, opened in in_range]), bar_provider

    def _read_file_rows(
        self, source: str, file_path: str | None, provider: str | None
    ) -> tuple[pl.DataFrame, str, dict[str, Any]]:
        """Read a CSV or Parquet source file; returns its rows, the provider they resolve to and their provenance."""
        assert file_path is not None  # check_ingest_input
        if source == "csv":
            rows, naive = self._ingest_csv(file_path)
            return rows, provider or "csv", {"timestamps": "naive_as_utc" if naive else "utc"}
        rows, resolved_provider, naive = self._ingest_parquet(file_path, provider)
        return rows, resolved_provider, {"timestamps": "naive_as_utc" if naive else "utc"}

    def _ingest_csv(self, file_path: str) -> tuple[pl.DataFrame, bool]:
        """Parse a CSV file with standard OHLCV headers.

        Expects columns: datetime, open, high, low, close, volume.
        Normalises ``datetime`` to UTC ``timestamp``. Returns the rows and whether any timestamp carried no
        offset and was read as UTC. Refuses a file with a missing column, or with a blank, text, NaN or infinite
        value in open, high, low, close or volume, naming the first such row and column.
        """
        # Type each column from every row: inferred from the first rows only, a text cell further down would fail
        # inside the read, before any row could be named.
        df = pl.read_csv(file_path, infer_schema_length=None)

        actual = frozenset(df.columns)
        missing = _CSV_COLUMNS - actual
        if missing:
            raise InvalidRequestError(
                f"CSV missing required columns: {sorted(missing)}. Expected columns: {sorted(_CSV_COLUMNS)}"
            )
        _check_value_columns(df, "CSV", parse_text=True)

        df = df.rename({"datetime": "timestamp"})

        naive = False
        if df["timestamp"].dtype == pl.String and not df.is_empty():
            naive = not bool(df["timestamp"].drop_nulls().str.contains(_OFFSET_SUFFIX).all())
            df = df.with_columns(pl.col("timestamp").str.to_datetime(time_zone="UTC").alias("timestamp"))
        elif df["timestamp"].dtype == pl.Datetime:
            naive = getattr(df["timestamp"].dtype, "time_zone", None) is None
            df = df.with_columns(pl.col("timestamp").dt.replace_time_zone("UTC").alias("timestamp"))

        return df.select(["timestamp", "open", "high", "low", "close", "volume"]), naive

    def _ingest_parquet(self, file_path: str, provider: str | None) -> tuple[pl.DataFrame, str, bool]:
        """Read a Parquet file for ingestion.

        If the file has a ``provider`` column, it must hold one value, and a request ``provider`` must agree
        with it. Otherwise the ``provider`` argument **must** be supplied.  If a ``data_type`` column exists,
        its values must all equal ``"ohlcv"``. Returns the rows, their provider and whether the timestamp
        column has no time zone, so that it was read as UTC. Refuses, before the provider rules, a file with a
        missing column, with a null, NaN or infinite value in open, high, low, close or volume, or with one of
        those columns of a type that is not numeric, naming the first such row and column.
        """
        df = pl.read_parquet(file_path)
        missing = _PARQUET_COLUMNS - frozenset(df.columns)
        if missing:
            raise InvalidRequestError(
                f"Parquet file missing required columns: {sorted(missing)}. "
                f"Expected columns: {sorted(_PARQUET_COLUMNS)}"
            )
        _check_value_columns(df, "Parquet", parse_text=False)
        timestamp_dtype = df.schema.get("timestamp")
        naive = isinstance(timestamp_dtype, pl.Datetime) and timestamp_dtype.time_zone is None

        if "provider" in df.columns:
            unique_providers = sorted(str(p) for p in df["provider"].unique().to_list())
            if len(unique_providers) > 1:
                named = ", ".join(repr(name) for name in unique_providers)
                raise InvalidRequestError(
                    f"Parquet file provider column holds more than one provider ({named}). A series holds one "
                    "provider, so ingest one provider's rows per file"
                )
            for p in unique_providers:
                if provider is not None and p != provider:
                    raise InvalidRequestError(
                        f"Parquet file provider column holds {p!r}, which disagrees with the request provider "
                        f"{provider!r}. Remove the request provider or correct the file."
                    )
                self._validate_provider(p)
            resolved_provider: str = str(df["provider"][0]) if df.height else provider or ""
        elif provider is not None:
            resolved_provider = provider
            df = df.with_columns(pl.lit(provider).alias("provider"))
        else:
            raise InvalidRequestError(
                "Parquet file has no 'provider' column and no provider "
                "argument was supplied.  Parquet is a file format, not an "
                "origin — supply the provider explicitly."
            )

        if df.is_empty():
            # No row to check: the caller refuses an empty source, or ingests nothing.
            return df, resolved_provider, naive

        if "data_type" in df.columns:
            unique_types = df["data_type"].unique().to_list()
            if unique_types != ["ohlcv"]:
                raise InvalidRequestError(
                    f"Parquet data_type column has unexpected values: {unique_types}. Expected ['ohlcv']."
                )

        return df, resolved_provider, naive

    async def _write_questdb(self, data: pl.DataFrame, symbol: str, interval: str) -> int:
        """Write data to QuestDB via ILP in a worker thread that a cancelled caller still waits for.

        Returns the rows written: the rows offered minus the rows the tier skipped.
        """
        offered, dropped = await run_in_thread_to_completion(self._questdb.write_ohlcv_counted, data, symbol, interval)
        report = _TIER_REPORT.get()
        if report is not None:
            report.questdb_deduped = dropped
        return offered - dropped

    def _write_parquet(self, data: pl.DataFrame, symbol: str, interval: str) -> int:
        """Write data to Hive-partitioned Parquet cold storage, skipping timestamps already stored.

        Synchronous: ``ingest_ohlcv`` runs it in a worker thread. Returns the rows written: the rows offered
        minus the rows the tier skipped.
        """
        offered, dropped = self._parquet.write_ohlcv_counted(data, symbol, interval)
        report = _TIER_REPORT.get()
        if report is not None:
            report.parquet_deduped = dropped
        return offered - dropped

    async def start_streaming(
        self,
        market_data_service: Any,
        symbols: list[str],
        intervals: list[str],
    ) -> None:
        """Subscribe to MarketDataService for continuous dual-write ingestion.

        Pro-only capability.  CE raises ``NotImplementedError``.
        """
        raise NotImplementedError("start_streaming is a Pro-only capability")

    @staticmethod
    def _validate_provider(provider: str) -> None:
        """Raise InvalidRequestError if *provider* is not a valid DataProvider literal."""
        if provider not in _VALID_PROVIDERS:
            raise InvalidRequestError(f"Unknown provider {provider!r}. Must be one of: {sorted(_VALID_PROVIDERS)}")
