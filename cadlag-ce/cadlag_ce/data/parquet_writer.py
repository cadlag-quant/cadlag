# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Parquet writer for Hive-partitioned cold storage."""

from __future__ import annotations

import os
import re
from datetime import MAXYEAR, UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import polars as pl
import structlog

from cadlag_ce.data.ohlcv_manifest import (
    MANIFEST_NAME,
    OhlcvManifest,
    OhlcvManifestError,
    PendingRange,
    as_utc,
    compactable_months,
    delete_dropped,
    delete_unlisted,
    ensure_manifest,
    month_files,
    new_file_name,
    ohlcv_directory,
    read_manifest,
    with_files,
    with_pending_range,
    without_pending_range,
    write_data_file,
    write_manifest,
)

log = structlog.get_logger("data")

_PREDICTION_STAMP = "%Y%m%dT%H%M%S"
_PREDICTION_NAME_TRIES = 3600  # only stops a runaway loop; a write normally takes one try


class ParquetWriter:
    """Write DataFrames to Hive-partitioned Parquet files."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)

    def write_ohlcv(self, data: pl.DataFrame, symbol: str, interval: str) -> int:
        """Write OHLCV to the symbol and interval's Parquet directory as new month files.

        Returns the number of rows offered. Rows whose timestamp is already stored are not written again;
        ``write_ohlcv_counted`` also reports how many were skipped.
        """
        return self.write_ohlcv_counted(data, symbol, interval)[0]

    def write_ohlcv_counted(self, data: pl.DataFrame, symbol: str, interval: str) -> tuple[int, int]:
        """Write OHLCV and return ``(rows_offered, rows_dropped)``.

        The first row stored for a symbol, interval and timestamp is kept. An incoming row whose timestamp
        is already stored, or repeats an earlier row of the same batch, is counted and skipped. Each month
        with new rows gets one new file, and one manifest swap makes every new file live; no stored file
        changes. Stored timestamps are read before any file is written, so a failed read fails the call with
        nothing written.
        """


        # stamped per-row by IngestAdapter.
        _require_ohlcv_columns(data, "write_ohlcv")
        frame = stored_columns(data)
        if frame.is_empty():
            # Nothing to write: leave a symbol and interval never written without a directory.
            return len(data), 0

        directory = ohlcv_directory(self.root, symbol, interval)
        manifest = ensure_manifest(directory)
        delete_unlisted(directory, manifest)

        pending: list[tuple[str, pl.DataFrame]] = []
        dropped = 0
        by_month = frame.with_columns(frame["timestamp"].dt.strftime("%Y-%m").alias("_month"))
        for month_key in sorted(by_month["_month"].unique().to_list()):
            group = by_month.filter(pl.col("_month") == month_key).drop("_month")
            stored = self._stored_timestamps(directory, manifest, month_key)
            fresh = group.filter(~group["timestamp"].is_in(stored.implode())) if len(stored) else group
            fresh = fresh.unique(subset="timestamp", keep="first", maintain_order=True)
            dropped += len(group) - len(fresh)
            if len(fresh):
                pending.append((month_key, fresh))

        if not pending:
            return len(data), dropped

        # Every name is taken before any file is written, so a damaged manifest fails with nothing written.
        planned: list[tuple[str, pl.DataFrame]] = []
        named = manifest
        for month_key, fresh in pending:
            name, named = new_file_name(named, month_key)
            planned.append((name, fresh))
        for name, fresh in planned:
            write_data_file(directory, name, fresh)
        write_manifest(directory, with_files(named, add=[name for name, _ in planned]))
        return len(data), dropped

    def replace_range(
        self,
        data: pl.DataFrame,
        symbol: str,
        interval: str,
        replace_start: datetime,
        replace_end: datetime,
        ingestion_ref: str,
    ) -> None:
        """Make the stored bars of ``[replace_start, replace_end]`` equal ``data``, in one manifest swap.

        Both bounds are inclusive on the bar open time; a naive bound is read as UTC. Every calendar month
        the range overlaps that has a listed file or a new row is rewritten as one new file: the month's
        listed rows outside the range (earliest file's row per timestamp) plus the new rows. A month left
        with no row has no file. One manifest swap makes every touched month live and records the range as
        QuestDB-pending under ``ingestion_ref``; the replaced files are deleted after the swap, and a failed
        delete is logged, not raised. The caller holds the ``(symbol, interval)`` lock. Raises only before
        the swap.
        """
        if not ingestion_ref:
            raise ValueError("replace_range: ingestion_ref must not be empty")
        _require_ohlcv_columns(data, "replace_range")
        pending_range = PendingRange(replace_start, replace_end, ingestion_ref)
        start, end = pending_range.replace_start, pending_range.replace_end
        if start > end:
            raise ValueError(f"replace_range: replace_start {start.isoformat()} is after replace_end {end.isoformat()}")
        frame = stored_columns(data)
        outside = frame.filter((pl.col("timestamp") < start) | (pl.col("timestamp") > end))
        if len(outside):
            first = outside["timestamp"][0]
            raise ValueError(
                f"replace_range: row at {first} is outside the range {start.isoformat()} to {end.isoformat()}"
            )

        directory = ohlcv_directory(self.root, symbol, interval)
        manifest = ensure_manifest(directory)
        delete_unlisted(directory, manifest)

        by_month = frame.with_columns(frame["timestamp"].dt.strftime("%Y-%m").alias("_month"))
        planned: list[tuple[str, pl.DataFrame]] = []
        dropped: list[str] = []
        named = manifest
        for month_key in _months_between(start, end):
            listed = month_files(manifest, month_key)
            added = by_month.filter(pl.col("_month") == month_key).drop("_month")
            if not listed and added.is_empty():
                continue
            stored = _read_month(directory, manifest, month_key)
            outside_range = stored.filter((pl.col("timestamp") < start) | (pl.col("timestamp") > end))
            content = (
                pl.concat([outside_range, added], how="vertical")
                .unique(subset="timestamp", keep="first", maintain_order=True)
                .sort("timestamp")
            )
            dropped.extend(listed)
            if content.is_empty():
                continue
            name, named = new_file_name(named, month_key)
            planned.append((name, content))

        # Every name is taken before any file is written, so a damaged manifest fails with nothing written.
        for name, content in planned:
            write_data_file(directory, name, content)

        swapped = with_pending_range(with_files(named, add=[name for name, _ in planned], drop=dropped), pending_range)
        write_manifest(directory, swapped)
        delete_dropped(directory, dropped)

    def read_stored_bars(self, symbol: str, interval: str, start: datetime, end: datetime) -> pl.DataFrame:
        """Read the stored bars with ``start <= timestamp <= end`` from the manifest-listed files.

        One row per timestamp, the earliest file's, in the eight stored columns and dtypes, ascending by
        timestamp. A naive bound is read as UTC. A directory never written, or one listing no file of those
        months, gives an empty frame of the stored schema. A corrupt directory raises ``OhlcvManifestError``,
        as every writer-side read does.
        """

        # bars compared, the bars kept as prior content and the months rewritten come from one read.
        lower, upper = as_utc(start), as_utc(end)
        directory = ohlcv_directory(self.root, symbol, interval)
        manifest = read_manifest(directory)
        empty = pl.DataFrame(schema=_STORED_SCHEMA)
        if manifest is None or lower > upper:
            return empty
        months = [_read_month(directory, manifest, month_key) for month_key in _months_between(lower, upper)]
        stored = pl.concat([empty, *months], how="vertical")
        return stored.filter((pl.col("timestamp") >= lower) & (pl.col("timestamp") <= upper)).sort("timestamp")

    def stored_provider(self, symbol: str, interval: str) -> str | None:
        """The provider of the series' first stored row, or ``None`` when the series holds no row.

        A series holds one provider, so one row decides: the first row of the first listed file that has one.
        A directory with no manifest holds none. A corrupt directory raises ``OhlcvManifestError``, as every
        writer-side read does.
        """

        directory = ohlcv_directory(self.root, symbol, interval)
        manifest = read_manifest(directory)
        if manifest is None:
            return None
        for name in manifest.files:
            path = _listed_file(directory, name)
            try:
                first = pl.read_parquet(path, columns=["provider"], n_rows=1)
            except (pl.exceptions.PolarsError, OSError) as exc:
                raise OhlcvManifestError(
                    f"{directory / MANIFEST_NAME} lists {name}, which cannot be read: {exc}"
                ) from exc
            if first.height:
                return str(first["provider"][0])
        return None

    def clear_pending_range(self, symbol: str, interval: str, ingestion_ref: str) -> None:
        """Remove the pending range recorded under ``ingestion_ref`` with one manifest swap.

        An unknown ``ingestion_ref`` does nothing, so two callers that clear the same range are idempotent.
        """
        directory = ohlcv_directory(self.root, symbol, interval)
        manifest = read_manifest(directory)
        if manifest is None or not any(p.ingestion_ref == ingestion_ref for p in manifest.pending_ranges):
            return
        write_manifest(directory, without_pending_range(manifest, ingestion_ref))

    def write_prior_content(self, stored: pl.DataFrame, symbol: str, interval: str, ingestion_ref: str) -> str:
        """Write the stored bars of a replace's range to ``ohlcv_replaced/`` and return the file's path.

        The file is named by the replace's ``ingestion_ref``, is never listed in a manifest and is never
        overwritten: it is the only source an undo has.
        """
        if not ingestion_ref or Path(ingestion_ref).name != ingestion_ref:
            raise ValueError(f"write_prior_content: {ingestion_ref!r} is not a usable file name")
        _require_ohlcv_columns(stored, "write_prior_content")
        directory = self.root / "ohlcv_replaced" / f"symbol={symbol}" / f"interval={interval}"
        name = f"{ingestion_ref}.parquet"
        if (directory / name).exists():
            raise FileExistsError(f"prior content already exists: {directory / name}")
        directory.mkdir(parents=True, exist_ok=True)
        write_data_file(directory, name, stored_columns(stored))
        return str(directory / name)

    @staticmethod
    def _stored_timestamps(directory: Path, manifest: OhlcvManifest, month_key: str) -> pl.Series:
        """Read the timestamps of one month's listed files, as UTC microseconds."""
        names = month_files(manifest, month_key)
        frames = [_read_listed_file(directory, name, timestamps_only=True) for name in names]
        if not frames:
            return pl.Series("timestamp", [], dtype=pl.Datetime("us", "UTC"))
        return pl.concat(frames)["timestamp"]

    def write_snapshot(self, data: pl.DataFrame, dataset_id: str, version_tag: str) -> str:
        """Write a frozen dataset snapshot."""
        path = self.root / "snapshots" / dataset_id / version_tag
        path.mkdir(parents=True, exist_ok=True)
        filepath = path / "data.parquet"
        data.write_parquet(filepath, compression="zstd", compression_level=3)
        return str(filepath)

    def write_predictions(
        self,
        predictions: pl.DataFrame,
        model_version_id: str,
        dataset_version_id: str,
        feature_set_version_id: str,
    ) -> int:
        """Write predictions to Parquet cold storage.

        Directory layout:
        lakehouse/predictions/{model_version_id}/{dataset_version_id}/{feature_set_version_id}/

        Uses timestamp-suffixed filenames for append-style writes:
        {YYYYMMDDTHHMMSS}.parquet per batch, in UTC. No existing file is replaced: a batch
        whose second is not after the newest file's takes a later one, so a name can be
        ahead of the clock.
        """
        path = self.root / "predictions" / model_version_id / dataset_version_id / feature_set_version_id
        path.mkdir(parents=True, exist_ok=True)
        # A temporary name of this call's own, outside the *.parquet names that readers take.
        tmp = path / f"{uuid4().hex}.tmp"
        try:
            predictions.write_parquet(tmp, compression="zstd", compression_level=3)
            _publish_prediction_file(tmp, path)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError as exc:
                log.warning("predictions.cleanup_failed", directory=str(path), file=tmp.name, error=str(exc))
        return len(predictions)

    def write_table(self, data: pl.DataFrame, path: str | Path) -> str:
        """Write a generic DataFrame to Parquet with zstd compression.

        Used by execution artifact writers (e.g. BacktestResultRepository)
        for orders, fills, and equity_curve artifacts.
        """
        filepath = Path(path)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        tmp = filepath.with_suffix(".tmp")
        data.write_parquet(tmp, compression="zstd", compression_level=3)
        os.replace(tmp, filepath)
        return str(filepath)

    def compact_ohlcv_partitions(
        self,
        symbol: str | None = None,
        interval: str | None = None,
        month: str | None = None,
    ) -> dict[str, dict[str, int]]:
        """Merge each month's listed files into one file for the matching directories.

        A month with two or more listed files is merged into a file under a fresh name that keeps, per
        timestamp, the earliest file's row. One manifest swap makes it live, and the consumed files are
        deleted after the swap. Reads return the same bars before and after. The caller holds the
        ``(symbol, interval)`` lock. A corrupt directory raises ``OhlcvManifestError``: Parquet files without
        a manifest, a manifest that cannot be parsed, a ``next_sequence`` that would reuse a listed file's
        name, or a listed file that is missing, unreadable or of the wrong schema.

        Returns a dict mapping ``{directory}/{month}`` to ``{"files_merged", "rows_before", "rows_after"}``.
        """
        results: dict[str, dict[str, int]] = {}
        ohlcv_root = self.root / "ohlcv"

        if not ohlcv_root.exists():
            return results

        for symbol_dir in sorted(ohlcv_root.iterdir()):
            if not symbol_dir.is_dir():
                continue
            if symbol is not None and symbol_dir.name != f"symbol={symbol}":
                continue

            for interval_dir in sorted(symbol_dir.iterdir()):
                if not interval_dir.is_dir():
                    continue
                if interval is not None and interval_dir.name != f"interval={interval}":
                    continue

                self._compact_directory(interval_dir, month, results)

        return results

    def _compact_directory(self, directory: Path, month_filter: str | None, results: dict[str, dict[str, int]]) -> None:
        """Compact the months of one OHLCV directory, one manifest swap per month."""
        manifest = read_manifest(directory)
        if manifest is None:
            return
        delete_unlisted(directory, manifest)

        for month_key in compactable_months(manifest, month_filter):
            names = month_files(manifest, month_key)
            frames = [_read_listed_file(directory, name) for name in names]
            rows_before = sum(len(frame) for frame in frames)
            # The files are in read order, so the first row of a timestamp is the earliest file's.
            merged = (
                pl.concat(frames, how="vertical").unique(subset="timestamp", keep="first", maintain_order=True)
            ).sort("timestamp")

            name, manifest = new_file_name(manifest, month_key)
            write_data_file(directory, name, merged)
            manifest = with_files(manifest, add=[name], drop=names)
            write_manifest(directory, manifest)
            delete_dropped(directory, names)

            results[str(directory / month_key)] = {
                "files_merged": len(names),
                "rows_before": rows_before,
                "rows_after": len(merged),
            }


_STORED_FLOAT_COLUMNS = ("open", "high", "low", "close", "volume")
_STORED_COLUMNS = ("timestamp", *_STORED_FLOAT_COLUMNS, "provider", "data_type")
_STORED_SCHEMA: list[tuple[str, pl.DataType | type[pl.DataType]]] = [
    ("timestamp", pl.Datetime("us", "UTC")),
    *((column, pl.Float64) for column in _STORED_FLOAT_COLUMNS),
    ("provider", pl.String),
    ("data_type", pl.String),
]


def _publish_prediction_file(source: Path, directory: Path) -> None:
    """Publish ``source`` under the next free second's name in ``directory``, replacing no file."""
    stamp = datetime.now(UTC)
    newest = max(filter(None, map(_prediction_stamp, directory.glob("*.parquet"))), default=None)
    if newest is not None:
        stamp = max(stamp, newest + timedelta(seconds=1))
    for _ in range(_PREDICTION_NAME_TRIES):
        try:
            # A hard link fails when the name exists, where a rename would replace the file.
            os.link(source, directory / f"{stamp:{_PREDICTION_STAMP}}.parquet")
            return
        except FileExistsError:
            stamp += timedelta(seconds=1)
    raise FileExistsError(f"no free prediction file name in {directory} after {_PREDICTION_NAME_TRIES} tries")


def _prediction_stamp(path: Path) -> datetime | None:
    """The second a prediction file is named for, or ``None`` for a name the probe does not follow."""
    # strptime alone would also take short fields and a lowercase t.
    if not re.fullmatch(r"[0-9]{8}T[0-9]{6}", path.stem):
        return None
    try:
        stamp = datetime.strptime(path.stem, _PREDICTION_STAMP).replace(tzinfo=UTC)
    except ValueError:
        return None
    # The probe counts forward from a stamp, and the last year a date can hold leaves it no room.
    return stamp if stamp.year < MAXYEAR else None


def _require_ohlcv_columns(data: pl.DataFrame, caller: str) -> None:
    missing = {"provider", "data_type"} - set(data.columns)
    if missing:
        raise ValueError(f"{caller}: missing provenance columns {missing}")
    absent = [column for column in _STORED_COLUMNS if column not in data.columns]
    if absent:
        raise ValueError(f"{caller}: missing columns {absent}")


def stored_columns(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the eight stored OHLCV columns in the stored dtypes: UTC microsecond timestamps, float values."""
    return frame.select(
        _utc_us(frame["timestamp"]).alias("timestamp"),
        *(pl.col(column).cast(pl.Float64) for column in _STORED_FLOAT_COLUMNS),
        pl.col("provider").cast(pl.String),
        pl.col("data_type").cast(pl.String),
    )


def _read_month(directory: Path, manifest: OhlcvManifest, month_key: str) -> pl.DataFrame:
    """One month's listed files as the stored columns, one row per timestamp, the earliest file's.

    The files are read in read order, so the first row of a timestamp is the earliest file's. A month with
    no listed file gives an empty frame of the stored schema.
    """
    frames = [_read_listed_file(directory, name) for name in month_files(manifest, month_key)]
    if not frames:
        return pl.DataFrame(schema=_STORED_SCHEMA)
    return pl.concat(frames, how="vertical").unique(subset="timestamp", keep="first", maintain_order=True)


def _months_between(start: datetime, end: datetime) -> list[str]:
    """Every ``YYYY-MM`` UTC calendar month from ``start``'s through ``end``'s."""
    months: list[str] = []
    year, month = start.year, start.month
    while (year, month) <= (end.year, end.month):
        months.append(f"{year:04d}-{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def _read_listed_file(directory: Path, name: str, *, timestamps_only: bool = False) -> pl.DataFrame:
    """Read a listed file as the stored columns in the stored dtypes, or as its UTC timestamps alone.

    A listed file that is missing, holds no readable Parquet or has the wrong schema is corruption of its
    directory, raised as ``OhlcvManifestError``.
    """
    path = _listed_file(directory, name)
    expected = _STORED_SCHEMA[:1] if timestamps_only else _STORED_SCHEMA
    try:
        frame = pl.read_parquet(path, columns=["timestamp"] if timestamps_only else None)
        result = (
            frame.select(_utc_us(frame["timestamp"]).alias("timestamp")) if timestamps_only else stored_columns(frame)
        )
    except (pl.exceptions.PolarsError, OSError) as exc:
        raise OhlcvManifestError(f"{directory / MANIFEST_NAME} lists {name}, which cannot be read: {exc}") from exc
    if list(result.schema.items()) != expected:
        raise OhlcvManifestError(
            f"{directory / MANIFEST_NAME} lists {name}, which cannot be read: its columns are "
            f"{dict(result.schema)}, not the stored {dict(expected)}"
        )
    return result


def _listed_file(directory: Path, name: str) -> Path:
    """The path of a listed file; a listed file that is missing is corruption under the writer's lock."""
    path = directory / name
    if not path.is_file():
        raise OhlcvManifestError(f"{directory / MANIFEST_NAME} lists {name}, which is missing")
    return path


def _utc_us(timestamps: pl.Series) -> pl.Series:
    """Normalise a timestamp series to UTC microseconds so stored and incoming values compare equal."""
    if timestamps.dtype == pl.Datetime and getattr(timestamps.dtype, "time_zone", None) is None:
        timestamps = timestamps.dt.replace_time_zone("UTC")
    return timestamps.dt.convert_time_zone("UTC").cast(pl.Datetime("us", "UTC"))
