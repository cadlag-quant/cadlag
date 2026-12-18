# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Manual data-retention and housekeeping commands for Cadlag CE."""



from __future__ import annotations

import argparse
import asyncio
import re
import shutil
import stat
import sys
from contextlib import closing, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, cast

import asyncpg
import psycopg2
import structlog

from cadlag_ce.cli.instance import DATA_EPOCH_MARKER
from cadlag_ce.core.config import Settings
from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.data.lakehouse_catalog import LakehouseCatalog
from cadlag_ce.data.ohlcv_locks import hold_ohlcv_locks
from cadlag_ce.data.ohlcv_manifest import (
    OhlcvManifestError,
    compactable_months,
    ohlcv_directory,
    read_manifest,
)
from cadlag_ce.data.parquet_writer import ParquetWriter
from cadlag_ce.registry.audit import AuditLog

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

logger = structlog.get_logger(__name__)

EntityType = Literal["models", "strategies", "datasets", "features", "labels", "pipelines", "sessions", "predictions"]

ENTITY_TYPES: Final[tuple[EntityType, ...]] = (
    "models",
    "strategies",
    "datasets",
    "features",
    "labels",
    "pipelines",
    "sessions",
    "predictions",
)
_PURGE_ORDER: Final[tuple[EntityType, ...]] = (
    "predictions",
    "pipelines",
    "sessions",
    "strategies",
    "labels",
    "features",
    "datasets",
    "models",
)
_RESYNC_RESULTS: Final[tuple[str, ...]] = ("resynced", "failed", "busy", "listed")

_ENTITY_FOLDERS: Final[tuple[str, ...]] = ("snapshots", "features", "labels", "predictions", "models", "execution")
_KEPT_ENTRIES: Final[tuple[str, ...]] = ("ohlcv", "ohlcv_replaced", DATA_EPOCH_MARKER)
QUESTDB_TABLES: Final[tuple[str, ...]] = (
    "ohlcv_M1",
    "ohlcv_M5",
    "ohlcv_M15",
    "ohlcv_M30",
    "ohlcv_H1",
    "ohlcv_H4",
    "ohlcv_D1",
    "ohlcv_W1",
    "ohlcv_MN1",
    "equity_curve",
)


@dataclass
class PurgeReport:
    """Candidate and outcome counts for a registry purge."""

    candidates: dict[str, int] = field(default_factory=dict)
    deleted: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    storage_paths: list[str] = field(default_factory=list)
    freed_bytes: int = 0

    @property
    def candidate_total(self) -> int:
        return sum(self.candidates.values())

    @property
    def deleted_total(self) -> int:
        return sum(self.deleted.values())


@dataclass
class QuestdbPurgeReport:
    """Outcome of ``purge-questdb``: rows per table, and the tables skipped because their lock stayed busy."""

    counts: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)


class QuestdbPurgeRefused(ValueError):  # noqa: N818
    """The requested age is below ``retention.questdb_hot_days``, so no partition may be dropped."""


class QuestdbPurgeLocksUnavailable(RuntimeError):  # noqa: N818
    """PostgreSQL could not be reached for the OHLCV locks, so no partition may be dropped."""


@dataclass
class CompactReport:
    """Outcome of ``compact-ohlcv``: months compacted, dry-run candidates and skipped directories."""

    compacted: dict[str, dict[str, int]] = field(default_factory=dict)
    candidates: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)


@dataclass
class ReplacedPurgeReport:
    """Outcome of ``purge-replaced``: files removed (in a dry run, to be removed), skipped and failed."""

    removed: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    failed: dict[str, str] = field(default_factory=dict)
    freed_bytes: int = 0


def register_maintenance_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the CE maintenance command tree on the SDK root parser."""
    maintenance = subparsers.add_parser("maintenance", help="Run manual data-retention and housekeeping tasks.")
    commands = maintenance.add_subparsers(dest="maintenance_command", metavar="<command>")

    questdb = commands.add_parser(
        "purge-questdb",
        help="Delete expired rows from QuestDB WAL tables. Refuses an age below retention.questdb_hot_days.",
    )
    _add_older_than(questdb)
    questdb.add_argument("--dry-run", action="store_true", help="Report rows without deleting them.")
    questdb.set_defaults(_cadlag_handler=_cmd_purge_questdb)

    registry = commands.add_parser("purge-registry", help="Hard-delete expired terminal registry entities.")
    _add_older_than(registry)
    registry.add_argument(
        "--entity-type",
        choices=("all", *ENTITY_TYPES),
        default="all",
        help="Limit the purge to one entity family (default: all).",
    )
    registry.add_argument("--dry-run", action="store_true", help="Report candidates without deleting them.")
    registry.add_argument("--yes", action="store_true", help="Skip the irreversible-action confirmation.")
    registry.set_defaults(_cadlag_handler=_cmd_purge_registry)

    predictions = commands.add_parser("purge-predictions", help="Delete expired PostgreSQL prediction-cache rows.")
    _add_older_than(predictions)
    predictions.add_argument("--dry-run", action="store_true", help="Report rows without deleting them.")
    predictions.add_argument("--yes", action="store_true", help="Skip the irreversible-action confirmation.")
    predictions.set_defaults(_cadlag_handler=_cmd_purge_predictions)

    compact = commands.add_parser("compact-ohlcv", help="Merge each month's OHLCV Parquet files into one file.")
    compact.add_argument("--symbol", default=None, metavar="S", help="Compact only this symbol.")
    compact.add_argument("--interval", default=None, metavar="I", help="Compact only this interval.")
    compact.add_argument("--month", type=_month, default=None, metavar="YYYY-MM", help="Compact only this month.")
    compact.add_argument(
        "--dry-run", action="store_true", help="Print the months that would be compacted without writing."
    )
    compact.set_defaults(_cadlag_handler=_cmd_compact_ohlcv)

    replaced = commands.add_parser(
        "purge-replaced", help="Delete the prior-content files of OHLCV replaces older than DAYS."
    )
    replaced.add_argument(
        "--older-than",
        type=_positive_days,
        required=True,
        metavar="DAYS",
        help="Remove files whose ingestion is older than DAYS days.",
    )
    replaced.add_argument("--dry-run", action="store_true", help="Report files without deleting them.")
    replaced.add_argument("--yes", action="store_true", help="Skip the irreversible-action confirmation.")
    replaced.set_defaults(_cadlag_handler=_cmd_purge_replaced)

    resync = commands.add_parser("resync-questdb", help="Bring QuestDB into step with Parquet for pending ranges.")
    resync.add_argument("--symbol", default=None, metavar="S", help="Resync only this symbol.")
    resync.add_argument("--interval", default=None, metavar="I", help="Resync only this interval.")
    resync.add_argument("--dry-run", action="store_true", help="List the pending ranges without writing.")
    resync.set_defaults(_cadlag_handler=_cmd_resync_questdb)


def _add_older_than(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--older-than", type=_positive_days, default=None, metavar="DAYS", help="Retention threshold.")


def _positive_days(value: str) -> int:
    days = int(value)
    if days <= 0:
        raise argparse.ArgumentTypeError("DAYS must be a positive integer")
    return days


_MONTH_PATTERN: Final = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _month(value: str) -> str:
    if _MONTH_PATTERN.match(value) is None:
        raise argparse.ArgumentTypeError("MONTH must have the form YYYY-MM")
    return value


def _cutoff(days: int) -> datetime:
    return datetime.now(UTC) - timedelta(days=days)


def _asyncpg_url(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


async def _open_pool(settings: Settings) -> asyncpg.Pool:
    return await asyncpg.create_pool(
        _asyncpg_url(settings.postgres.url),
        min_size=1,
        max_size=settings.postgres.pool_size,
    )


def _cmd_purge_questdb(args: argparse.Namespace) -> int:
    settings = Settings()
    days = cast("int | None", args.older_than) or settings.retention.questdb_hot_days
    dry_run = cast("bool", args.dry_run)
    try:
        report = asyncio.run(run_purge_questdb(settings, days, dry_run=dry_run))
    except QuestdbPurgeRefused as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except QuestdbPurgeLocksUnavailable as exc:
        print(f"error: cannot take the OHLCV locks: {exc}", file=sys.stderr)
        return 1
    prefix = "[DRY RUN] " if dry_run else ""
    for table, count in report.counts.items():
        print(f"{prefix}{table}: {count} expired row(s)")
    for table, reason in report.skipped.items():
        print(f"{prefix}skipped {table}: {reason}")
    print(f"{prefix}QuestDB purge complete: {sum(report.counts.values())} row(s), threshold {days} day(s).")
    return 1 if report.skipped else 0


def _cmd_purge_replaced(args: argparse.Namespace) -> int:
    settings = Settings()
    dry_run = cast("bool", args.dry_run)
    report = asyncio.run(
        run_purge_replaced(
            settings,
            _cutoff(cast("int", args.older_than)),
            dry_run=dry_run,
            assume_yes=cast("bool", args.yes),
        )
    )
    prefix = "[DRY RUN] " if dry_run else ""
    verb = "would remove" if dry_run else "removed"
    for path in report.removed:
        print(f"{prefix}{verb} {path}")
    for path, reason in report.skipped.items():
        print(f"{prefix}skipped {path}: {reason}")
    for path, reason in report.failed.items():
        print(f"{prefix}failed {path}: {reason}")
    print(
        f"{prefix}Prior-content purge complete: {len(report.removed)} file(s) {'to remove' if dry_run else 'removed'}, "
        f"{len(report.skipped)} skipped, {len(report.failed)} failed, {report.freed_bytes} byte(s) freed."
    )
    return 1 if report.failed else 0


def _cmd_resync_questdb(args: argparse.Namespace) -> int:
    settings = Settings()
    dry_run = cast("bool", args.dry_run)
    results = asyncio.run(
        run_resync_questdb(
            settings,
            symbol=cast("str | None", args.symbol),
            interval=cast("str | None", args.interval),
            dry_run=dry_run,
        )
    )
    prefix = "[DRY RUN] " if dry_run else ""
    for item in results:
        if item["replace_start"] is None:
            print(f"{prefix}{item['symbol']} {item['interval']} (manifest unreadable): {item['result']}")
        else:
            span = f"{item['replace_start'].isoformat()}..{item['replace_end'].isoformat()}"
            print(f"{prefix}{item['symbol']} {item['interval']} {span} {item['ingestion_ref']}: {item['result']}")
    tally = {name: sum(1 for item in results if item["result"] == name) for name in _RESYNC_RESULTS}
    summary = ", ".join(f"{count} {name}" for name, count in tally.items())
    print(f"{prefix}QuestDB resync complete: {summary}.")
    return 1 if tally["failed"] or tally["busy"] else 0


def _cmd_purge_registry(args: argparse.Namespace) -> int:
    settings = Settings()
    days = cast("int | None", args.older_than) or settings.retention.registry_retention_days
    prediction_days = cast("int | None", args.older_than)
    if prediction_days is None:
        prediction_days = settings.retention.prediction_cache_days
    report = asyncio.run(
        run_registry_purge(
            settings,
            _cutoff(days),
            entity_type=cast("str", args.entity_type),
            prediction_cutoff=_cutoff(prediction_days) if prediction_days is not None else None,
            dry_run=cast("bool", args.dry_run),
            assume_yes=cast("bool", args.yes),
        )
    )
    _print_registry_report(report, dry_run=cast("bool", args.dry_run))
    return 0


def _cmd_purge_predictions(args: argparse.Namespace) -> int:
    settings = Settings()
    days = cast("int | None", args.older_than)
    if days is None:
        days = settings.retention.prediction_cache_days
    if days is None:
        print("Prediction retention is disabled (retention.prediction_cache_days is null).")
        return 0
    report = asyncio.run(
        run_registry_purge(
            settings,
            _cutoff(days),
            entity_type="predictions",
            prediction_cutoff=_cutoff(days),
            dry_run=cast("bool", args.dry_run),
            assume_yes=cast("bool", args.yes),
        )
    )
    _print_registry_report(report, dry_run=cast("bool", args.dry_run))
    return 0


def _cmd_compact_ohlcv(args: argparse.Namespace) -> int:
    settings = Settings()
    dry_run = cast("bool", args.dry_run)
    report = asyncio.run(
        run_compact_ohlcv(
            settings,
            symbol=cast("str | None", args.symbol),
            interval=cast("str | None", args.interval),
            month=cast("str | None", args.month),
            dry_run=dry_run,
        )
    )
    prefix = "[DRY RUN] " if dry_run else ""
    for key, count in report.candidates.items():
        print(f"{prefix}{key}: {count} listed file(s) would be merged")
    for key, info in report.compacted.items():
        print(f"{key}: merged {info['files_merged']} file(s), {info['rows_before']} -> {info['rows_after']} row(s)")
    for key, reason in report.skipped.items():
        print(f"{prefix}skipped {key}: {reason}")
    months = len(report.candidates) if dry_run else len(report.compacted)
    verb = "to compact" if dry_run else "compacted"
    print(f"{prefix}OHLCV compaction complete: {months} month(s) {verb}, {len(report.skipped)} directory(ies) skipped.")
    return 1 if report.skipped else 0


async def run_compact_ohlcv(
    settings: Settings,
    *,
    symbol: str | None,
    interval: str | None,
    month: str | None,
    dry_run: bool,
) -> CompactReport:
    """Compact the selected OHLCV directories, each under its ``(symbol, interval)`` lock.

    A directory whose lock stays busy past ``ohlcv.lock_wait_seconds``, or that is corrupt (Parquet files
    without a manifest, a manifest that cannot be parsed, a ``next_sequence`` that would reuse a listed
    file's name, or a listed file that is missing, unreadable or of the wrong schema), is reported as skipped
    and the next directory runs. A dry run reads the manifests, takes no lock and opens no database
    connection.
    """
    root = settings.storage.parquet_root
    catalog = LakehouseCatalog(root)
    writer = ParquetWriter(root)
    targets = [
        (name, interval_name)
        for name in sorted(catalog.list_symbols())
        if symbol is None or name == symbol
        for interval_name in sorted(catalog.list_intervals(name))
        if interval is None or interval_name == interval
    ]
    report = CompactReport()

    if dry_run:
        for name, interval_name in targets:
            directory = ohlcv_directory(Path(root), name, interval_name)
            try:
                manifest = read_manifest(directory)
            except OhlcvManifestError as exc:
                report.skipped[str(directory)] = str(exc)
                continue
            if manifest is not None:
                for month_key, count in compactable_months(manifest, month).items():
                    report.candidates[str(directory / month_key)] = count
        return report

    if not targets:
        return report
    conn = await asyncpg.connect(_asyncpg_url(settings.postgres.url))
    try:
        for name, interval_name in targets:
            directory = ohlcv_directory(Path(root), name, interval_name)
            try:
                async with hold_ohlcv_locks(
                    conn,
                    "compact-ohlcv",
                    interval_name,
                    name,
                    wait_seconds=settings.ohlcv.lock_wait_seconds,
                ):
                    # Called on the event-loop thread, and not through a worker thread: a thread cannot be stopped, so an
                    # interrupt would free the lock while it still wrote. The command runs nothing else at the same
                    # time, and an interrupt waits for the writer or stops it before the lock is released.
                    result = writer.compact_ohlcv_partitions(name, interval_name, month)
            except (ConflictError, OhlcvManifestError) as exc:
                report.skipped[str(directory)] = str(exc)
                continue
            report.compacted.update(result)
    finally:
        await conn.close()
    return report


async def run_purge_replaced(
    settings: Settings,
    cutoff: datetime,
    *,
    dry_run: bool,
    assume_yes: bool,
) -> ReplacedPurgeReport:
    """Remove the prior-content files of replaces whose ingestion is older than ``cutoff``.

    A file's ingestion is the ``dataset_ingestions`` row named by the file's stem. Its age is ``completed_at``
    for a COMPLETED row and ``created_at`` for a FAILED one. A file with no row, with a PENDING row, or with a
    COMPLETED row that has no ``completed_at`` is skipped and reported, as is a file whose resolved path lies
    outside the ``ohlcv_replaced/`` tree. Each removal writes a ``HARD_DELETED`` audit event in the same
    transaction as the unlink; a failed unlink keeps the file and its event is rolled back. A commit that fails
    after the unlink leaves the file removed with no event: it is logged and reported in ``failed``. A dry run
    deletes nothing and writes no event. No OHLCV lock is taken and no bar is read or written.
    """
    report = ReplacedPurgeReport()
    tree = Path(settings.storage.parquet_root) / "ohlcv_replaced"
    tree_root = tree.resolve()
    files: list[Path] = []
    for path in sorted(tree.glob("symbol=*/interval=*/*.parquet")):
        if not path.is_file():
            continue
        resolved = path.resolve()
        if resolved == tree_root or not resolved.is_relative_to(tree_root):
            logger.warning(
                "maintenance.file_cleanup_skipped", path=str(resolved), reason="outside the ohlcv_replaced/ tree"
            )
            report.skipped[str(path)] = "outside the ohlcv_replaced/ tree"
            continue
        files.append(path)
    if not files:
        return report

    pool = await _open_pool(settings)
    try:
        rows = await pool.fetch(
            "SELECT id, ingestion_ref, status, created_at, completed_at "
            "FROM dataset_ingestions WHERE ingestion_ref = ANY($1)",
            [path.stem for path in files],
        )
        by_ref = {str(row["ingestion_ref"]): row for row in rows}
        eligible: list[tuple[Path, str]] = []
        for path in files:
            row = by_ref.get(path.stem)
            if row is None:
                report.skipped[str(path)] = "no ingestion row"
                continue
            if row["status"] == "PENDING":
                report.skipped[str(path)] = "ingestion is PENDING"
                continue
            age = row["completed_at"] if row["status"] == "COMPLETED" else row["created_at"]
            if age is None:
                report.skipped[str(path)] = "COMPLETED ingestion has no completed_at"
                continue
            if age < cutoff:
                eligible.append((path, str(row["id"])))
        if dry_run:
            report.removed = [str(path) for path, _ in eligible]
            report.freed_bytes = sum(path.stat().st_size for path, _ in eligible)
            return report
        if not eligible:
            return report
        if not assume_yes and input("Proceed with purge? This is IRREVERSIBLE. [y/N] ").strip().lower() not in {
            "y",
            "yes",
        }:
            print("Purge cancelled.")
            return report
        for path, ingestion_id in eligible:
            await _purge_replaced_file(pool, path, ingestion_id, report)
    finally:
        await pool.close()
    return report


async def _purge_replaced_file(pool: asyncpg.Pool, path: Path, ingestion_id: str, report: ReplacedPurgeReport) -> None:
    """Remove one prior-content file with its ``HARD_DELETED`` event in one transaction."""
    async with pool.acquire() as conn:
        transaction = conn.transaction()
        await transaction.start()
        try:
            await AuditLog._insert_event(
                conn,
                entity_type="dataset_ingestion",
                entity_id=ingestion_id,
                action="HARD_DELETED",
                actor="maintenance-cli",
                old_value={"prior_content_uri": str(path)},
            )
            size = path.stat().st_size
            path.unlink()
        except (OSError, asyncpg.PostgresError) as exc:
            # The event is rolled back and the file stays: nothing is half-recorded.
            await transaction.rollback()
            report.failed[str(path)] = str(exc)
            return
        try:
            await transaction.commit()
        except Exception as exc:
            logger.error(
                "maintenance.replaced_purge_unaudited", path=str(path), ingestion_id=ingestion_id, error=str(exc)
            )
            report.failed[str(path)] = "removed, but its HARD_DELETED event was not committed"
            # Leave the connection clean for the pool; the file is already gone and the event is not stored.
            with suppress(Exception):
                await transaction.rollback()
            return
    report.removed.append(str(path))
    report.freed_bytes += size


async def run_registry_purge(
    settings: Settings,
    cutoff: datetime,
    *,
    entity_type: str,
    prediction_cutoff: datetime | None,
    dry_run: bool,
    assume_yes: bool,
) -> PurgeReport:
    """Scan and optionally execute a guarded registry purge."""
    selected = _selected_types(entity_type)
    pool = await _open_pool(settings)
    try:
        report = await scan_registry(pool, cutoff, selected, prediction_cutoff)
        if dry_run or report.candidate_total == 0:
            return report
        if not assume_yes and input("Proceed with purge? This is IRREVERSIBLE. [y/N] ").strip().lower() not in {
            "y",
            "yes",
        }:
            print("Purge cancelled.")
            return report
        await execute_registry_purge(pool, cutoff, selected, prediction_cutoff, report)
    finally:
        await pool.close()
    report.freed_bytes = cleanup_storage_paths(report.storage_paths, settings)
    return report


def _selected_types(entity_type: str) -> tuple[EntityType, ...]:
    if entity_type == "all":
        return _PURGE_ORDER
    if entity_type not in ENTITY_TYPES:
        raise ValueError(f"Unknown registry entity type: {entity_type}")
    return (entity_type,)


async def scan_registry(
    pool: asyncpg.Pool,
    cutoff: datetime,
    selected: Sequence[EntityType],
    prediction_cutoff: datetime | None,
) -> PurgeReport:
    """Count terminal rows before mutation; detailed guards run at delete time."""
    report = PurgeReport()
    async with pool.acquire() as conn:
        for entity in selected:
            if entity == "predictions" and prediction_cutoff is None:
                report.candidates[entity] = 0
                continue
            query, query_cutoff = _scan_query(entity, cutoff, prediction_cutoff)
            report.candidates[entity] = int(await conn.fetchval(query, query_cutoff))
    return report


def _scan_query(entity: EntityType, cutoff: datetime, prediction_cutoff: datetime | None) -> tuple[str, datetime]:
    queries: dict[EntityType, str] = {
        "models": "SELECT count(*) FROM model_artifacts WHERE status = 'RETIRED' AND updated_at < $1",
        "strategies": "SELECT count(*) FROM strategy_versions WHERE status = 'RETIRED' AND updated_at < $1",
        "datasets": "SELECT count(*) FROM dataset_versions WHERE status = 'ARCHIVED' AND frozen_at < $1",
        "features": (
            "SELECT count(*) FROM feature_set_versions WHERE status = 'ARCHIVED' "
            "AND COALESCE(materialized_at, created_at) < $1"
        ),
        "labels": (
            "SELECT count(*) FROM label_set_versions WHERE status = 'ARCHIVED' "
            "AND COALESCE(materialized_at, created_at) < $1"
        ),
        "pipelines": (
            "SELECT count(*) FROM pipeline_runs WHERE status IN ('COMPLETED','FAILED','CANCELLED') "
            "AND COALESCE(completed_at, created_at) < $1"
        ),
        "sessions": (
            "SELECT (SELECT count(*) FROM live_sessions WHERE status IN ('STOPPED','ERROR') "
            "AND COALESCE(stopped_at, created_at) < $1) + "
            "(SELECT count(*) FROM live_deployments WHERE status = 'STOPPED' "
            "AND COALESCE(stopped_at, updated_at, created_at) < $1)"
        ),
        "predictions": "SELECT count(*) FROM predictions WHERE created_at < $1",
    }
    return queries[entity], prediction_cutoff if entity == "predictions" and prediction_cutoff is not None else cutoff


async def execute_registry_purge(
    pool: asyncpg.Pool,
    cutoff: datetime,
    selected: Sequence[EntityType],
    prediction_cutoff: datetime | None,
    report: PurgeReport,
) -> None:
    """Delete selected candidates in a single outer transaction."""
    async with pool.acquire() as conn, conn.transaction():
        for entity in selected:
            deleted, skipped, paths = await _purge_entity(conn, entity, cutoff, prediction_cutoff)
            report.deleted[entity] = deleted
            report.skipped[entity] = skipped
            report.storage_paths.extend(paths)


async def _purge_entity(
    conn: asyncpg.Connection,
    entity: EntityType,
    cutoff: datetime,
    prediction_cutoff: datetime | None,
) -> tuple[int, int, list[str]]:
    if entity == "predictions":
        if prediction_cutoff is None:
            return 0, 0, []
        ids = await conn.fetch("DELETE FROM predictions WHERE created_at < $1 RETURNING id", prediction_cutoff)
        await _audit_rows(conn, "predictions", ids)
        return len(ids), 0, []
    if entity == "pipelines":
        return await _purge_pipelines(conn, cutoff)
    if entity == "sessions":
        return await _purge_sessions(conn, cutoff)
    return await _purge_registry_roots(conn, entity, cutoff)


async def _purge_pipelines(
    conn: asyncpg.Connection,
    cutoff: datetime,
    *,
    reference_column: str | None = None,
    reference_id: Any = None,
) -> tuple[int, int, list[str]]:
    where = "status IN ('COMPLETED','FAILED','CANCELLED') AND COALESCE(completed_at, created_at) < $1"
    params: list[Any] = [cutoff]
    if reference_column is not None:
        if reference_column not in {
            "model_version_id",
            "strategy_version_id",
            "dataset_version_id",
            "feature_set_version_id",
        }:
            raise ValueError("Invalid pipeline reference column")
        where += f" AND {reference_column} = $2"
        params.append(reference_id)
    rows = await conn.fetch(f"SELECT id FROM pipeline_runs WHERE {where}", *params)
    ids = [row["id"] for row in rows]
    if not ids:
        return 0, 0, []
    await conn.execute(
        "UPDATE pipeline_runs SET parent_run_id = NULL WHERE id = ANY($1::uuid[]) AND parent_run_id = ANY($1::uuid[])",
        ids,
    )
    deleted = await conn.fetch(
        "DELETE FROM pipeline_runs p WHERE p.id = ANY($1::uuid[]) "
        "AND NOT EXISTS (SELECT 1 FROM pipeline_runs child WHERE child.parent_run_id = p.id) RETURNING p.id",
        ids,
    )
    await _audit_rows(conn, "pipeline_runs", deleted)
    return len(deleted), len(ids) - len(deleted), []


async def _purge_sessions(
    conn: asyncpg.Connection,
    cutoff: datetime,
    *,
    strategy_id: Any = None,
) -> tuple[int, int, list[str]]:
    params: list[Any] = [cutoff]
    strategy_filter = ""
    if strategy_id is not None:
        strategy_filter = " AND strategy_version_id = $2"
        params.append(strategy_id)
    rows = await conn.fetch(
        "SELECT id FROM live_sessions WHERE status IN ('STOPPED','ERROR') "
        f"AND COALESCE(stopped_at, created_at) < $1{strategy_filter} "
        "AND NOT EXISTS (SELECT 1 FROM validation_reports v WHERE v.session_id = live_sessions.id AND v.created_at >= $1)",
        *params,
    )
    session_ids = [row["id"] for row in rows]
    if session_ids:
        await conn.execute("DELETE FROM validation_reports WHERE session_id = ANY($1::uuid[])", session_ids)
        await conn.execute(
            "DELETE FROM fills WHERE order_id IN (SELECT id FROM orders WHERE session_id = ANY($1::uuid[]))",
            session_ids,
        )
        await conn.execute("DELETE FROM orders WHERE session_id = ANY($1::uuid[])", session_ids)
        deleted_sessions = await conn.fetch(
            "DELETE FROM live_sessions WHERE id = ANY($1::uuid[]) RETURNING id",
            session_ids,
        )
        await _audit_rows(conn, "live_sessions", deleted_sessions)
    else:
        deleted_sessions = []

    deleted_deployments: list[asyncpg.Record] = []
    deployment_candidates = 0
    if strategy_id is None:
        deployment_rows = await conn.fetch(
            "SELECT id FROM live_deployments WHERE status = 'STOPPED' "
            "AND COALESCE(stopped_at, updated_at, created_at) < $1",
            cutoff,
        )
        deployment_candidates = len(deployment_rows)
        deployment_ids = [row["id"] for row in deployment_rows]
        if deployment_ids:
            deleted_deployments = await conn.fetch(
                "DELETE FROM live_deployments d WHERE d.id = ANY($1::uuid[]) "
                "AND NOT EXISTS (SELECT 1 FROM live_sessions s WHERE s.deployment_id = d.id) RETURNING d.id",
                deployment_ids,
            )
            await _audit_rows(conn, "live_deployments", deleted_deployments)
    deleted_count = len(deleted_sessions) + len(deleted_deployments)
    skipped = len(session_ids) - len(deleted_sessions) + deployment_candidates - len(deleted_deployments)
    return deleted_count, skipped, []


async def _purge_registry_roots(
    conn: asyncpg.Connection,
    entity: EntityType,
    cutoff: datetime,
) -> tuple[int, int, list[str]]:
    query = {
        "strategies": "SELECT id, NULL::text AS storage_path FROM strategy_versions WHERE status='RETIRED' AND updated_at < $1 FOR UPDATE SKIP LOCKED",
        "models": "SELECT id, model_path AS storage_path FROM model_artifacts WHERE status='RETIRED' AND updated_at < $1 FOR UPDATE SKIP LOCKED",
        "datasets": "SELECT id, storage_uri AS storage_path FROM dataset_versions WHERE status='ARCHIVED' AND frozen_at < $1 FOR UPDATE SKIP LOCKED",
        "features": (
            "SELECT id, storage_uri AS storage_path FROM feature_set_versions WHERE status='ARCHIVED' "
            "AND COALESCE(materialized_at, created_at) < $1 FOR UPDATE SKIP LOCKED"
        ),
        "labels": (
            "SELECT id, storage_uri AS storage_path FROM label_set_versions WHERE status='ARCHIVED' "
            "AND COALESCE(materialized_at, created_at) < $1 FOR UPDATE SKIP LOCKED"
        ),
    }.get(entity)
    if query is None:
        raise ValueError(f"Unsupported registry root type: {entity}")
    candidates = await conn.fetch(query, cutoff)
    deleted = 0
    skipped = 0
    paths: list[str] = []
    for row in candidates:
        try:
            async with conn.transaction():
                extra_paths = await _delete_registry_root(conn, entity, row["id"], cutoff)
                await AuditLog._insert_event(
                    conn,
                    entity_type=entity,
                    entity_id=str(row["id"]),
                    action="HARD_DELETED",
                    actor="maintenance-cli",
                )
            deleted += 1
            if row["storage_path"]:
                paths.append(
                    _label_storage_path(row["id"], str(row["storage_path"]))
                    if entity == "labels"
                    else str(row["storage_path"])
                )
            paths.extend(extra_paths)
        except (asyncpg.ForeignKeyViolationError, _ActiveReferenceError) as exc:
            skipped += 1
            logger.warning("maintenance.purge_skipped", entity=entity, entity_id=str(row["id"]), reason=str(exc))
    return deleted, skipped, paths


def _label_storage_path(version_id: Any, storage_uri: str) -> str:
    """Return the path to remove for a purged label version.

    A label file lives in a directory named by the version ID, so that directory goes with it;
    a ``storage_uri`` outside that layout removes only the file it names.
    """
    path = Path(storage_uri)
    return str(path.parent) if path.parent.name == str(version_id) else storage_uri


class _ActiveReferenceError(RuntimeError):
    """Candidate has a live, recent, or otherwise non-purgeable dependent."""


async def _delete_registry_root(
    conn: asyncpg.Connection,
    entity: EntityType,
    entity_id: Any,
    cutoff: datetime,
) -> list[str]:
    if entity != "labels":
        # label versions are not referenced by pipeline runs
        await _purge_pipelines(conn, cutoff, reference_column=_pipeline_column(entity), reference_id=entity_id)
    if entity == "strategies":
        await _purge_sessions(conn, cutoff, strategy_id=entity_id)
    if await _has_blocking_reference(conn, entity, entity_id, cutoff):
        raise _ActiveReferenceError("active, recent, or experiment dependency remains")

    paths: list[str] = []
    if entity == "strategies":
        await conn.execute("UPDATE strategy_versions SET validated_bindings_id = NULL WHERE id = $1", entity_id)
        paths.extend(await _delete_backtests(conn, "strategy_version_id", entity_id, cutoff))
        await conn.execute(
            "DELETE FROM validation_reports WHERE strategy_version_id = $1 AND created_at < $2", entity_id, cutoff
        )
        await conn.execute("DELETE FROM strategy_versions WHERE id = $1", entity_id)
    elif entity == "models":
        tag = await conn.fetchval("SELECT version_tag FROM model_artifacts WHERE id = $1", entity_id)
        paths.extend(await _delete_backtests(conn, "model_version_ids", tag, cutoff))
        await conn.execute(
            "DELETE FROM validation_reports WHERE model_version_id = $1 AND created_at < $2", entity_id, cutoff
        )
        await conn.execute("DELETE FROM predictions WHERE model_version_id = $1 AND created_at < $2", entity_id, cutoff)
        await conn.execute("DELETE FROM model_artifacts WHERE id = $1", entity_id)
    elif entity == "datasets":
        paths.extend(await _delete_backtests(conn, "dataset_version_id", entity_id, cutoff))
        await conn.execute(
            "DELETE FROM validation_reports WHERE dataset_version_id = $1 AND created_at < $2", entity_id, cutoff
        )
        await conn.execute(
            "DELETE FROM predictions WHERE dataset_version_id = $1 AND created_at < $2", entity_id, cutoff
        )
        await conn.execute("DELETE FROM dataset_versions WHERE id = $1", entity_id)
    elif entity == "labels":
        await conn.execute("DELETE FROM label_set_versions WHERE id = $1", entity_id)
    elif entity == "features":
        paths.extend(await _delete_backtests(conn, "feature_set_version_id", entity_id, cutoff))
        await conn.execute(
            "DELETE FROM validation_reports WHERE feature_set_version_id = $1 AND created_at < $2", entity_id, cutoff
        )
        await conn.execute(
            "DELETE FROM predictions WHERE feature_set_version_id = $1 AND created_at < $2", entity_id, cutoff
        )
        await conn.execute("DELETE FROM feature_set_versions WHERE id = $1", entity_id)
    return paths


def _pipeline_column(entity: EntityType) -> str:
    return {
        "models": "model_version_id",
        "strategies": "strategy_version_id",
        "datasets": "dataset_version_id",
        "features": "feature_set_version_id",
    }[entity]


async def _has_blocking_reference(
    conn: asyncpg.Connection,
    entity: EntityType,
    entity_id: Any,
    cutoff: datetime,
) -> bool:
    checks: dict[EntityType, str] = {
        "strategies": (
            "SELECT EXISTS(SELECT 1 FROM live_sessions WHERE strategy_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM pipeline_runs WHERE strategy_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM validation_reports WHERE strategy_version_id=$1 AND created_at >= $2) OR "
            "EXISTS(SELECT 1 FROM backtest_results WHERE strategy_version_id=$1 AND created_at >= $2)"
        ),
        "models": (
            "SELECT EXISTS(SELECT 1 FROM strategy_versions s, model_artifacts m "
            "WHERE m.id=$1 AND m.version_tag=ANY(s.model_versions)) OR "
            "EXISTS(SELECT 1 FROM pipeline_runs WHERE model_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM validation_reports WHERE model_version_id=$1 AND created_at >= $2) OR "
            "EXISTS(SELECT 1 FROM predictions WHERE model_version_id=$1 AND created_at >= $2) OR "
            "EXISTS(SELECT 1 FROM backtest_results b, model_artifacts m "
            "WHERE m.id=$1 AND m.version_tag=ANY(b.model_version_ids) AND b.created_at >= $2)"
        ),
        "datasets": (
            "SELECT EXISTS(SELECT 1 FROM feature_set_versions WHERE dataset_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM experiments WHERE dataset_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM pipeline_runs WHERE dataset_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM validation_reports WHERE dataset_version_id=$1 AND created_at >= $2) OR "
            "EXISTS(SELECT 1 FROM predictions WHERE dataset_version_id=$1 AND created_at >= $2) OR "
            "EXISTS(SELECT 1 FROM backtest_results WHERE dataset_version_id=$1 AND created_at >= $2)"
        ),
        "labels": (
            # the Registry label-version lookup, with the version ID as canonical text
            "SELECT EXISTS(SELECT 1 FROM model_artifacts "
            "WHERE (config_json -> 'training_label_set_version_ids') ? ($1::uuid)::text "
            "AND status <> 'RETIRED') OR "
            "EXISTS(SELECT 1 FROM validation_reports WHERE label_set_version_id=$1::uuid)"
        ),
        "features": (
            "SELECT EXISTS(SELECT 1 FROM experiments WHERE feature_set_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM label_set_versions WHERE feature_set_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM pipeline_runs WHERE feature_set_version_id=$1) OR "
            "EXISTS(SELECT 1 FROM validation_reports WHERE feature_set_version_id=$1 AND created_at >= $2) OR "
            "EXISTS(SELECT 1 FROM predictions WHERE feature_set_version_id=$1 AND created_at >= $2) OR "
            "EXISTS(SELECT 1 FROM backtest_results WHERE feature_set_version_id=$1 AND created_at >= $2)"
        ),
    }
    if entity == "labels":
        # any report blocks, however old; the check takes no cutoff
        return bool(await conn.fetchval(checks[entity], entity_id))
    return bool(await conn.fetchval(checks[entity], entity_id, cutoff))


async def _delete_backtests(
    conn: asyncpg.Connection,
    column: str,
    value: Any,
    cutoff: datetime,
) -> list[str]:
    if column == "model_version_ids":
        predicate = "$1 = ANY(model_version_ids)"
    elif column in {"strategy_version_id", "dataset_version_id", "feature_set_version_id"}:
        predicate = f"{column} = $1"
    else:
        raise ValueError("Invalid backtest reference column")
    rows = await conn.fetch(
        f"DELETE FROM backtest_results WHERE {predicate} AND created_at < $2 RETURNING artifact_uri",
        value,
        cutoff,
    )
    return [str(row["artifact_uri"]) for row in rows if row["artifact_uri"]]


async def _audit_rows(conn: asyncpg.Connection, entity_type: str, rows: Iterable[asyncpg.Record]) -> None:
    for row in rows:
        await AuditLog._insert_event(
            conn,
            entity_type=entity_type,
            entity_id=str(row["id"]),
            action="HARD_DELETED",
            actor="maintenance-cli",
        )


def cleanup_storage_paths(paths: Iterable[str], settings: Settings) -> int:
    """Remove the files of purged registry rows, only inside the storage folders a purge may clean.

    A path is removed only when it lies strictly inside one of the lakehouse's entity folders (``snapshots``,
    ``features``, ``labels``, ``predictions``, ``models``, ``execution``) or a configured feature, label,
    prediction or model-artifact folder; an entity folder that links out of the lakehouse bounds nothing. Market bars (``ohlcv``), replaced bars (``ohlcv_replaced``), the
    data-epoch marker, a storage folder itself or a path that contains one, a symbolic link, a path that does not
    exist and any other path are skipped with a warning. Returns the bytes of the files removed.
    """
    storage = settings.storage
    try:
        parquet_root = Path(storage.parquet_root).resolve()
        entity_folders = {(parquet_root / name).resolve() for name in _ENTITY_FOLDERS}
        configured = {
            Path(root).resolve()
            for root in (storage.model_artifacts, storage.features, storage.labels, storage.predictions)
        }
        # An entity folder that links out of the Parquet root stays protected but bounds nothing.
        allowed = {
            folder for folder in entity_folders if folder.is_relative_to(parquet_root) and folder != parquet_root
        } | configured
        kept = {(parquet_root / name).resolve() for name in _KEPT_ENTRIES}
        protected = entity_folders | configured | kept | {parquet_root, Path(storage.snapshots).resolve()}
    except (OSError, RuntimeError) as exc:
        logger.warning(
            "maintenance.file_cleanup_skipped",
            path=str(storage.parquet_root),
            reason=f"storage folders cannot be resolved: {exc}",
        )
        return 0
    freed = 0
    for raw_path in dict.fromkeys(paths):
        try:
            raw = Path(raw_path).expanduser()
            # The kernel walks the path as written, so a ``..`` after a file or a missing folder fails here,
            # where resolving the path alone would quietly step over it.
            if stat.S_ISLNK(raw.lstat().st_mode):
                logger.warning("maintenance.file_cleanup_skipped", path=raw_path, reason="symbolic link")
                continue
            path = raw.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            logger.warning("maintenance.file_cleanup_skipped", path=raw_path, reason=f"cannot be resolved: {exc}")
            continue
        if any(entry.is_relative_to(path) for entry in protected) or any(path.is_relative_to(k) for k in kept):
            logger.warning(
                "maintenance.file_cleanup_skipped",
                path=str(path),
                reason="a storage folder, market bars, replaced bars or the data-epoch marker",
            )
            continue
        if not any(path.is_relative_to(root) and path != root for root in allowed):
            logger.warning(
                "maintenance.file_cleanup_skipped", path=str(path), reason="outside the purgeable storage folders"
            )
            continue
        try:
            size = _path_size(path)
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            freed += size
        except OSError as exc:
            logger.warning("maintenance.file_cleanup_failed", path=str(path), reason=str(exc))
    return freed


def _path_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(item.lstat().st_size for item in path.rglob("*") if not item.is_symlink() and item.is_file())
    return 0


async def run_purge_questdb(settings: Settings, days: int, *, dry_run: bool) -> QuestdbPurgeReport:
    """Count or drop wholly expired partitions from the canonical QuestDB tables.

    ``days`` below ``retention.questdb_hot_days`` raises ``QuestdbPurgeRefused`` before any connection, with
    or without ``dry_run``. QuestDB is connected first with the configured credentials; if it refuses, every
    table is reported with zero rows and nothing is dropped. Unless ``dry_run``, each OHLCV table is then
    purged under its interval's lock, held exclusive; a table whose lock stays busy past
    ``ohlcv.lock_wait_seconds`` is reported in ``skipped`` and the next table runs. ``equity_curve`` and a dry
    run take no lock. When PostgreSQL cannot be reached for the locks, ``QuestdbPurgeLocksUnavailable`` is
    raised and nothing is dropped.
    """
    floor = settings.retention.questdb_hot_days
    if days < floor:
        raise QuestdbPurgeRefused(
            f"--older-than {days} is below retention.questdb_hot_days ({floor}): QuestDB must keep the bars that "
            "reads take from it. Lower retention.questdb_hot_days first."
        )
    questdb_cutoff = _cutoff(days).astimezone(UTC).replace(tzinfo=None)
    report = QuestdbPurgeReport()
    try:
        connection = psycopg2.connect(
            host=settings.questdb.host,
            port=settings.questdb.pg_port,
            dbname="qdb",
            user=settings.questdb.pg_user,
            password=settings.questdb.pg_password.get_secret_value(),
        )
    except psycopg2.Error as exc:
        for table in QUESTDB_TABLES:
            logger.warning("maintenance.questdb_table_skipped", table=table, reason=str(exc))
        report.counts = dict.fromkeys(QUESTDB_TABLES, 0)
        return report

    lock_conn: asyncpg.Connection | None = None
    with closing(connection) as conn:
        conn.autocommit = True
        try:
            if not dry_run:
                try:
                    lock_conn = await asyncpg.connect(_asyncpg_url(settings.postgres.url))
                except (OSError, asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
                    raise QuestdbPurgeLocksUnavailable(str(exc)) from exc
            for table in QUESTDB_TABLES:
                if lock_conn is None or table == "equity_curve":
                    report.counts[table] = _purge_table_or_warn(conn, table, questdb_cutoff, dry_run=dry_run)
                    continue
                try:
                    # Called on the event-loop thread, as compact-ohlcv is: the command runs nothing else, and
                    # an interrupt waits for the drops or stops them before the lock is released.
                    async with hold_ohlcv_locks(
                        lock_conn,
                        "purge-questdb",
                        table.removeprefix("ohlcv_"),
                        wait_seconds=settings.ohlcv.lock_wait_seconds,
                    ):
                        report.counts[table] = _purge_table_or_warn(conn, table, questdb_cutoff, dry_run=dry_run)
                except ConflictError as exc:
                    report.counts[table] = 0
                    report.skipped[table] = str(exc)
        finally:
            if lock_conn is not None:
                await lock_conn.close()
    return report


def _purge_table_or_warn(conn: Any, table: str, cutoff: datetime, *, dry_run: bool) -> int:
    """Purge one table; a table-level QuestDB error, a missing table included, is warned and counted as 0."""
    try:
        with closing(conn.cursor()) as cursor:
            return _purge_table(cursor, table, cutoff, dry_run=dry_run)
    except psycopg2.Error as exc:
        logger.warning("maintenance.questdb_table_skipped", table=table, reason=str(exc))
        return 0


def _purge_table(cursor: Any, table: str, cutoff: datetime, *, dry_run: bool) -> int:
    """Count, or drop, the wholly expired partitions of one table; a partition's flagged rows go with it."""
    cursor.execute(f"SHOW PARTITIONS FROM {table}")
    expired = [
        (str(row[2]), int(row[5]))
        for row in cursor.fetchall()
        if not bool(row[9]) and cast("datetime", row[4]) < cutoff
    ]
    if dry_run:
        return sum(row_count for _, row_count in expired)
    deleted = 0
    for partition_name, row_count in expired:
        quoted_name = partition_name.replace("'", "''")
        cursor.execute(f"ALTER TABLE {table} DROP PARTITION LIST '{quoted_name}'")
        deleted += row_count
    return deleted


async def run_resync_questdb(
    settings: Settings,
    *,
    symbol: str | None,
    interval: str | None,
    dry_run: bool,
) -> list[dict[str, Any]]:
    """Resync the QuestDB-pending ranges of the selected manifests through ``DataService.resync_questdb()``.

    A busy lock is waited for up to ``ohlcv.lock_wait_seconds``. A dry run lists the ranges and opens no
    PostgreSQL pool.
    """
    from cadlag_ce.data.data_service import DataService

    if dry_run:
        service = DataService.from_settings(settings, None)
        return await service.resync_questdb(symbol, interval, dry_run=True, wait=True)
    pool = await _open_pool(settings)
    try:
        service = DataService.from_settings(settings, pool)
        return await service.resync_questdb(symbol, interval, dry_run=False, wait=True)
    finally:
        await pool.close()


def _print_registry_report(report: PurgeReport, *, dry_run: bool) -> None:
    prefix = "[DRY RUN] " if dry_run else ""
    for entity, count in report.candidates.items():
        deleted = report.deleted.get(entity, 0)
        skipped = report.skipped.get(entity, 0)
        if dry_run:
            print(f"{prefix}{entity}: {count} candidate(s)")
        else:
            print(f"{entity}: {deleted} deleted, {skipped} skipped ({count} scanned)")
    if report.candidate_total == 0:
        print("No entities eligible for purge.")
    elif not dry_run:
        print(f"Purge complete. {report.deleted_total} entities removed; {report.freed_bytes} storage byte(s) freed.")
