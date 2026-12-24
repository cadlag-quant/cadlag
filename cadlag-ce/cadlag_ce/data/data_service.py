# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Central data service that routes ingestion, queries, snapshots and feature access."""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager, closing, contextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import unquote, urlparse

import psycopg2
import structlog
from psycopg2 import Error as PsycopgError
from psycopg2.extras import Json

from cadlag_ce.core.domain import OHLCVBar
from cadlag_ce.core.exceptions import ConflictError, InvalidRequestError
from cadlag_ce.data.dataset_snapshot import DatasetSnapshotManager
from cadlag_ce.data.feature_store import FeatureStore
from cadlag_ce.data.ingest_adapter import (
    IngestAdapter,
    check_ingest_input,
    check_series_provider,
    compare_values,
    take_replace_provenance,
)
from cadlag_ce.data.label_store import LabelStore
from cadlag_ce.data.lakehouse_catalog import LakehouseCatalog
from cadlag_ce.data.metrics import METRICS
from cadlag_ce.data.ohlcv_locks import hold_ohlcv_locks, run_in_thread_to_completion
from cadlag_ce.data.ohlcv_manifest import OhlcvManifestError, as_utc, ohlcv_directory, read_manifest
from cadlag_ce.data.parquet_writer import ParquetWriter
from cadlag_ce.data.query_engine import QueryEngine, check_date_range
from cadlag_ce.data.questdb_writer import QuestDBWriter
from cadlag_ce.data.types import IngestResult, ReconciliationReport, SnapshotResult

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator
    from datetime import datetime

    import asyncpg
    import polars as pl

    from cadlag_ce.core.config import OhlcvSettings, RetentionSettings, Settings
    from cadlag_ce.data.gateway_registry import GatewayRegistry
    from cadlag_ce.data.ohlcv_manifest import PendingRange

log = structlog.get_logger("data")

_INTERVAL_MAP: dict[str, timedelta] = {
    "M1": timedelta(minutes=1),
    "M5": timedelta(minutes=5),
    "M15": timedelta(minutes=15),
    "M30": timedelta(minutes=30),
    "H1": timedelta(hours=1),
    "H4": timedelta(hours=4),
    "D1": timedelta(days=1),
    "W1": timedelta(weeks=1),
    "MN1": timedelta(days=30),  # approximate
}

# How long ohlcv_lock(wait=False) waits for a pooled connection, in seconds.
_NO_WAIT_POOL_TIMEOUT = 1.0
_DEFAULT_OHLCV_LOCK_WAIT_SECONDS = 300.0
_DEFAULT_QUESTDB_SYNC_SECONDS = 10.0

ResyncResult = Literal["resynced", "failed", "busy", "listed"]


@dataclass
class _ReplaceOutcome:
    """What a replace's locked work reports: the disjoint counts, the prior-content file and the sync state."""

    replaced: int
    unchanged: int
    removed: int
    inserted: int
    prior_content_uri: str
    questdb_pending: bool


class DataService:
    """Central access point for all data operations.

    Data APIs accept platform string intervals such as M1, H1, or D1. Strategy
    registry integer-minute timeframes are converted before callers enter this
    service boundary.
    """

    def __init__(
        self,
        questdb_config: dict[str, Any],
        parquet_root: str,
        pg_pool: Any,
        *,
        gateway_registry: GatewayRegistry | None = None,
        retention: RetentionSettings | None = None,
        pg_config: dict[str, Any] | None = None,
        labels_root: str | None = None,
        ohlcv: OhlcvSettings | None = None,
    ) -> None:
        qdb_root = questdb_config.get("parquet_root", parquet_root)
        if qdb_root != parquet_root:
            raise ValueError(
                f"parquet_root mismatch: questdb_config says {qdb_root!r}, but DataService received {parquet_root!r}"
            )

        self.parquet_root = parquet_root
        self.gateway_registry = gateway_registry
        self.ingest = IngestAdapter(questdb_config)
        self.questdb = QuestDBWriter(questdb_config)
        self.parquet = ParquetWriter(parquet_root)
        self.pg_config = pg_config
        self.pg_pool = pg_pool
        self._ohlcv_lock_wait_seconds = ohlcv.lock_wait_seconds if ohlcv else _DEFAULT_OHLCV_LOCK_WAIT_SECONDS
        self._questdb_sync_seconds = ohlcv.questdb_sync_seconds if ohlcv else _DEFAULT_QUESTDB_SYNC_SECONDS
        self._pending_range_counts: dict[tuple[str, str], int] = {}
        hot_days = retention.questdb_hot_days if retention else 90
        self.query = QueryEngine(
            questdb_config,
            parquet_root,
            pg_pool,
            hot_days=hot_days,
            questdb_writer=self.questdb,
            pg_config=pg_config,
        )
        self.feature_store = FeatureStore(parquet_root)
        self.snapshot = DatasetSnapshotManager(parquet_root)
        self.catalog = LakehouseCatalog(parquet_root)
        self.label_store = LabelStore(labels_root or str(Path(parquet_root) / "labels"))

    @classmethod
    def from_settings(
        cls,
        settings: Settings,
        pg_pool: Any,
        *,
        gateway_registry: GatewayRegistry | None = None,
    ) -> DataService:
        """Construct the lifespan-owned service from typed application settings."""
        parquet_root = settings.storage.parquet_root
        questdb_config: dict[str, Any] = {
            "host": settings.questdb.host,
            "ilp_port": settings.questdb.port,
            "http_port": settings.questdb.http_port,
            "pg_port": settings.questdb.pg_port,
            "pg_user": settings.questdb.pg_user,
            "pg_password": settings.questdb.pg_password.get_secret_value(),
            "parquet_root": parquet_root,
        }
        return cls(
            questdb_config=questdb_config,
            parquet_root=parquet_root,
            pg_pool=pg_pool,
            gateway_registry=gateway_registry,
            retention=settings.retention,
            pg_config=_psycopg_config_from_url(settings.postgres.url),
            labels_root=settings.storage.labels,
            ohlcv=settings.ohlcv,
        )

    async def ingest_ohlcv(
        self,
        source: str,
        source_id: str,
        symbol: str,
        interval: str,
        start_date: str | None = None,
        end_date: str | None = None,
        file_path: str | None = None,
        provider: str | None = None,
        ingestion_ref: str = "",
        on_existing: str = "keep",
        replace_start: datetime | None = None,
        replace_end: datetime | None = None,
    ) -> IngestResult:
        """Ingest OHLCV data from the given source, in ``keep`` mode (the default) or ``replace`` mode.

        ``keep`` needs ``start_date`` and ``end_date`` and stores only the timestamps not yet stored. ``replace``
        needs ``replace_start`` and ``replace_end``, both inclusive on the bar open time and read as UTC when
        they carry no offset, and makes the stored range equal the new data: it writes the prior-content file
        named by ``ingestion_ref``, swaps Parquet, and brings QuestDB into step before it returns. It raises only
        before the Parquet swap; once the swap is made, a QuestDB failure is reported as ``questdb_pending``.

        A broker ingest takes its provider from the gateway registry and refuses a request ``provider``, or a
        ``source_id`` the registry does not hold, with ``InvalidRequestError`` before any gateway call. A CSV or
        Parquet ingest passes the request ``provider`` through to the adapter's provider rules.

        The ingest holds the OHLCV ingest locks for its whole write and first resyncs the pending ranges of its
        own symbol and interval; a lock still busy after ``ohlcv.lock_wait_seconds`` raises ``ConflictError``.
        A refused request is refused before the locks are asked for.
        """


        bounds = self._check_mode_and_range(on_existing, start_date, end_date, replace_start, replace_end)
        if on_existing == "replace" and not ingestion_ref:
            # The prior-content file is named by the ingestion_ref, and the route always passes one.
            raise ValueError("a replace needs an ingestion_ref: its prior-content file is named by it")
        check_ingest_input(source, interval, file_path, symbol)
        data_gw, resolved_provider = self._resolve_source(source, source_id, provider)

        if bounds is not None:
            start, end = bounds
            # The source rows are read before the locks: they write nothing, so a refusal on them, or a slow
            # broker fetch, neither holds a lock nor waits behind one.
            rows = await self.ingest.ingest_ohlcv(
                source=source,
                source_id=source_id,
                symbol=symbol,
                interval=interval,
                file_path=file_path,
                data_gateway=data_gw,
                provider=resolved_provider,
                on_existing="replace",
                replace_start=start,
                replace_end=end,
            )
            provenance = take_replace_provenance()
            async with self.ohlcv_lock("ingest", interval, symbol):
                await self._resync_before_ingest(symbol, interval)
                return await self._replace(rows, symbol, interval, start, end, ingestion_ref, provenance)

        async with self.ohlcv_lock("ingest", interval, symbol):
            await self._resync_before_ingest(symbol, interval)
            result = await self.ingest.ingest_ohlcv(
                source=source,
                source_id=source_id,
                symbol=symbol,
                interval=interval,
                start_date=start_date,
                end_date=end_date,
                file_path=file_path,
                data_gateway=data_gw,
                provider=resolved_provider,
            )
        result.ingestion_ref = ingestion_ref
        return result

    @staticmethod
    def _check_mode_and_range(
        on_existing: str,
        start_date: str | None,
        end_date: str | None,
        replace_start: datetime | None,
        replace_end: datetime | None,
    ) -> tuple[datetime, datetime] | None:
        """Refuse a mode and range combination that cannot be served; return a replace's range read as UTC."""
        if on_existing not in ("keep", "replace"):
            raise InvalidRequestError(f"on_existing must be 'keep' or 'replace', not {on_existing!r}")
        if on_existing == "keep":
            if replace_start is not None or replace_end is not None:
                raise InvalidRequestError("replace_start and replace_end are only accepted with on_existing='replace'")
            if start_date is None or end_date is None:
                raise InvalidRequestError("start_date and end_date are required with on_existing='keep'")
            check_date_range(start_date, end_date)
            return None
        if start_date is not None or end_date is not None:
            raise InvalidRequestError(
                "start_date and end_date are not accepted with on_existing='replace'; the range is "
                "replace_start to replace_end"
            )
        if replace_start is None or replace_end is None:
            raise InvalidRequestError("replace_start and replace_end are required with on_existing='replace'")
        start, end = as_utc(replace_start), as_utc(replace_end)
        if start > end:
            raise InvalidRequestError(f"replace_start {start.isoformat()} is after replace_end {end.isoformat()}")
        return start, end

    def _resolve_source(self, source: str, source_id: str, provider: str | None) -> tuple[Any, str | None]:
        """The data gateway and the provider the adapter is given; refuses what a broker ingest may not carry."""
        if source != "broker":
            # "csv", "parquet" and future sources: the request provider goes to IngestAdapter, which applies
            # the provider rules and fails loudly when none can be resolved.
            return None, provider
        if provider is not None:
            raise InvalidRequestError(
                f"provider {provider!r} is not accepted for source='broker': "
                f"the provider comes from the gateway registry entry of source_id {source_id!r}"
            )
        if self.gateway_registry is None:
            return None, None
        try:
            data_gw = self.gateway_registry.get_data(source_id)
        except KeyError:
            raise InvalidRequestError(
                f"Unknown broker source_id {source_id!r}: no data gateway is registered under it"
            ) from None
        return data_gw, self.gateway_registry.get_provider_type(source_id)

    async def _resync_before_ingest(self, symbol: str, interval: str) -> None:
        """Resync the pending ranges of this symbol and interval; the caller holds the ingest locks.

        A range that cannot be resynced stays pending and is logged, and the ingest goes on. An unreadable
        manifest is logged the same way: the ingest's own read of it then refuses the corrupt directory.
        """

        try:
            await self._resync_pending_ranges(symbol, interval)
        except OhlcvManifestError as exc:
            log.warning("questdb.sync_failed", symbol=symbol, interval=interval, error=str(exc))

    async def _replace(
        self,
        rows: pl.DataFrame,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
        ingestion_ref: str,
        provenance: dict[str, Any],
    ) -> IngestResult:
        """Run a replace's locked work in one worker thread and build its result; the caller holds the locks.

        Data from another provider than the series holds is refused first, before any file is written.
        """
        providers = sorted({str(provider) for provider in rows["provider"].to_list()})
        stored_provider = await asyncio.to_thread(self.parquet.stored_provider, symbol, interval)
        check_series_provider(symbol, interval, providers, stored_provider)
        pending_before = self._pending_range_counts.get((symbol, interval), 0)
        outcome = await run_in_thread_to_completion(
            self._replace_locked, rows, symbol, interval, start, end, ingestion_ref
        )
        if outcome.questdb_pending:
            # The resync at the start of this ingest set the directory's count; this range is one more.
            self._set_pending_count(symbol, interval, pending_before + 1)

        log.info(
            "ingest.completed",
            on_existing="replace",
            symbol=symbol,
            interval=interval,
            ingestion_ref=ingestion_ref,
            rows_ingested=len(rows),
            replaced=outcome.replaced,
            unchanged=outcome.unchanged,
            removed=outcome.removed,
            inserted=outcome.inserted,
            prior_content_uri=outcome.prior_content_uri,
            questdb_pending=outcome.questdb_pending,
        )
        return IngestResult(
            rows_ingested=len(rows),
            questdb_rows=0 if outcome.questdb_pending else len(rows),
            parquet_rows=len(rows),
            symbol=symbol,
            interval=interval,
            provider=providers[0],
            source_providers=providers,
            data_type="ohlcv",
            ingestion_ref=ingestion_ref,
            on_existing="replace",
            replaced=outcome.replaced,
            unchanged=outcome.unchanged,
            removed=outcome.removed,
            inserted=outcome.inserted,
            prior_content_uri=outcome.prior_content_uri,
            questdb_pending=outcome.questdb_pending,
            provenance=provenance,
        )

    def _replace_locked(
        self,
        rows: pl.DataFrame,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
        ingestion_ref: str,
    ) -> _ReplaceOutcome:
        """Steps 3 to 8 of the replace sequence. SYNCHRONOUS: run it in a worker thread, inside the locks.

        Steps 3 to 5 may raise, and nothing has changed in either tier until the manifest swap of step 5 has
        returned. Nothing after it raises an ``Exception``: a QuestDB failure leaves the range pending.

        The QuestDB step flags the range's unflagged QuestDB keys that the new data lacks, so a bar only QuestDB
        holds goes too; ``removed`` counts the stored Parquet bars the new data lacks.
        """

        stored = self.parquet.read_stored_bars(symbol, interval, start, end)
        if stored.is_empty():
            raise InvalidRequestError(
                f"The range {start.isoformat()} to {end.isoformat()} holds no stored {symbol} {interval} bar, so "
                "there is nothing to replace; use on_existing='keep', which inserts the same bars"
            )
        comparison = compare_values(rows, stored)
        stored_keys = stored["timestamp"].to_list()
        new_keys = set(rows["timestamp"].to_list())
        removed_keys = [key for key in stored_keys if key not in new_keys]
        inserted = len(new_keys.difference(stored_keys))

        prior_content_uri = self.parquet.write_prior_content(stored, symbol, interval, ingestion_ref)
        self.parquet.replace_range(rows, symbol, interval, start, end, ingestion_ref)

        # The manifest is swapped: from here on, no Exception leaves this function.
        pending = True
        try:
            held = self.query.query_ohlcv(symbol, interval, start.isoformat(), end.isoformat(), source="questdb")
            flagged = [key for key in held["timestamp"].to_list() if key not in new_keys]
            self.questdb.flag_removed(symbol, interval, flagged)
            self.questdb.write_ohlcv(rows, symbol, interval, upsert=True)
            if self.questdb.confirm_replace(symbol, interval, flagged, rows, self._questdb_sync_seconds):
                self.parquet.clear_pending_range(symbol, interval, ingestion_ref)
                pending = False
            else:
                error = f"read-back did not pass within {self._questdb_sync_seconds:g}s"
        except Exception as exc:
            error = str(exc)
        if pending:
            log.warning(
                "questdb.sync_failed",
                symbol=symbol,
                interval=interval,
                replace_start=start.isoformat(),
                replace_end=end.isoformat(),
                ingestion_ref=ingestion_ref,
                error=error,
            )
        return _ReplaceOutcome(
            replaced=len(comparison.differing),
            unchanged=len(comparison.unchanged),
            removed=len(removed_keys),
            inserted=inserted,
            prior_content_uri=prior_content_uri,
            questdb_pending=pending,
        )

    async def snapshot_dataset(
        self,
        dataset_id: str,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
        version_tag: str,
        asserted_dataset_type: str | None = None,
    ) -> SnapshotResult:
        """Create an immutable dataset snapshot.

        The read and the file write run in a worker thread that finishes even when the caller is cancelled, so a
        caller that holds a lock around the snapshot never frees it while the file is still being written.
        """
        if start is None or end is None or version_tag is None:
            raise ValueError("snapshot_dataset: start, end, and version_tag must not be None")

        def _sync_snapshot() -> SnapshotResult:
            ohlcv = self.query.query_ohlcv(
                symbol=symbol,
                interval=interval,
                start_date=str(start),
                end_date=str(end),
            )
            result = self.snapshot.create_snapshot(
                ohlcv=ohlcv,
                symbol=symbol,
                interval=interval,
                start_date=str(start),
                end_date=str(end),
                dataset_id=dataset_id,
                version_tag=version_tag,
            )
            if asserted_dataset_type is not None and asserted_dataset_type != result.dataset_type:
                raise ValueError(
                    f"asserted dataset_type={asserted_dataset_type!r} disagrees with computed {result.dataset_type!r}"
                )
            return result

        return await run_in_thread_to_completion(_sync_snapshot)

    def query_ohlcv(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        source: str = "auto",
    ) -> pl.DataFrame:
        """Sync forwarder to QueryEngine.query_ohlcv()."""
        return self.query.query_ohlcv(symbol, interval, start_date, end_date, source)

    def iter_ohlcv_bars(
        self,
        symbol: str,
        interval: str,
        start_date: str,
        end_date: str,
        source: str = "auto",
    ) -> Iterator[OHLCVBar]:
        """Yield ordered OHLCV bars from the canonical query DataFrame."""
        frame = self.query_ohlcv(symbol, interval, start_date, end_date, source)
        for row in frame.iter_rows(named=True):
            yield OHLCVBar(
                symbol=symbol,
                interval=interval,
                timestamp=row["timestamp"],
                open=float(row["open"]),
                high=float(row["high"]),
                low=float(row["low"]),
                close=float(row["close"]),
                volume=float(row["volume"]),
            )

    def query_predictions(
        self,
        model_version_id: str,
        start_date: str,
        end_date: str,
        dataset_version_id: str | None = None,
        feature_set_version_id: str | None = None,
    ) -> pl.DataFrame:
        """Sync forwarder to QueryEngine.query_predictions()."""
        return self.query.query_predictions(
            model_version_id,
            start_date,
            end_date,
            dataset_version_id,
            feature_set_version_id,
        )

    async def write_predictions(
        self,
        predictions: pl.DataFrame,
        model_version_id: str,
        dataset_version_id: str,
        feature_set_version_id: str,
    ) -> int:
        """Write persistent predictions to PostgreSQL and Parquet."""
        return await asyncio.to_thread(
            self.write_predictions_sync,
            predictions,
            model_version_id,
            dataset_version_id,
            feature_set_version_id,
        )

    def write_predictions_sync(
        self,
        predictions: pl.DataFrame,
        model_version_id: str,
        dataset_version_id: str,
        feature_set_version_id: str,
    ) -> int:
        """Sync dual-write helper for PredictionCacheService worker threads."""
        if self.pg_config is not None and not predictions.is_empty():
            try:
                with (
                    closing(psycopg2.connect(**self.pg_config)) as conn,
                    closing(conn.cursor()) as cur,
                ):
                    for row in predictions.iter_rows(named=True):
                        cur.execute(
                            """
                            INSERT INTO predictions
                                (model_version_id, dataset_version_id, feature_set_version_id,
                                 timestamp, output_type, output, confidence)
                            VALUES (%s, %s, %s, %s, %s, %s, %s)
                            ON CONFLICT DO NOTHING
                            """,
                            (
                                model_version_id,
                                dataset_version_id,
                                feature_set_version_id,
                                row["timestamp"],
                                row["output_type"],
                                Json(row["output"]),
                                row["confidence"],
                            ),
                        )
                    conn.commit()
            except PsycopgError as exc:
                log.warning(
                    "dataservice.predictions_pg_write_failed",
                    model_version_id=model_version_id,
                    error=str(exc),
                )
                raise

        return self.parquet.write_predictions(
            predictions,
            model_version_id,
            dataset_version_id,
            feature_set_version_id,
        )

    @contextmanager
    def prediction_cache_lock(self, lock_id: int) -> Iterator[None]:
        """Acquire a PostgreSQL advisory lock for prediction cache gap fills."""
        if self.pg_config is None:
            yield
            return

        with (
            closing(psycopg2.connect(**self.pg_config)) as conn,
            closing(conn.cursor()) as cur,
        ):
            cur.execute("SELECT pg_advisory_lock(%s)", (lock_id,))
            try:
                yield
            finally:
                cur.execute("SELECT pg_advisory_unlock(%s)", (lock_id,))
                conn.commit()

    @asynccontextmanager
    async def ohlcv_lock(
        self,
        holder: Literal["ingest", "freeze", "resync"],
        interval: str,
        symbol: str | None = None,
        *,
        wait: bool = True,
    ) -> AsyncIterator[asyncpg.Connection]:
        """Hold the OHLCV advisory locks of ``holder`` and yield the connection that holds them.

        The locks are PostgreSQL session locks held on one pooled connection, so work that needs PostgreSQL
        under the lock runs on the yielded connection and takes no second one. Waiting for the pool and for
        the locks share one bound, ``ohlcv.lock_wait_seconds``; past it, or with ``wait=False`` on a busy
        lock, ``ConflictError`` is raised.
        """
        if self.pg_pool is None:
            raise RuntimeError("ohlcv_lock needs a PostgreSQL pool; this DataService has none")
        if holder not in ("ingest", "freeze", "resync"):
            raise ValueError(f"ohlcv_lock: holder {holder!r} is not an ingest, freeze or resync holder")

        deadline = time.monotonic() + self._ohlcv_lock_wait_seconds
        acquire_timeout = max(deadline - time.monotonic(), 0.001) if wait else _NO_WAIT_POOL_TIMEOUT
        try:
            conn: asyncpg.Connection = await self.pg_pool.acquire(timeout=acquire_timeout)
        except TimeoutError as exc:
            raise ConflictError(
                f"OHLCV lock busy: no database connection was free for the {holder} of {interval}. "
                "Retry later, or raise ohlcv.lock_wait_seconds."
            ) from exc
        try:
            async with hold_ohlcv_locks(
                conn,
                holder,
                interval,
                symbol,
                wait=wait,
                wait_seconds=self._ohlcv_lock_wait_seconds,
                deadline=deadline,
            ):
                yield conn
        finally:
            await self.pg_pool.release(conn)

    def _set_pending_count(self, symbol: str, interval: str, count: int) -> None:
        """Record how many pending ranges one symbol and interval has, and update the metric with the sum."""
        self._pending_range_counts[(symbol, interval)] = count
        METRICS["questdb_pending_ranges"] = sum(self._pending_range_counts.values())

    async def resync_questdb(
        self,
        symbol: str | None = None,
        interval: str | None = None,
        *,
        dry_run: bool = False,
        wait: bool = True,
    ) -> list[dict[str, Any]]:
        """Bring QuestDB into step with Parquet for every pending range of the selected manifests.

        Every symbol and interval is selected when both arguments are ``None``. A symbol and interval with a
        pending range is resynced under the OHLCV ``"resync"`` locks; with ``wait=False`` a busy lock is not
        waited for. Returns one dict per range with ``symbol``, ``interval``, ``replace_start``,
        ``replace_end``, ``ingestion_ref`` and ``result``: ``"resynced"``, ``"failed"``, ``"busy"`` when its
        lock was not obtained, or ``"listed"`` with ``dry_run``, which takes no lock and writes nothing. A
        directory whose manifest cannot be read gives one ``"failed"`` result with no range fields. A failed
        range stays pending.
        """

        symbols = [symbol] if symbol is not None else sorted(await asyncio.to_thread(self.catalog.list_symbols))
        results: list[dict[str, Any]] = []
        for sym in symbols:
            intervals = (
                [interval]
                if interval is not None
                else sorted(await asyncio.to_thread(self.catalog.list_intervals, sym))
            )
            for itv in intervals:
                results.extend(await self._resync_directory(sym, itv, dry_run=dry_run, wait=wait))
        return results

    def _read_pending_ranges(self, symbol: str, interval: str) -> tuple[PendingRange, ...]:
        """The pending ranges of one manifest; none for a directory that has no manifest."""
        manifest = read_manifest(ohlcv_directory(Path(self.parquet_root), symbol, interval))
        return () if manifest is None else manifest.pending_ranges

    @staticmethod
    def _range_result(symbol: str, interval: str, pending: PendingRange | None, result: ResyncResult) -> dict[str, Any]:
        return {
            "symbol": symbol,
            "interval": interval,
            "replace_start": None if pending is None else pending.replace_start,
            "replace_end": None if pending is None else pending.replace_end,
            "ingestion_ref": None if pending is None else pending.ingestion_ref,
            "result": result,
        }

    def _unreadable_manifest(self, symbol: str, interval: str, exc: OhlcvManifestError) -> list[dict[str, Any]]:
        log.warning("questdb.sync_failed", symbol=symbol, interval=interval, error=str(exc))
        return [self._range_result(symbol, interval, None, "failed")]

    async def _resync_directory(self, symbol: str, interval: str, *, dry_run: bool, wait: bool) -> list[dict[str, Any]]:
        try:
            listed = await asyncio.to_thread(self._read_pending_ranges, symbol, interval)
        except OhlcvManifestError as exc:
            return self._unreadable_manifest(symbol, interval, exc)
        if not listed:
            self._set_pending_count(symbol, interval, 0)
            return []
        if dry_run:
            self._set_pending_count(symbol, interval, len(listed))
            return [self._range_result(symbol, interval, p, "listed") for p in listed]

        holding = False
        try:
            async with self.ohlcv_lock("resync", interval, symbol, wait=wait):
                holding = True
                return await self._resync_pending_ranges(symbol, interval)
        except ConflictError:
            if holding:
                raise
            for p in listed:
                log.warning(
                    "questdb.sync_failed",
                    symbol=symbol,
                    interval=interval,
                    replace_start=p.replace_start.isoformat(),
                    replace_end=p.replace_end.isoformat(),
                    ingestion_ref=p.ingestion_ref,
                    error="lock busy",
                )
            self._set_pending_count(symbol, interval, len(listed))
            return [self._range_result(symbol, interval, p, "busy") for p in listed]
        except OhlcvManifestError as exc:
            return self._unreadable_manifest(symbol, interval, exc)

    async def _resync_pending_ranges(self, symbol: str, interval: str) -> list[dict[str, Any]]:
        """Resync the pending ranges of one symbol and interval; the caller holds the ingest or resync locks.

        The manifest is read again, so a range cleared before the locks were taken is not resynced. An
        unreadable manifest raises ``OhlcvManifestError``.
        """

        pending_ranges = await asyncio.to_thread(self._read_pending_ranges, symbol, interval)
        results: list[dict[str, Any]] = []
        for pending in pending_ranges:
            outcome: ResyncResult = await run_in_thread_to_completion(self._resync_range, symbol, interval, pending)
            results.append(self._range_result(symbol, interval, pending, outcome))
        self._set_pending_count(symbol, interval, sum(1 for r in results if r["result"] != "resynced"))
        return results

    def _resync_range(self, symbol: str, interval: str, pending: PendingRange) -> ResyncResult:
        """Resync one pending range. SYNCHRONOUS: run it in a worker thread, inside the locks.

        Flags the QuestDB keys of the range that Parquet lacks, upserts Parquet's rows, and clears the pending
        range once reads of QuestDB show exactly that. Any failure leaves the range pending.
        """
        fields = {
            "symbol": symbol,
            "interval": interval,
            "replace_start": pending.replace_start.isoformat(),
            "replace_end": pending.replace_end.isoformat(),
            "ingestion_ref": pending.ingestion_ref,
        }
        try:
            start, end = pending.replace_start.isoformat(), pending.replace_end.isoformat()
            parquet_rows = self.query.query_ohlcv(symbol, interval, start, end, source="parquet")
            questdb_rows = self.query.query_ohlcv(symbol, interval, start, end, source="questdb")
            kept = set(parquet_rows["timestamp"].to_list())
            lacking = [ts for ts in questdb_rows["timestamp"].to_list() if ts not in kept]
            self.questdb.flag_removed(symbol, interval, lacking)
            self.questdb.write_ohlcv(parquet_rows, symbol, interval, upsert=True)
            confirmed = self.questdb.confirm_replace(
                symbol, interval, lacking, parquet_rows, self._questdb_sync_seconds
            )
            if not confirmed:
                log.warning(
                    "questdb.sync_failed",
                    **fields,
                    error=f"read-back did not pass within {self._questdb_sync_seconds:g}s",
                )
                return "failed"
            self.parquet.clear_pending_range(symbol, interval, pending.ingestion_ref)
            log.info("questdb.resync_completed", **fields, flagged=len(lacking), upserted=len(parquet_rows))
            return "resynced"
        except Exception as exc:
            log.warning("questdb.sync_failed", **fields, error=str(exc))
            return "failed"

    def generate_bar_timestamps(
        self,
        symbol: str,
        interval: str,
        start: datetime,
        end: datetime,
    ) -> list[datetime]:
        """Generate the expected sequence of bar timestamps."""
        delta = _INTERVAL_MAP.get(interval)
        if delta is None:
            raise ValueError(f"Unknown interval: {interval!r}")
        timestamps: list[datetime] = []
        current = start
        while current <= end:
            timestamps.append(current)
            current += delta
        return timestamps

    def reconcile_tiers(
        self,
        symbol: str,
        interval: str,
        start_date: datetime,
        end_date: datetime,
    ) -> ReconciliationReport:
        """Read-only diagnostic comparing QuestDB (hot) vs Parquet (cold).

        QuestDB's side is the forced read, which counts unflagged rows only and reads no pending range.
        """
        hot = self.query._query_questdb(symbol, interval, start_date.isoformat(), end_date.isoformat())
        cold = self.query._query_parquet(symbol, interval, start_date.isoformat(), end_date.isoformat())

        hot_ts = set(hot["timestamp"].to_list()) if len(hot) > 0 else set()
        cold_ts = set(cold["timestamp"].to_list()) if len(cold) > 0 else set()
        missing_in_questdb = sorted(cold_ts - hot_ts)
        missing_in_parquet = sorted(hot_ts - cold_ts)

        ohlcv_fields = ["open", "high", "low", "close", "volume"]
        divergences: list[dict[str, Any]] = []
        overlap_ts = hot_ts & cold_ts
        if overlap_ts:
            hot_keyed = hot.filter(hot["timestamp"].is_in(list(overlap_ts)))
            cold_keyed = cold.filter(cold["timestamp"].is_in(list(overlap_ts)))
            merged = hot_keyed.join(cold_keyed, on="timestamp", suffix="_cold")
            for row in merged.iter_rows(named=True):
                for f in ohlcv_fields:
                    hot_val = row[f]
                    cold_val = row[f"{f}_cold"]
                    if hot_val != cold_val:
                        divergences.append(
                            {
                                "timestamp": row["timestamp"],
                                "field": f,
                                "questdb_value": hot_val,
                                "parquet_value": cold_val,
                            }
                        )

        return ReconciliationReport(
            questdb_row_count=len(hot),
            parquet_row_count=len(cold),
            missing_in_questdb=missing_in_questdb,
            missing_in_parquet=missing_in_parquet,
            value_divergences=divergences,
        )


def _psycopg_config_from_url(url: str) -> dict[str, Any]:
    normalized = url.replace("postgresql+asyncpg://", "postgresql://", 1)
    parsed = urlparse(normalized)
    dbname = parsed.path.lstrip("/")
    config: dict[str, Any] = {}
    if parsed.hostname is not None:
        config["host"] = parsed.hostname
    if parsed.port is not None:
        config["port"] = parsed.port
    if parsed.username is not None:
        config["user"] = unquote(parsed.username)
    if parsed.password is not None:
        config["password"] = unquote(parsed.password)
    if dbname:
        config["dbname"] = dbname
    return config
