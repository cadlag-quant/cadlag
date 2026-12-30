# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Dataset version registry with lifecycle management."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import structlog

from cadlag_ce.core.artifact_hash import dataset_file, hash_file
from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

logger = structlog.get_logger(__name__)

VALID_DATA_TYPES = frozenset({"ohlcv", "tick", "quote", "order_book_l2", "news_sentiment", "options_surface"})

VALID_SOURCES = frozenset({"broker", "csv", "parquet", "api"})

VALID_DATASET_VERSION_STATUSES = frozenset({"FROZEN", "ARCHIVED"})

VALID_INGESTION_STATUSES = frozenset({"PENDING", "COMPLETED", "FAILED"})

VALID_ON_EXISTING = frozenset({"keep", "replace"})

_VERSION_TAG_UNIQUE = "dataset_versions_dataset_id_version_tag_key"

# Two-int advisory lock on one dataset's version tag: a fixed namespace key, then a hash of dataset and tag.
_TAG_LOCK_SQL = "SELECT {fn}(hashtext('dataset_version_tag'), hashtext($1::text || '/' || $2::text))"


async def archive_blockers(conn: asyncpg.Connection, version_id: str, queries: dict[str, str]) -> str:
    """List a bounded sample of each kind of reference preventing archival."""
    limit = 5
    groups: list[str] = []
    for kind, query in queries.items():
        rows = await conn.fetch(query, UUID(version_id), limit + 1)
        if not rows:
            continue
        references = []
        for row in rows[:limit]:
            reference = str(row["id"])
            if "version_tag" in row:
                tag = row["version_tag"]
                # The API treats a message containing "not found" as a missing resource.
                if len(tag) <= 100 and "not found" not in tag.lower():
                    reference += f" '{tag}'"
                reference += f" ({row['status']})"
            references.append(reference)
        if len(rows) > limit:
            references.append("and more")
        groups.append(f"{kind}: {', '.join(references)}")
    return "; ".join(groups)


@dataclass
class Dataset:
    """Registered dataset family."""

    id: str
    name: str
    symbol: str
    data_type: str
    interval: str | None = None
    schema_json: dict[str, Any] | None = None
    description: str | None = None
    created_at: str | None = None


@dataclass
class DatasetVersion:
    """Frozen dataset version metadata."""

    id: str
    dataset_id: str
    version_tag: str
    status: str
    start_date: str | None = None
    end_date: str | None = None
    row_count: int = 0
    content_hash: str = ""
    storage_uri: str = ""
    dataset_type: str = ""
    source_providers: list[str] = field(default_factory=list)
    ingestion_ref: str | None = None
    metadata: dict[str, Any] | None = None
    frozen_at: str | None = None


@dataclass
class DatasetIngestion:
    """Dataset ingestion lifecycle record."""

    id: str
    dataset_id: str
    ingestion_ref: str
    status: str
    source: str
    source_id: str
    symbol: str
    data_type: str
    interval: str | None = None
    source_providers: list[str] = field(default_factory=list)
    requested_start: str | None = None
    requested_end: str | None = None
    on_existing: str = "keep"
    replace_start: str | None = None
    replace_end: str | None = None
    rows_ingested: int | None = None
    questdb_rows: int | None = None
    parquet_rows: int | None = None
    value_conflicts: int | None = None
    replaced: int | None = None
    unchanged: int | None = None
    removed: int | None = None
    inserted: int | None = None
    prior_content_uri: str | None = None
    error_detail: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: str | None = None
    completed_at: str | None = None


@dataclass
class RegisterDatasetRequest:
    name: str
    symbol: str
    data_type: str = "ohlcv"
    interval: str | None = None
    schema_json: dict[str, Any] | None = None
    description: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class FreezeDatasetRequest:
    dataset_id: str
    start_date: date
    end_date: date
    version_tag: str | None = None
    ingestion_ref: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class RegisterDatasetVersionRequest:
    dataset_id: str
    version_tag: str
    storage_uri: str
    start_date: date
    end_date: date
    row_count: int = 0
    content_hash: str | None = None
    dataset_type: str | None = None
    source_providers: list[str] | None = None
    ingestion_ref: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class BeginDatasetIngestionRequest:
    dataset_id: str
    ingestion_ref: str
    source: str
    source_id: str
    symbol: str
    interval: str | None = None
    data_type: str = "ohlcv"
    requested_start: date | None = None
    requested_end: date | None = None
    on_existing: str = "keep"
    replace_start: datetime | None = None
    replace_end: datetime | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class CompleteDatasetIngestionRequest:
    ingestion_ref: str
    source_providers: list[str]
    rows_ingested: int
    questdb_rows: int
    parquet_rows: int
    value_conflicts: int = 0
    replaced: int = 0
    unchanged: int = 0
    removed: int = 0
    inserted: int = 0
    prior_content_uri: str | None = None
    # The facts about the source that the ingestion records, merged into the row's ``metadata``.
    metadata: dict[str, Any] | None = None

    questdb_pending: bool = False
    affected_dataset_version_ids: list[str] = field(default_factory=list)


@dataclass
class DatasetFilters:
    data_type: str | None = None
    symbol: str | None = None


@dataclass
class DatasetVersionFilters:
    status: str | None = None


async def lookup_ingestion(pool: asyncpg.Pool, ingestion_ref: str) -> tuple[str, str]:
    """Read the family and status of a supplied ingestion reference."""
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT dataset_id, status FROM dataset_ingestions WHERE ingestion_ref = $1", ingestion_ref
        )
    if row is None:
        raise ValueError(f"Ingestion ref '{ingestion_ref}' not found.")
    return str(row["dataset_id"]), str(row["status"])


class DatasetRegistry:
    """Registry for dataset version lifecycle management."""

    def __init__(self, pool: asyncpg.Pool, audit: Any, data_service: Any = None) -> None:
        self.pool = pool
        self.audit = audit
        self.data_service = data_service

    async def register_dataset(self, req: RegisterDatasetRequest) -> Dataset:
        self._validate_data_type(req.data_type)
        async with self.pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """INSERT INTO datasets
                       (name, symbol, interval, data_type, schema_json, description)
                       VALUES ($1, $2, $3, $4, $5::jsonb, $6)
                       RETURNING *""",
                    req.name,
                    req.symbol,
                    req.interval,
                    req.data_type,
                    json.dumps(req.schema_json) if req.schema_json else None,
                    req.description,
                )
            except asyncpg.UniqueViolationError as exc:
                if exc.constraint_name == "datasets_name_key":
                    raise ConflictError(f"Dataset name '{req.name}' already exists.") from exc
                if exc.constraint_name == "datasets_symbol_interval_data_type_key":
                    raise ConflictError("A dataset with this symbol, interval and data_type already exists.") from exc
                raise

        ds = self._row_to_dataset(row)

        await self.audit.log(
            entity_type="dataset",
            entity_id=ds.id,
            action="register",
            new_value={
                "name": ds.name,
                "symbol": ds.symbol,
                "data_type": ds.data_type,
            },
        )

        return ds

    async def get_dataset(self, dataset_id: str) -> Dataset:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM datasets WHERE id = $1::uuid",
                UUID(dataset_id),
            )
        if row is None:
            raise ValueError(f"Dataset '{dataset_id}' not found")
        return self._row_to_dataset(row)

    async def find_or_register(self, name: str, symbol: str, interval: str | None, data_type: str) -> Dataset:
        self._validate_data_type(data_type)

        async with self.pool.acquire() as conn:
            # 1. Lookup by family tuple (symbol, interval, data_type)
            tuple_row = await conn.fetchrow(
                """SELECT * FROM datasets
                   WHERE symbol = $1 AND interval IS NOT DISTINCT FROM $2 AND data_type = $3""",
                symbol,
                interval,
                data_type,
            )

            if tuple_row is not None:
                existing = self._row_to_dataset(tuple_row)
                if existing.name != name:
                    raise ValueError(
                        f"Family tuple ({symbol}, {interval}, {data_type}) exists with "
                        f"name '{existing.name}', which differs from requested name '{name}'."
                    )
                return existing

            # 2. Lookup by name — detect name conflict with a different tuple
            name_row = await conn.fetchrow(
                "SELECT * FROM datasets WHERE name = $1",
                name,
            )
            if name_row is not None:
                existing = self._row_to_dataset(name_row)
                raise ValueError(
                    f"Dataset name '{name}' is already registered with a different family tuple "
                    f"({existing.symbol}, {existing.interval}, {existing.data_type})."
                )

        req = RegisterDatasetRequest(
            name=name,
            symbol=symbol,
            data_type=data_type,
            interval=interval,
        )
        return await self.register_dataset(req)

    async def freeze_dataset(self, req: FreezeDatasetRequest) -> DatasetVersion:
        """Freeze a dataset's date range into an immutable version.

        The family's symbol and interval are locked, shared with other freezes, from before the data is read until
        the version row is committed. A replace of the same symbol and interval waits for that lock, so it always
        finds the versions frozen before it. A lock still busy after the configured wait raises ``ConflictError``,
        and nothing is read or written. A family without an interval cannot be frozen and raises ``ValueError``.
        """
        dataset = await self.get_dataset(req.dataset_id)

        version_tag = req.version_tag or f"snap-{uuid4().hex[:8]}"

        start_dt, end_dt = self._normalize_date_range(req.start_date, req.end_date)

        if req.ingestion_ref is not None:
            await self._validate_ingestion_ref(req.ingestion_ref, dataset.id)

        if self.data_service is None:
            raise RuntimeError("data_service must be injected via Registry.create() to use freeze_dataset")

        if dataset.interval is None:
            raise ValueError(f"Dataset '{dataset.name}' has no interval, so it cannot be frozen.")

        # The OHLCV lock is held shared from before the snapshot reads until the version row is committed, so a
        # replace of the same symbol and interval waits for the freeze and then finds its version row. The same
        # connection holds the lock and a session lock on (dataset, tag), which keeps a second freeze of the tag
        # waiting here and then refusing at the check. It also inserts the row, so the freeze needs no second
        # connection. The OHLCV lock is taken first, and the tag lock only behind it.
        async with self.data_service.ohlcv_lock("freeze", dataset.interval, dataset.symbol) as lock_conn:
            await lock_conn.execute(_TAG_LOCK_SQL.format(fn="pg_advisory_lock"), dataset.id, version_tag)
            try:
                existing = await lock_conn.fetchval(
                    "SELECT 1 FROM dataset_versions WHERE dataset_id = $1::uuid AND version_tag = $2",
                    dataset.id,
                    version_tag,
                )
                if existing is not None:
                    raise ConflictError(
                        f"Dataset version tag '{version_tag}' already exists for dataset '{dataset.name}'."
                    )

                snapshot_result = await self.data_service.snapshot_dataset(
                    dataset_id=dataset.id,
                    symbol=dataset.symbol,
                    interval=dataset.interval,
                    start=start_dt,
                    end=end_dt,
                    version_tag=version_tag,
                )

                provenance = await self._ingestion_provenance(lock_conn, dataset.id)
                version_req = RegisterDatasetVersionRequest(
                    dataset_id=req.dataset_id,
                    version_tag=version_tag,
                    storage_uri=snapshot_result.storage_uri,
                    start_date=req.start_date,
                    end_date=req.end_date,
                    row_count=snapshot_result.row_count,
                    content_hash=snapshot_result.content_hash,
                    dataset_type=snapshot_result.dataset_type,
                    source_providers=snapshot_result.source_providers,
                    ingestion_ref=req.ingestion_ref,
                    metadata={**(req.metadata or {}), "provenance": provenance} if provenance else req.metadata,
                )
                prepared = await self._prepare_version(dataset, version_req)
                # The lock connection is the only one this freeze holds, so it also inserts and audits.
                return await self._insert_version(lock_conn, dataset, version_req, *prepared)
            finally:
                await lock_conn.execute(_TAG_LOCK_SQL.format(fn="pg_advisory_unlock"), dataset.id, version_tag)

    @staticmethod
    async def _ingestion_provenance(conn: asyncpg.Connection, dataset_id: str) -> list[dict[str, Any]]:
        """The distinct ``metadata`` of the family's COMPLETED ingestions, the earliest completed first.

        It lists every feed configuration the family has been fed under, so it can over-report for a short range
        and never under-reports.
        """
        rows = await conn.fetch(
            """SELECT metadata FROM (
                   SELECT metadata, min(completed_at) AS first_completed
                   FROM dataset_ingestions
                   WHERE dataset_id = $1::uuid AND status = 'COMPLETED' AND metadata IS NOT NULL
                   GROUP BY metadata
               ) AS distinct_metadata
               ORDER BY first_completed, metadata::text""",
            UUID(dataset_id),
        )
        return [
            json.loads(row["metadata"]) if isinstance(row["metadata"], str) else dict(row["metadata"]) for row in rows
        ]

    async def register_version(self, req: RegisterDatasetVersionRequest) -> DatasetVersion:
        dataset = await self.get_dataset(req.dataset_id)
        prepared = await self._prepare_version(dataset, req)
        async with self.pool.acquire() as conn:
            return await self._insert_version(conn, dataset, req, *prepared)

    async def _prepare_version(
        self, dataset: Dataset, req: RegisterDatasetVersionRequest
    ) -> tuple[str, list[str], str]:
        """Validate a version request and resolve its type, providers and hash, taking no pool connection."""
        if req.dataset_type is not None and req.dataset_type != dataset.data_type:
            raise ValueError(
                f"Asserted dataset_type '{req.dataset_type}' does not match "
                f"family data_type '{dataset.data_type}' for dataset '{dataset.name}'."
            )

        resolved_dataset_type = req.dataset_type or dataset.data_type

        source_providers = req.source_providers or []

        content_hash = req.content_hash
        if content_hash is None:

            content_hash = await asyncio.to_thread(self._compute_parquet_content_hash, req.storage_uri)

        return resolved_dataset_type, source_providers, content_hash

    async def _insert_version(
        self,
        conn: asyncpg.Connection,
        dataset: Dataset,
        req: RegisterDatasetVersionRequest,
        resolved_dataset_type: str,
        source_providers: list[str],
        content_hash: str,
    ) -> DatasetVersion:
        """Insert the FROZEN row and its audit event on the given connection."""
        async with conn.transaction():
            try:
                row = await conn.fetchrow(
                    """INSERT INTO dataset_versions
                       (dataset_id, version_tag, status, start_date, end_date,
                        row_count, content_hash, storage_uri, dataset_type,
                        source_providers, ingestion_ref, metadata)
                       VALUES ($1::uuid, $2, 'FROZEN', $3, $4, $5, $6, $7, $8,
                               $9, $10, $11::jsonb)
                       RETURNING *""",
                    UUID(req.dataset_id),
                    req.version_tag,
                    req.start_date,
                    req.end_date,
                    req.row_count,
                    content_hash,
                    req.storage_uri,
                    resolved_dataset_type,
                    source_providers,
                    req.ingestion_ref,
                    json.dumps(req.metadata) if req.metadata else None,
                )
            except asyncpg.UniqueViolationError as exc:
                if exc.constraint_name != _VERSION_TAG_UNIQUE:
                    raise
                raise ConflictError(
                    f"Dataset version tag '{req.version_tag}' already exists for dataset '{dataset.name}'."
                ) from None

        dv = self._row_to_dataset_version(row)

        await self.audit.log(
            entity_type="dataset_version",
            entity_id=dv.id,
            action="register_version",
            new_value={
                "status": dv.status,
                "version_tag": dv.version_tag,
                "dataset_type": dv.dataset_type,
            },
            conn=conn,
        )

        return dv

    async def resolve_version(self, version_id: str) -> DatasetVersion:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM dataset_versions WHERE id = $1::uuid",
                UUID(version_id),
            )
        if row is None:
            raise ValueError(f"Dataset version '{version_id}' not found")
        return self._row_to_dataset_version(row)

    async def list_datasets(
        self,
        filters: DatasetFilters | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Dataset]:
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if filters is not None:
            if filters.data_type is not None:
                conditions.append(f"data_type = ${idx}")
                params.append(filters.data_type)
                idx += 1
            if filters.symbol is not None:
                conditions.append(f"symbol = ${idx}")
                params.append(filters.symbol)
                idx += 1

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = f"SELECT * FROM datasets {where_clause} ORDER BY created_at DESC LIMIT ${idx} OFFSET ${idx + 1}"
        params.extend([limit, offset])

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        return [self._row_to_dataset(r) for r in rows]

    async def list_versions(
        self,
        dataset_id: str,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DatasetVersion]:
        status_clause = "status != 'ARCHIVED'" if status is None else "status = $4"
        params: list[Any] = [UUID(dataset_id), limit, offset]
        if status is not None:
            params.append(status)

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT * FROM dataset_versions
                   WHERE dataset_id = $1::uuid AND {status_clause}
                   ORDER BY frozen_at DESC LIMIT $2 OFFSET $3""",
                *params,
            )

        return [self._row_to_dataset_version(r) for r in rows]

    async def list_overlapping_versions(self, dataset_id: str, start: datetime, end: datetime) -> list[DatasetVersion]:
        """Return the FROZEN versions of a family whose dates overlap a replace range.

        A version overlaps when its start date is on or before the UTC date of ``end`` and its end date is on or
        after the UTC date of ``start``, so a version that ends earlier on the range's first date is listed too.
        A naive bound is read as UTC. The result is ordered by start date, then freeze time, then ID.
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT * FROM dataset_versions
                   WHERE dataset_id = $1::uuid AND status = 'FROZEN'
                     AND start_date <= $3 AND end_date >= $2
                   ORDER BY start_date, frozen_at, id""",
                UUID(dataset_id),
                self._utc_date(start),
                self._utc_date(end),
            )
        return [self._row_to_dataset_version(r) for r in rows]

    async def update_status(self, version_id: str, new_status: str) -> DatasetVersion:
        """Archive a frozen dataset version that no feature set version, prediction or active run refers to."""


        async with self.pool.acquire() as conn, conn.transaction():
            # Locked first, so no run on this version can be admitted between the guard and the update.
            held = await conn.fetchrow(
                "SELECT * FROM dataset_versions WHERE id = $1::uuid FOR UPDATE",
                UUID(version_id),
            )
            if held is None:
                raise ValueError(f"Dataset version '{version_id}' not found")
            current = self._row_to_dataset_version(held)
            if (current.status, new_status) not in {("FROZEN", "ARCHIVED")}:
                raise InvalidTransitionError(
                    f"Transition '{current.status}' -> '{new_status}' is not allowed. "
                    f"Dataset version FSM permits: FROZEN -> ARCHIVED."
                )

            await self._check_archive_referential_guards(conn, version_id)

            row = await conn.fetchrow(
                """UPDATE dataset_versions
                   SET status = $2, frozen_at = frozen_at
                   WHERE id = $1::uuid
                   RETURNING *""",
                UUID(version_id),
                new_status,
            )

        dv = self._row_to_dataset_version(row)

        await self.audit.log(
            entity_type="dataset_version",
            entity_id=dv.id,
            action=f"status_change:{current.status}->{new_status}",
            actor="system",
            old_value={"status": current.status},
            new_value={"status": new_status},
        )

        return dv



    async def begin_ingestion(self, req: BeginDatasetIngestionRequest) -> DatasetIngestion:
        """Create a PENDING ingestion record before the raw writes begin.

        A keep ingest records its date range in ``requested_start`` and ``requested_end``. A replace records its
        range in ``replace_start`` and ``replace_end``, read as UTC (a naive bound is UTC, an offset is converted),
        and leaves the dates empty. A mode or range the table refuses raises ``ValueError`` before any row is written.

        The ``begin_ingestion`` audit event names the source, symbol, interval and mode and the range the row
        records (ISO 8601, UTC for a replace), so a caller whose request timed out can find its own ingestion.
        """
        self._validate_data_type(req.data_type)
        if req.source not in VALID_SOURCES:
            raise ValueError(f"Invalid source '{req.source}'. Valid sources: {sorted(VALID_SOURCES)}.")
        replace_start, replace_end = self._validate_ingest_mode(req)

        async with self.pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """INSERT INTO dataset_ingestions
                       (dataset_id, ingestion_ref, status, source, source_id,
                        symbol, interval, data_type, requested_start, requested_end,
                        on_existing, replace_start, replace_end, metadata)
                       VALUES ($1::uuid, $2, 'PENDING', $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13::jsonb)
                       RETURNING *""",
                    UUID(req.dataset_id),
                    req.ingestion_ref,
                    req.source,
                    req.source_id,
                    req.symbol,
                    req.interval,
                    req.data_type,
                    req.requested_start,
                    req.requested_end,
                    req.on_existing,
                    replace_start,
                    replace_end,
                    json.dumps(req.metadata) if req.metadata else None,
                )
            except asyncpg.UniqueViolationError:
                raise ValueError(f"Ingestion with ref '{req.ingestion_ref}' already exists.") from None

        di = self._row_to_dataset_ingestion(row)

        new_value: dict[str, Any] = {
            "status": "PENDING",
            "ingestion_ref": di.ingestion_ref,
            "source": di.source,
            "source_id": req.source_id,
            "symbol": req.symbol,
            "interval": req.interval,
            "on_existing": di.on_existing,
        }
        for column in ("replace_start", "replace_end", "requested_start", "requested_end"):
            if row[column] is not None:
                new_value[column] = row[column].isoformat()

        await self.audit.log(
            entity_type="dataset_ingestion",
            entity_id=di.id,
            action="begin_ingestion",
            new_value=new_value,
        )

        return di

    async def complete_ingestion(self, req: CompleteDatasetIngestionRequest) -> DatasetIngestion:
        """Move an ingestion from PENDING to COMPLETED and record its write results.

        ``req.metadata``, the facts about the ingestion's source, is merged into the row's ``metadata`` and keeps
        what ``begin_ingestion`` wrote.

        The row, its ``status_change`` event and, for a replace, its ``ohlcv_replaced`` event are written in one
        transaction, so either all of them are stored or none is.
        """
        # One transaction on one connection: the row is locked before its status is checked, so two completions
        # of one ingestion cannot both pass the check, and the row and its events commit or roll back together.
        async with self.pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT * FROM dataset_ingestions WHERE ingestion_ref = $1 FOR UPDATE",
                req.ingestion_ref,
            )
            if row is None:
                raise ValueError(f"Ingestion '{req.ingestion_ref}' not found")

            current = self._row_to_dataset_ingestion(row)
            self._validate_ingestion_state_transition(current.status, "COMPLETED")

            updated = await conn.fetchrow(
                """UPDATE dataset_ingestions
                   SET status = 'COMPLETED',
                       source_providers = $2,
                       rows_ingested = $3,
                       questdb_rows = $4,
                       parquet_rows = $5,
                       value_conflicts = $6,
                       replaced = $7,
                       unchanged = $8,
                       removed = $9,
                       inserted = $10,
                       prior_content_uri = $11,
                       metadata = CASE WHEN $12::jsonb IS NULL THEN metadata
                                       ELSE COALESCE(metadata, '{}'::jsonb) || $12::jsonb END,
                       completed_at = now()
                   WHERE id = $1::uuid
                   RETURNING *""",
                UUID(current.id),
                req.source_providers,
                req.rows_ingested,
                req.questdb_rows,
                req.parquet_rows,
                req.value_conflicts,
                req.replaced,
                req.unchanged,
                req.removed,
                req.inserted,
                req.prior_content_uri,
                json.dumps(req.metadata) if req.metadata else None,
            )
            di = self._row_to_dataset_ingestion(updated)

            await self.audit.log(
                entity_type="dataset_ingestion",
                entity_id=di.id,
                action=f"status_change:{current.status}->COMPLETED",
                actor="system",
                old_value={"status": current.status},
                new_value={
                    "status": "COMPLETED",
                    "rows_ingested": req.rows_ingested,
                },
                conn=conn,
            )

            if di.on_existing == "replace":
                await self.audit.log(
                    entity_type="dataset_ingestion",
                    entity_id=di.id,
                    action="ohlcv_replaced",
                    new_value={
                        "symbol": di.symbol,
                        "interval": di.interval,
                        "replace_start": updated["replace_start"].isoformat(),
                        "replace_end": updated["replace_end"].isoformat(),
                        "replaced": req.replaced,
                        "unchanged": req.unchanged,
                        "removed": req.removed,
                        "inserted": req.inserted,
                        "prior_content_uri": req.prior_content_uri,
                    },
                    metadata={
                        "questdb_pending": req.questdb_pending,
                        "affected_dataset_version_ids": list(req.affected_dataset_version_ids),
                    },
                    conn=conn,
                )

        return di

    async def fail_ingestion(self, ingestion_ref: str, error_detail: str) -> DatasetIngestion:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM dataset_ingestions WHERE ingestion_ref = $1",
                ingestion_ref,
            )

        if row is None:
            raise ValueError(f"Ingestion '{ingestion_ref}' not found")

        current = self._row_to_dataset_ingestion(row)
        self._validate_ingestion_state_transition(current.status, "FAILED")

        async with self.pool.acquire() as conn:
            updated = await conn.fetchrow(
                """UPDATE dataset_ingestions
                   SET status = 'FAILED', error_detail = $2, completed_at = now()
                   WHERE id = $1::uuid
                   RETURNING *""",
                UUID(current.id),
                error_detail,
            )

        di = self._row_to_dataset_ingestion(updated)

        await self.audit.log(
            entity_type="dataset_ingestion",
            entity_id=di.id,
            action=f"status_change:{current.status}->FAILED",
            actor="system",
            old_value={"status": current.status},
            new_value={"status": "FAILED", "error_detail": error_detail},
        )

        return di

    # ─── Helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _validate_data_type(data_type: str) -> None:
        if data_type not in VALID_DATA_TYPES:
            raise ValueError(f"Invalid data_type '{data_type}'. Valid types: {sorted(VALID_DATA_TYPES)}.")

    @staticmethod
    def _compute_parquet_content_hash(storage_uri: str) -> str:
        """Hash the version's Parquet file; a missing or unreadable file raises."""

        return hash_file(dataset_file(storage_uri))

    @staticmethod
    def _normalize_date_range(start_date: date, end_date: date) -> tuple[datetime, datetime]:
        start_dt = datetime.combine(start_date, time.min, tzinfo=UTC)
        end_dt = datetime.combine(end_date, time(23, 59, 59), tzinfo=UTC)
        return start_dt, end_dt

    @staticmethod
    def _as_utc(value: datetime) -> datetime:
        """A datetime as UTC-aware; a naive one is read as UTC."""
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @classmethod
    def _utc_date(cls, value: datetime) -> date:
        """The UTC calendar date of a datetime; a naive one is read as UTC."""
        return cls._as_utc(value).date()

    @classmethod
    def _validate_ingest_mode(cls, req: BeginDatasetIngestionRequest) -> tuple[datetime | None, datetime | None]:
        """Refuse the mode and range the table CHECK refuses; return the replace bounds in UTC."""
        if req.on_existing not in VALID_ON_EXISTING:
            raise ValueError(f"Invalid on_existing '{req.on_existing}'. Valid modes: {sorted(VALID_ON_EXISTING)}.")
        if req.on_existing == "keep":
            if req.replace_start is not None or req.replace_end is not None:
                raise ValueError("replace_start and replace_end are set only when on_existing is 'replace'.")
            return None, None
        if req.replace_start is None or req.replace_end is None:
            raise ValueError("on_existing 'replace' needs both replace_start and replace_end.")
        if req.requested_start is not None or req.requested_end is not None:
            raise ValueError("requested_start and requested_end are set only when on_existing is 'keep'.")
        return cls._as_utc(req.replace_start), cls._as_utc(req.replace_end)

    async def _validate_ingestion_ref(self, ingestion_ref: str, dataset_id: str) -> None:
        family, status = await lookup_ingestion(self.pool, ingestion_ref)
        if family != dataset_id:
            raise ValueError(f"Ingestion ref '{ingestion_ref}' belongs to dataset '{family}', not '{dataset_id}'.")

        if status != "COMPLETED":
            raise ValueError(f"Ingestion ref '{ingestion_ref}' has status '{status}', expected 'COMPLETED'.")

    async def _check_archive_referential_guards(self, conn: asyncpg.Connection, version_id: str) -> None:
        blockers = await archive_blockers(
            conn,
            version_id,
            {
                "feature set versions": """SELECT id FROM feature_set_versions
                    WHERE dataset_version_id = $1::uuid AND status != 'ARCHIVED'
                    ORDER BY id LIMIT $2""",
                "predictions": """SELECT id FROM predictions
                    WHERE dataset_version_id = $1::uuid ORDER BY id LIMIT $2""",
                "active pipeline runs": """SELECT id FROM pipeline_runs
                    WHERE dataset_version_id = $1::uuid AND status IN ('PENDING', 'RUNNING')
                    ORDER BY id LIMIT $2""",
            },
        )
        if blockers:
            raise ValueError(f"Cannot archive dataset version '{version_id}'. Referenced by {blockers}.")

    @staticmethod
    def _validate_ingestion_state_transition(current_status: str, target_status: str) -> None:
        if current_status == "PENDING" and target_status in ("COMPLETED", "FAILED"):
            return
        raise InvalidTransitionError(
            f"Cannot transition ingestion from '{current_status}' to '{target_status}'. "
            f"Only PENDING -> COMPLETED or PENDING -> FAILED are allowed."
        )

    @staticmethod
    def _row_to_dataset(row: Any) -> Dataset:
        schema_json = row["schema_json"]
        if isinstance(schema_json, str):
            schema_json = json.loads(schema_json)

        return Dataset(
            id=str(row["id"]),
            name=row["name"],
            symbol=row["symbol"],
            data_type=row["data_type"],
            interval=row.get("interval"),
            schema_json=schema_json,
            description=row.get("description"),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _row_to_dataset_version(row: Any) -> DatasetVersion:
        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        sp = row.get("source_providers")
        if sp is not None and not isinstance(sp, list):
            sp = list(sp)
        elif sp is None:
            sp = []

        return DatasetVersion(
            id=str(row["id"]),
            dataset_id=str(row["dataset_id"]),
            version_tag=row["version_tag"],
            status=row["status"],
            start_date=str(row["start_date"]),
            end_date=str(row["end_date"]),
            row_count=row["row_count"],
            content_hash=row["content_hash"],
            storage_uri=row["storage_uri"],
            dataset_type=row["dataset_type"],
            source_providers=sp,
            ingestion_ref=row.get("ingestion_ref"),
            metadata=metadata,
            frozen_at=str(row["frozen_at"]),
        )

    @staticmethod
    def _row_to_dataset_ingestion(row: Any) -> DatasetIngestion:
        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        sp = row.get("source_providers")
        if sp is not None and not isinstance(sp, list):
            sp = list(sp)
        elif sp is None:
            sp = []

        return DatasetIngestion(
            id=str(row["id"]),
            dataset_id=str(row["dataset_id"]),
            ingestion_ref=row["ingestion_ref"],
            status=row["status"],
            source=row["source"],
            source_id=row["source_id"],
            symbol=row["symbol"],
            data_type=row["data_type"],
            interval=row.get("interval"),
            source_providers=sp,
            requested_start=str(row["requested_start"]) if row.get("requested_start") else None,
            requested_end=str(row["requested_end"]) if row.get("requested_end") else None,
            on_existing=row["on_existing"],
            replace_start=str(row["replace_start"]) if row.get("replace_start") else None,
            replace_end=str(row["replace_end"]) if row.get("replace_end") else None,
            rows_ingested=row.get("rows_ingested"),
            questdb_rows=row.get("questdb_rows"),
            parquet_rows=row.get("parquet_rows"),
            value_conflicts=row.get("value_conflicts"),
            replaced=row.get("replaced"),
            unchanged=row.get("unchanged"),
            removed=row.get("removed"),
            inserted=row.get("inserted"),
            prior_content_uri=row.get("prior_content_uri"),
            error_detail=row.get("error_detail"),
            metadata=metadata,
            created_at=str(row["created_at"]),
            completed_at=str(row["completed_at"]) if row.get("completed_at") else None,
        )
