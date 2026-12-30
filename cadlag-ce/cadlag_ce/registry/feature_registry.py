# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Feature set registry with lifecycle management."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import asyncpg
import structlog

from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.core.user_code import storable
from cadlag_ce.registry.dataset_registry import archive_blockers
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

logger = structlog.get_logger(__name__)

FEATURE_VERSION_STATUSES = frozenset({"PENDING", "MATERIALIZING", "MATERIALIZED", "STALE", "FAILED", "ARCHIVED"})

FEATURE_TRANSITIONS: dict[tuple[str, str], str] = {
    ("PENDING", "MATERIALIZING"): "auto",
    ("MATERIALIZING", "MATERIALIZED"): "auto",
    ("MATERIALIZING", "FAILED"): "auto",
    ("MATERIALIZED", "STALE"): "manual",
    ("MATERIALIZED", "ARCHIVED"): "manual",
    ("STALE", "ARCHIVED"): "manual",
    ("FAILED", "ARCHIVED"): "manual",
}


@dataclass(frozen=True)
class TransitionMeta:
    trigger: str
    transition_type: str


FEATURE_FSM: dict[tuple[str, str], TransitionMeta] = {
    ("PENDING", "MATERIALIZING"): TransitionMeta(trigger="start_materialization", transition_type="auto"),
    ("MATERIALIZING", "MATERIALIZED"): TransitionMeta(trigger="materialization_success", transition_type="auto"),
    ("MATERIALIZING", "FAILED"): TransitionMeta(trigger="materialization_error", transition_type="auto"),
    ("MATERIALIZED", "STALE"): TransitionMeta(trigger="upstream_invalidated", transition_type="manual"),
    ("MATERIALIZED", "ARCHIVED"): TransitionMeta(trigger="user_archive", transition_type="manual"),
    ("STALE", "ARCHIVED"): TransitionMeta(trigger="user_archive", transition_type="manual"),
    ("FAILED", "ARCHIVED"): TransitionMeta(trigger="user_archive", transition_type="manual"),
}


@dataclass
class FeatureSetDefinition:
    id: str
    name: str
    feature_config: dict[str, Any]
    feature_lookback: int
    description: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


@dataclass
class FeatureSetVersion:
    id: str
    definition_id: str
    dataset_version_id: str
    version_tag: str
    status: str
    feature_schema: dict[str, Any] | None = None
    row_count: int | None = None
    content_hash: str | None = None
    storage_uri: str | None = None
    materialized_at: str | None = None
    metadata: dict[str, Any] | None = None
    status_reason: str | None = None
    created_at: str | None = None


@dataclass
class RegisterFeatureSetRequest:
    name: str
    feature_config: dict[str, Any]
    feature_lookback: int = 0
    description: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class CreateFeatureSetVersionRequest:
    definition_id: str
    dataset_version_id: str
    version_tag: str | None = None
    feature_schema: dict[str, Any] | None = None
    storage_uri: str | None = None
    row_count: int | None = None
    content_hash: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class FeatureVersionFilters:
    definition_id: str | None = None
    status: str | None = None


class FeatureRegistry:
    """Registry for feature set definition and version lifecycle management."""

    def __init__(self, pool: asyncpg.Pool, audit: Any) -> None:
        self.pool = pool
        self.audit = audit

    async def register_definition(self, req: RegisterFeatureSetRequest) -> FeatureSetDefinition:
        from cadlag_sdk.features import FeatureConfig, feature_config_hash

        validated_config = FeatureConfig.model_validate(req.feature_config)
        feature_config = validated_config.model_dump(mode="json")
        feature_hash = feature_config_hash(validated_config)
        feature_config["extras"] = feature_config.get("extras", {})
        feature_config["extras"]["feature_hash"] = feature_hash

        async with self.pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """INSERT INTO feature_set_definitions
                       (name, description, feature_config, feature_lookback)
                       VALUES ($1, $2, $3::jsonb, $4)
                       RETURNING *""",
                    req.name,
                    req.description,
                    json.dumps(feature_config),
                    req.feature_lookback,
                )
            except asyncpg.UniqueViolationError as exc:
                if exc.constraint_name != "feature_set_definitions_name_key":
                    raise
                raise ConflictError(f"Feature set name '{req.name}' already exists.") from exc

        fsd = self._row_to_definition(row)

        await self.audit.log(
            entity_type="feature_set_definition",
            entity_id=fsd.id,
            action="register",
            new_value={"name": fsd.name, "feature_hash": feature_hash},
        )

        return fsd

    async def get_definition(self, definition_id: str) -> FeatureSetDefinition:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM feature_set_definitions WHERE id = $1::uuid",
                UUID(definition_id),
            )
        if row is None:
            raise ValueError(f"Feature set definition '{definition_id}' not found")
        return self._row_to_definition(row)

    async def list_definitions(self, limit: int = 50, offset: int = 0) -> list[FeatureSetDefinition]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM feature_set_definitions ORDER BY created_at DESC LIMIT $1 OFFSET $2",
                limit,
                offset,
            )
        return [self._row_to_definition(r) for r in rows]

    async def create_version(self, req: CreateFeatureSetVersionRequest) -> FeatureSetVersion:
        definition = await self.get_definition(req.definition_id)
        _ = definition
        version_tag = req.version_tag or f"feat-{uuid4().hex[:8]}"

        async with self.pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """INSERT INTO feature_set_versions
                       (definition_id, dataset_version_id, version_tag, status,
                        feature_schema, storage_uri, row_count, content_hash, metadata)
                       VALUES ($1::uuid, $2::uuid, $3, 'PENDING',
                               $4::jsonb, $5, $6, $7, $8::jsonb)
                       RETURNING *""",
                    UUID(req.definition_id),
                    UUID(req.dataset_version_id),
                    version_tag,
                    json.dumps(req.feature_schema) if req.feature_schema else None,
                    req.storage_uri,
                    req.row_count,
                    req.content_hash,
                    json.dumps(req.metadata) if req.metadata else None,
                )
            except asyncpg.UniqueViolationError as exc:
                if exc.constraint_name != "feature_set_versions_definition_id_version_tag_key":
                    raise
                raise ConflictError(
                    f"Feature set '{req.definition_id}' already has a version with version_tag '{version_tag}'."
                ) from exc
            except asyncpg.ForeignKeyViolationError:
                raise ValueError(f"dataset_version_id '{req.dataset_version_id}' does not exist.") from None

        fsv = self._row_to_version(row)

        await self.audit.log(
            entity_type="feature_set_version",
            entity_id=fsv.id,
            action="create_version",
            new_value={"status": fsv.status, "version_tag": fsv.version_tag},
        )

        return fsv

    async def update_status(self, version_id: str, new_status: str, **fields: Any) -> FeatureSetVersion:
        """Move a feature set version to ``new_status`` along the lifecycle table.

        The transition to ``MATERIALIZED`` stores a given ``feature_schema``, ``storage_uri``,
        ``row_count`` and ``content_hash`` with the status change, and merges a given ``metadata``
        mapping over the stored metadata: a given key replaces the stored key of that name, and every
        other stored key stays. A ``metadata`` left out or ``None`` leaves the stored metadata as it is,
        and any other value that is not a mapping raises ``ValueError``. The transition to ``FAILED``
        requires ``status_reason``, the error that failed the build, and stores it; no other transition
        takes it, and ``ARCHIVED`` keeps it. ``ARCHIVED`` is refused while a prediction, or a label set
        version that is not archived, refers to the version. When another update changes the version's
        status first, this one is refused and writes nothing.
        """
        current = await self._get_version(version_id)
        self._validate_transition(current.status, new_status)
        if new_status == "FAILED":
            reason = fields.get("status_reason")
            if not isinstance(reason, str) or not reason:
                raise ValueError("The transition to 'FAILED' requires a status_reason, a text that is not empty.")
        elif "status_reason" in fields:
            raise ValueError(f"The transition to '{new_status}' takes no status_reason.")

        metadata = fields.get("metadata") if new_status == "MATERIALIZED" else None
        if metadata is not None and not isinstance(metadata, Mapping):
            raise ValueError(f"metadata must be a mapping, got {type(metadata).__name__}.")

        if new_status == "ARCHIVED":
            await self._check_archive_referential_guards(version_id)

        update_fields: list[str] = ["status = $2"]
        update_params: list[Any] = [UUID(version_id), new_status]
        idx = 3

        if new_status == "MATERIALIZED":
            transitional_fields = {"feature_schema", "storage_uri", "row_count", "content_hash"}
            for key in transitional_fields:
                if key in fields:
                    val = fields[key]
                    if key == "feature_schema":
                        update_fields.append(f"{key} = ${idx}::jsonb")
                        update_params.append(json.dumps(val) if isinstance(val, dict) else val)
                    else:
                        update_fields.append(f"{key} = ${idx}")
                        update_params.append(val)
                    idx += 1

            if metadata is not None:
                update_fields.append(f"metadata = COALESCE(metadata, '{{}}'::jsonb) || ${idx}::jsonb")
                update_params.append(json.dumps(dict(metadata)))
                idx += 1

            if "materialized_at" not in update_fields:
                update_fields.append("materialized_at = now()")
        elif new_status == "FAILED":
            update_fields.append(f"status_reason = ${idx}")
            update_params.append(storable(fields["status_reason"]))

        # The update applies only to the status validated above, so of two overlapping updates the first one stands.
        update_params.append(current.status)
        set_clause = ", ".join(update_fields)
        query = (
            f"UPDATE feature_set_versions SET {set_clause} "
            f"WHERE id = $1::uuid AND status = ${len(update_params)} RETURNING *"
        )

        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(query, *update_params)
        if row is None:
            latest = await self._get_version(version_id)
            raise InvalidTransitionError(
                f"Transition '{current.status}' -> '{new_status}' was not applied: another update set feature set "
                f"version '{version_id}' to '{latest.status}' first."
            )

        fsv = self._row_to_version(row)

        await self.audit.log(
            entity_type="feature_set_version",
            entity_id=fsv.id,
            action=f"status_change:{current.status}->{new_status}",
            actor="system",
            old_value={"status": current.status},
            new_value={"status": new_status},
        )

        return fsv

    async def resolve_version(self, version_id: str) -> FeatureSetVersion:
        return await self._get_version(version_id)

    async def list_versions(
        self,
        definition_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
        dataset_version_id: str | None = None,
    ) -> list[FeatureSetVersion]:
        """Return a page of feature set versions, newest first.

        ``definition_id``, ``dataset_version_id`` and ``status`` each keep only the versions that match.
        Without a ``status``, failed and archived versions are left out. Versions created at the same time
        keep one sequence, so successive pages hold each version once.
        """
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if definition_id is not None:
            conditions.append(f"definition_id = ${idx}::uuid")
            params.append(UUID(definition_id))
            idx += 1
        if dataset_version_id is not None:
            conditions.append(f"dataset_version_id = ${idx}::uuid")
            params.append(UUID(dataset_version_id))
            idx += 1
        if status is not None:
            conditions.append(f"status = ${idx}")
            params.append(status)
            idx += 1
        else:
            conditions.append("status NOT IN ('FAILED', 'ARCHIVED')")

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = (
            f"SELECT * FROM feature_set_versions {where_clause} "
            f"ORDER BY created_at DESC, id DESC LIMIT ${idx} OFFSET ${idx + 1}"
        )
        params.extend([limit, offset])

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        return [self._row_to_version(r) for r in rows]

    async def update_definition_lookback(self, definition_id: str, feature_lookback: int) -> bool:
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                """UPDATE feature_set_definitions
                   SET feature_lookback = $1, updated_at = now()
                   WHERE id = $2::uuid AND feature_lookback = 0""",
                feature_lookback,
                UUID(definition_id),
            )
        updated: bool = result.endswith("1")
        if updated:
            await self.audit.log(
                entity_type="feature_set_definition",
                entity_id=definition_id,
                action="update_lookback",
                new_value={"feature_lookback": feature_lookback},
            )
        return updated

    async def _get_version(self, version_id: str) -> FeatureSetVersion:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM feature_set_versions WHERE id = $1::uuid",
                UUID(version_id),
            )
        if row is None:
            raise ValueError(f"Feature set version '{version_id}' not found")
        return self._row_to_version(row)

    @staticmethod
    def _validate_transition(from_status: str, to_status: str) -> None:
        if (from_status, to_status) not in FEATURE_TRANSITIONS:
            raise InvalidTransitionError(
                f"Transition '{from_status}' -> '{to_status}' is not allowed. "
                f"Canonical FSM permits: {sorted(FEATURE_TRANSITIONS.keys())}."
            )

    async def _check_archive_referential_guards(self, version_id: str) -> None:
        async with self.pool.acquire() as conn:
            blockers = await archive_blockers(
                conn,
                version_id,
                {
                    "predictions": """SELECT id FROM predictions
                        WHERE feature_set_version_id = $1::uuid ORDER BY id LIMIT $2""",
                    "label set versions": """SELECT id, version_tag, status FROM label_set_versions
                        WHERE feature_set_version_id = $1::uuid AND status != 'ARCHIVED'
                        ORDER BY created_at, id LIMIT $2""",
                },
            )
            if blockers:
                raise ValueError(f"Cannot archive feature set version '{version_id}'. Referenced by {blockers}.")

    @staticmethod
    def _row_to_definition(row: Any) -> FeatureSetDefinition:
        feature_config = row["feature_config"]
        if isinstance(feature_config, str):
            feature_config = json.loads(feature_config)

        return FeatureSetDefinition(
            id=str(row["id"]),
            name=row["name"],
            feature_config=feature_config,
            feature_lookback=row["feature_lookback"],
            description=row.get("description"),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    @staticmethod
    def _row_to_version(row: Any) -> FeatureSetVersion:
        feature_schema = row.get("feature_schema")
        if isinstance(feature_schema, str):
            feature_schema = json.loads(feature_schema)

        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return FeatureSetVersion(
            id=str(row["id"]),
            definition_id=str(row["definition_id"]),
            dataset_version_id=str(row["dataset_version_id"]),
            version_tag=row["version_tag"],
            status=row["status"],
            feature_schema=feature_schema,
            row_count=row.get("row_count"),
            content_hash=row.get("content_hash"),
            storage_uri=row.get("storage_uri"),
            materialized_at=str(row["materialized_at"]) if row.get("materialized_at") else None,
            metadata=metadata,
            status_reason=row.get("status_reason"),
            created_at=str(row["created_at"]),
        )
