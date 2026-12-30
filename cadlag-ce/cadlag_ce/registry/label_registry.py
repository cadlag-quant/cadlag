# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.




"""Label set registry: definitions, source snapshots, label versions with their lifecycle and archive guard, and verify."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID

import asyncpg
import numpy as np
import polars as pl
import structlog

from cadlag_ce.core.exceptions import ConflictError
from cadlag_ce.core.user_code import storable
from cadlag_ce.registry.strategy_registry import InvalidTransitionError
from cadlag_sdk.labels import LabelSchema, LabelSpec

if TYPE_CHECKING:
    from collections.abc import Mapping

    from cadlag_ce.data.label_store import LabelStore

logger = structlog.get_logger(__name__)

_FLOAT_REL_TOL = 1e-9
_FLOAT_ABS_TOL = 1e-12

LABEL_VERSION_STATUSES = frozenset({"PENDING", "MATERIALIZING", "MATERIALIZED", "STALE", "FAILED", "ARCHIVED"})

LABEL_TRANSITIONS = frozenset(
    {
        ("PENDING", "MATERIALIZING"),
        ("MATERIALIZING", "MATERIALIZED"),
        ("MATERIALIZING", "FAILED"),
        ("MATERIALIZED", "STALE"),
        ("MATERIALIZED", "ARCHIVED"),
        ("STALE", "ARCHIVED"),
        ("FAILED", "ARCHIVED"),
    }
)

_MATERIALIZED_REQUIRED = ("row_count", "sample_count", "content_hash", "storage_uri")
_MATERIALIZED_FIELDS = (*_MATERIALIZED_REQUIRED, "metadata")

_PLATFORM_PACKAGES = frozenset({"cadlag_ce", "cadlag_sdk", "cadlag_pro"})
_SNAPSHOT_KIND = "label_builder"
_LABEL_CONFIG_KEYS = frozenset({"builder", "params"})


@dataclass
class SourceSnapshot:
    """The stored source text of a user label builder module, bound to one import path and version."""

    id: str
    kind: str
    import_path: str
    version: str
    source_sha256: str
    source_text: str
    created_at: str | None = None


@dataclass
class LabelSetDefinition:
    """The immutable record of one label specification."""

    id: str
    name: str
    label_config: dict[str, Any]
    builder_version: str
    label_schema: dict[str, Any]
    spec_hash: str
    source_snapshot_id: str | None = None
    created_at: str | None = None


@dataclass
class LabelSetVersion:
    """One materialized label file, computed from one feature set version."""

    id: str
    definition_id: str
    feature_set_version_id: str
    version_tag: str
    status: str = "PENDING"
    row_count: int | None = None
    sample_count: int | None = None
    content_hash: str | None = None
    storage_uri: str | None = None
    materialized_at: str | None = None
    metadata: dict[str, Any] | None = None
    status_reason: str | None = None
    created_at: str | None = None


@dataclass
class RegisterLabelSetRequest:
    """A label set specification to resolve or create; ``spec_hash`` is derived by the registry."""

    name: str
    label_config: dict[str, Any]
    builder_version: str
    label_schema: dict[str, Any]
    source_sha256: str | None = None
    source_text: str | None = None


@dataclass
class CreateLabelSetVersionRequest:
    """A new label set version of one definition, computed from one feature set version."""

    definition_id: str
    feature_set_version_id: str
    version_tag: str
    row_count: int | None = None
    sample_count: int | None = None
    content_hash: str | None = None
    storage_uri: str | None = None
    metadata: dict[str, Any] | None = None


def _canonical_json(value: Any) -> str:
    """Return the canonical JSON text: sorted keys, no whitespace, non-ASCII kept, no NaN or infinity."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _spec_hash(builder: str, builder_version: str, params: Mapping[str, Any], label_schema: LabelSchema) -> str:
    """Return the lowercase hex SHA-256 of the canonical JSON of one label specification."""
    payload = _canonical_json(
        {
            "builder": builder,
            "builder_version": builder_version,
            "params": params,
            "label_schema": label_schema.model_dump(mode="json"),
        }
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_platform_builder(import_path: str) -> bool:
    """Return whether the builder's module sits in a Cadlag platform package."""
    module = import_path.partition(":")[0]
    return module.split(".", maxsplit=1)[0] in _PLATFORM_PACKAGES


@dataclass(frozen=True)
class _Spec:
    """A validated registration request in the form the identity rules compare."""

    name: str
    builder: str
    builder_version: str
    params: dict[str, Any]
    label_schema: dict[str, Any]
    spec_hash: str
    source_sha256: str | None
    source_text: str | None

    @property
    def is_user_builder(self) -> bool:
        return self.source_text is not None

    def fields(self) -> dict[str, str]:
        """Return the four identity fields in canonical JSON, keyed by name."""
        return {
            "builder": _canonical_json(self.builder),
            "builder_version": _canonical_json(self.builder_version),
            "params": _canonical_json(self.params),
            "label_schema": _canonical_json(self.label_schema),
        }


def _json_value(value: Any) -> Any:
    if isinstance(value, str):
        return json.loads(value)
    return value


def _row_to_snapshot(row: Any) -> SourceSnapshot:
    return SourceSnapshot(
        id=str(row["id"]),
        kind=row["kind"],
        import_path=row["import_path"],
        version=row["version"],
        source_sha256=row["source_sha256"],
        source_text=row["source_text"],
        created_at=str(row["created_at"]),
    )


def _row_to_definition(row: Any) -> LabelSetDefinition:
    return LabelSetDefinition(
        id=str(row["id"]),
        name=row["name"],
        label_config=_json_value(row["label_config"]),
        builder_version=row["builder_version"],
        label_schema=_json_value(row["label_schema"]),
        spec_hash=row["spec_hash"],
        source_snapshot_id=str(row["source_snapshot_id"]) if row["source_snapshot_id"] else None,
        created_at=str(row["created_at"]),
    )


def _row_to_version(row: Any) -> LabelSetVersion:
    metadata = _json_value(row["metadata"])
    return LabelSetVersion(
        id=str(row["id"]),
        definition_id=str(row["definition_id"]),
        feature_set_version_id=str(row["feature_set_version_id"]),
        version_tag=row["version_tag"],
        status=row["status"],
        row_count=row["row_count"],
        sample_count=row["sample_count"],
        content_hash=row["content_hash"],
        storage_uri=row["storage_uri"],
        materialized_at=str(row["materialized_at"]) if row["materialized_at"] else None,
        metadata=metadata,
        status_reason=row["status_reason"],
        created_at=str(row["created_at"]),
    )


def _label_series(frame: pl.DataFrame, name: str) -> pl.Series:
    """Return column *name* of *frame* as ``Float64`` with NaN as null; a missing column is all null."""
    if name not in frame.columns:
        return pl.Series(name, [None] * frame.height, dtype=pl.Float64)
    return frame[name].cast(pl.Float64).fill_nan(None)


def _compare_labels(stored: pl.DataFrame, recomputed: pl.DataFrame, label_schema: LabelSchema) -> dict[str, Any]:
    """Compare a stored label frame with its recomputation, column by column, on the stored timestamps.

    Both frames hold ``timestamp`` and the label columns. Their values are read as ``Float64``, so
    an ``Int64`` and a ``Float64`` column compare by value. A stored timestamp the recomputation
    lacks compares as null in every column, and so does a schema column that is missing from
    either frame. A ``float`` pair matches within ``math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)``,
    so an infinite value matches only an equal one; ``class`` values and the positions of nulls must
    match exactly. ``max_abs_diff`` is the largest finite absolute difference over rows where both
    ``float`` values are non-null (``0.0`` when there is none), and ``None`` for a ``class`` column.
    """
    names = [column.name for column in label_schema.columns]
    stored_side = pl.DataFrame({"timestamp": stored["timestamp"]}).with_columns(
        [_label_series(stored, name).alias(f"{name}__stored") for name in names]
    )
    recomputed_side = pl.DataFrame({"timestamp": recomputed["timestamp"]}).with_columns(
        [_label_series(recomputed, name).alias(f"{name}__recomputed") for name in names]
    )
    joined = stored_side.join(recomputed_side, on="timestamp", how="left")
    columns: dict[str, dict[str, Any]] = {}
    for column in label_schema.columns:
        left, right = joined[f"{column.name}__stored"], joined[f"{column.name}__recomputed"]
        null_left = left.is_null().to_numpy()
        null_right = right.is_null().to_numpy()
        both = ~null_left & ~null_right
        a = left.fill_null(0.0).to_numpy()
        b = right.fill_null(0.0).to_numpy()
        max_abs_diff: float | None
        if column.type == "float":
            with np.errstate(invalid="ignore", over="ignore"):
                diff = np.abs(a - b)
                tolerance = np.maximum(_FLOAT_REL_TOL * np.maximum(np.abs(a), np.abs(b)), _FLOAT_ABS_TOL)
                finite = np.isfinite(a) & np.isfinite(b)
                close = (a == b) | (finite & (diff <= tolerance))
            value_differs = both & ~close
            compared = diff[both & np.isfinite(diff)]
            max_abs_diff = float(compared.max()) if compared.size else 0.0
        else:
            value_differs = both & (a != b)
            max_abs_diff = None
        differing = int(np.count_nonzero((null_left != null_right) | value_differs))
        columns[column.name] = {"differing_rows": differing, "max_abs_diff": max_abs_diff}
    return {"match": all(c["differing_rows"] == 0 for c in columns.values()), "columns": columns}


def _replay(
    store: LabelStore, feature_uri: str, label_uri: str, spec: LabelSpec, schema: LabelSchema, builder_version: str
) -> dict[str, Any]:
    """Recompute, load and compare one label version; runs in a worker thread.

    A user builder's replay runs whole in a new child process, which imports the builder afresh.

    Raises:
        ValueError: If the installed builder's ``version`` is not ``builder_version``, naming both.
            Nothing is recomputed then. A user builder's failure is a ``LabelBuildError``, a ``ValueError``.
    """
    from cadlag_ce.data.label_store import (
        LABEL_BUILD_TIMEOUT_SECONDS,
        is_user_label_builder,
        run_user_label_builder,
    )

    if not is_user_label_builder(spec.builder):
        return _replay_here(store, feature_uri, label_uri, spec, schema, builder_version)
    return cast(
        "dict[str, Any]",
        run_user_label_builder(
            spec.builder,
            "cadlag_ce.registry.label_registry:_replay_in_child",
            {
                "labels_root": store.labels_root,
                "feature_uri": feature_uri,
                "label_uri": label_uri,
                "spec": spec.model_dump(mode="json"),
                "schema": schema.model_dump(mode="json"),
                "builder_version": builder_version,
            },
            timeout=LABEL_BUILD_TIMEOUT_SECONDS,
        ),
    )


def _replay_here(
    store: LabelStore, feature_uri: str, label_uri: str, spec: LabelSpec, schema: LabelSchema, builder_version: str
) -> dict[str, Any]:
    from cadlag_ce.data.label_store import resolve_label_builder

    installed = resolve_label_builder(spec.builder).version
    if installed != builder_version:
        raise ValueError(
            f"label builder {spec.builder!r} is version {installed!r} here, and these labels were built with "
            f"version {builder_version!r}; verify recomputes only with the builder version that built them"
        )
    recomputed = store.recompute(feature_uri, spec)
    stored = store.load(label_uri)
    return _compare_labels(stored, recomputed, schema)


def _replay_in_child(payload: dict[str, Any]) -> dict[str, Any]:
    from cadlag_ce.data.label_store import LabelStore

    return _replay_here(
        LabelStore(payload["labels_root"]),
        payload["feature_uri"],
        payload["label_uri"],
        LabelSpec.model_validate(payload["spec"]),
        LabelSchema.model_validate(payload["schema"]),
        payload["builder_version"],
    )


class LabelRegistry:
    """Registry for label set definitions, their source snapshots and label versions."""

    def __init__(self, pool: asyncpg.Pool, audit: Any, label_store: LabelStore | None = None) -> None:
        self.pool = pool
        self.audit = audit
        self.label_store = label_store

    # ── definitions ─────────────────────────────────────────────────────────

    async def register_or_resolve_definition(self, req: RegisterLabelSetRequest) -> LabelSetDefinition:
        """Resolve the definition named ``req.name``, or create it with its source snapshot.

        An existing name resolves only when the builder, builder version, params and label
        schema are all equal; otherwise a ``ConflictError`` names the fields that differ. A user
        builder's source text is bound to its import path and version; a different text for a
        bound pair is refused whatever the label set name. A refused request writes nothing.
        """
        spec = self._validate_request(req)
        async with self.pool.acquire() as conn, conn.transaction():
            snapshot = await self._bind_snapshot(conn, spec, write=True)
            row = await conn.fetchrow(
                """INSERT INTO label_set_definitions
                   (name, label_config, builder_version, label_schema, spec_hash, source_snapshot_id)
                   VALUES ($1, $2::jsonb, $3, $4::jsonb, $5, $6::uuid)
                   ON CONFLICT (name) DO NOTHING
                   RETURNING *""",
                spec.name,
                _canonical_json({"builder": spec.builder, "params": spec.params}),
                spec.builder_version,
                _canonical_json(spec.label_schema),
                spec.spec_hash,
                snapshot["id"] if snapshot is not None else None,
            )
            if row is not None:
                definition = _row_to_definition(row)
                await self.audit.log(
                    entity_type="label_set_definition",
                    entity_id=definition.id,
                    action="register",
                    new_value={"name": definition.name, "spec_hash": definition.spec_hash},
                    conn=conn,
                )
                return definition
            existing = await conn.fetchrow("SELECT * FROM label_set_definitions WHERE name = $1", spec.name)
            if existing is None:
                raise ConflictError(f"Label set definition '{spec.name}' changed during registration; retry.")
            self._compare_definition(existing, spec)
            return _row_to_definition(existing)

    async def check_definition(self, req: RegisterLabelSetRequest) -> None:
        """Check ``req`` against the stored snapshot and definition rules and write nothing.

        It applies the same validation, source snapshot binding and definition identity rules as
        ``register_or_resolve_definition`` and raises the same refusals, but stores no snapshot,
        definition or audit event.
        """
        spec = self._validate_request(req)
        async with self.pool.acquire() as conn:
            await self._bind_snapshot(conn, spec, write=False)
            existing = await conn.fetchrow("SELECT * FROM label_set_definitions WHERE name = $1", spec.name)
            if existing is not None:
                self._compare_definition(existing, spec)

    async def get_definition(self, definition_id: str) -> LabelSetDefinition:
        """Return the definition with the given ID."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM label_set_definitions WHERE id = $1::uuid", UUID(definition_id))
        if row is None:
            raise ValueError(f"Label set definition '{definition_id}' not found")
        return _row_to_definition(row)

    async def list_definitions(self, limit: int = 50, offset: int = 0) -> list[LabelSetDefinition]:
        """Return definitions, newest first."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM label_set_definitions ORDER BY created_at DESC, id DESC LIMIT $1 OFFSET $2",
                limit,
                offset,
            )
        return [_row_to_definition(r) for r in rows]

    async def get_source(self, definition_id: str) -> SourceSnapshot | None:
        """Return the definition's stored source snapshot, or ``None`` for a platform builder."""
        definition = await self.get_definition(definition_id)
        if definition.source_snapshot_id is None:
            return None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM source_snapshots WHERE id = $1::uuid", UUID(definition.source_snapshot_id)
            )
        return _row_to_snapshot(row) if row is not None else None

    # ── versions ────────────────────────────────────────────────────────────

    async def create_version(self, req: CreateLabelSetVersionRequest) -> LabelSetVersion:
        """Insert a ``PENDING`` label set version with the caller's ``version_tag``.

        A version is never reused: each call inserts a new row. A tag already used by the
        definition raises ``ConflictError``; an unknown definition or feature set version
        raises ``ValueError`` naming it.
        """
        if not isinstance(req.version_tag, str) or not req.version_tag:
            raise ValueError("version_tag must be a non-empty string")
        definition_id, feature_id = UUID(req.definition_id), UUID(req.feature_set_version_id)
        async with self.pool.acquire() as conn, conn.transaction():
            try:
                row = await conn.fetchrow(
                    """INSERT INTO label_set_versions
                       (definition_id, feature_set_version_id, version_tag, status,
                        row_count, sample_count, content_hash, storage_uri, metadata)
                       VALUES ($1::uuid, $2::uuid, $3, 'PENDING', $4, $5, $6, $7, $8::jsonb)
                       RETURNING *""",
                    definition_id,
                    feature_id,
                    req.version_tag,
                    req.row_count,
                    req.sample_count,
                    req.content_hash,
                    req.storage_uri,
                    json.dumps(req.metadata) if req.metadata is not None else None,
                )
            except asyncpg.UniqueViolationError:
                raise ConflictError(
                    f"Label set definition '{req.definition_id}' already has a version tagged '{req.version_tag}'."
                ) from None
            except asyncpg.ForeignKeyViolationError as exc:
                if "definition_id" in (exc.constraint_name or ""):
                    raise ValueError(f"Label set definition '{req.definition_id}' does not exist.") from None
                raise ValueError(f"Feature set version '{req.feature_set_version_id}' does not exist.") from None
            version = _row_to_version(row)
            await self.audit.log(
                entity_type="label_set_version",
                entity_id=version.id,
                action="create_version",
                new_value={"status": version.status, "version_tag": version.version_tag},
                conn=conn,
            )
        return version

    async def update_status(self, version_id: str, new_status: str, **fields: Any) -> LabelSetVersion:
        """Move a label set version to ``new_status`` along the lifecycle table.

        The transition to ``MATERIALIZED`` requires ``row_count``, ``sample_count``,
        ``content_hash`` and ``storage_uri`` and takes an optional ``metadata``; they are stored
        with the status change. The transition to ``FAILED`` requires ``status_reason``, the error
        that failed the build, and stores it; ``ARCHIVED`` keeps it. No other transition takes fields.
        ``ARCHIVED`` is refused while a model that is not ``RETIRED`` lists the version.
        """
        async with self.pool.acquire() as conn, conn.transaction():
            current = await conn.fetchrow(
                "SELECT * FROM label_set_versions WHERE id = $1::uuid FOR UPDATE", UUID(version_id)
            )
            if current is None:
                raise ValueError(f"Label set version '{version_id}' not found")
            old_status: str = current["status"]
            self._validate_transition(old_status, new_status)
            self._validate_fields(new_status, fields)
            if new_status == "ARCHIVED":
                await self._check_archive_guard(conn, str(UUID(version_id)))

            if new_status == "MATERIALIZED":
                row = await conn.fetchrow(
                    """UPDATE label_set_versions
                       SET status = $2, row_count = $3, sample_count = $4, content_hash = $5,
                           storage_uri = $6, metadata = $7::jsonb, materialized_at = now()
                       WHERE id = $1::uuid
                       RETURNING *""",
                    UUID(version_id),
                    new_status,
                    fields["row_count"],
                    fields["sample_count"],
                    fields["content_hash"],
                    fields["storage_uri"],
                    json.dumps(fields["metadata"]) if fields.get("metadata") is not None else None,
                )
            elif new_status == "FAILED":
                row = await conn.fetchrow(
                    """UPDATE label_set_versions SET status = $2, status_reason = $3
                       WHERE id = $1::uuid
                       RETURNING *""",
                    UUID(version_id),
                    new_status,
                    storable(fields["status_reason"]),
                )
            else:
                row = await conn.fetchrow(
                    "UPDATE label_set_versions SET status = $2 WHERE id = $1::uuid RETURNING *",
                    UUID(version_id),
                    new_status,
                )
            version = _row_to_version(row)
            await self.audit.log(
                entity_type="label_set_version",
                entity_id=version.id,
                action=f"status_change:{old_status}->{new_status}",
                old_value={"status": old_status},
                new_value={"status": new_status},
                conn=conn,
            )
        return version

    async def resolve_version(self, version_id: str) -> LabelSetVersion:
        """Return the label set version with the given ID."""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM label_set_versions WHERE id = $1::uuid", UUID(version_id))
        if row is None:
            raise ValueError(f"Label set version '{version_id}' not found")
        return _row_to_version(row)

    async def list_versions(
        self,
        definition_id: str | None = None,
        feature_set_version_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[LabelSetVersion]:
        """Return label set versions, newest first; ``ARCHIVED`` ones only when ``status`` names it."""
        conditions: list[str] = []
        params: list[Any] = []
        if definition_id is not None:
            params.append(UUID(definition_id))
            conditions.append(f"definition_id = ${len(params)}::uuid")
        if feature_set_version_id is not None:
            params.append(UUID(feature_set_version_id))
            conditions.append(f"feature_set_version_id = ${len(params)}::uuid")
        if status is not None:
            params.append(status)
            conditions.append(f"status = ${len(params)}")
        else:
            conditions.append("status <> 'ARCHIVED'")
        params.extend([limit, offset])
        query = (
            f"SELECT * FROM label_set_versions WHERE {' AND '.join(conditions)} "
            f"ORDER BY created_at DESC, id DESC LIMIT ${len(params) - 1} OFFSET ${len(params)}"
        )
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return [_row_to_version(r) for r in rows]

    async def verify(self, version_id: str) -> dict[str, Any]:
        """Recompute a stored label version with the installed builder and compare it with the stored file.

        Returns ``{"match": bool, "columns": {column: {"differing_rows": int, "max_abs_diff":
        float | None}}}``. It changes no status and writes one ``VERIFIED`` audit event. The
        recomputation runs user builder code, so it runs in a worker thread.

        Raises ``ValueError`` before any recomputation when the installed builder's ``version`` differs
        from the definition's ``builder_version``.
        """
        if self.label_store is None:
            raise RuntimeError("verify needs a label store, and none was injected into the label registry")
        version = await self.resolve_version(version_id)
        if not version.storage_uri:
            raise ValueError(
                f"Label set version '{version_id}' has no stored label file; its status is '{version.status}'"
            )
        definition = await self.get_definition(version.definition_id)
        async with self.pool.acquire() as conn:
            feature_uri = await conn.fetchval(
                "SELECT storage_uri FROM feature_set_versions WHERE id = $1::uuid",
                UUID(version.feature_set_version_id),
            )
        if not feature_uri:
            raise ValueError(f"Feature set version '{version.feature_set_version_id}' has no stored feature file")
        spec = LabelSpec(
            name=definition.name,
            builder=definition.label_config["builder"],
            params=definition.label_config["params"],
        )
        result = await asyncio.to_thread(
            _replay,
            self.label_store,
            feature_uri,
            version.storage_uri,
            spec,
            LabelSchema.model_validate(definition.label_schema),
            definition.builder_version,
        )
        await self.audit.log(
            entity_type="label_set_version",
            entity_id=version.id,
            action="VERIFIED",
            new_value=result,
        )
        return result

    @staticmethod
    def _validate_transition(from_status: str, to_status: str) -> None:
        if (from_status, to_status) not in LABEL_TRANSITIONS:
            allowed = sorted(to for frm, to in LABEL_TRANSITIONS if frm == from_status)
            raise InvalidTransitionError(
                f"Transition '{from_status}' -> '{to_status}' is not allowed. "
                f"From '{from_status}' the allowed targets are: {allowed}."
            )

    @staticmethod
    def _validate_fields(new_status: str, fields: dict[str, Any]) -> None:
        if new_status == "FAILED":
            unknown = sorted(set(fields) - {"status_reason"})
            if unknown:
                raise ValueError(f"Unknown fields for the transition to 'FAILED': {unknown}.")
            reason = fields.get("status_reason")
            if not isinstance(reason, str) or not reason:
                raise ValueError("The transition to 'FAILED' requires a status_reason, a text that is not empty.")
            return
        if new_status != "MATERIALIZED":
            if fields:
                raise ValueError(f"The transition to '{new_status}' takes no fields; got {sorted(fields)}.")
            return
        unknown = sorted(set(fields) - set(_MATERIALIZED_FIELDS))
        if unknown:
            raise ValueError(f"Unknown fields for the transition to 'MATERIALIZED': {unknown}.")
        missing = [name for name in _MATERIALIZED_REQUIRED if fields.get(name) is None]
        if missing:
            raise ValueError(f"The transition to 'MATERIALIZED' requires {', '.join(missing)}.")

    @staticmethod
    async def _check_archive_guard(conn: Any, version_id: str) -> None:
        """Refuse the archive while a model that is not retired lists the version."""
        models = await conn.fetch(
            """SELECT id, version_tag, status FROM model_artifacts
               WHERE (config_json -> 'training_label_set_version_ids') ? $1::text
                 AND status <> 'RETIRED'""",
            version_id,
        )
        if models:
            listed = ", ".join(f"'{m['version_tag']}' ({m['status']})" for m in models)
            raise ValueError(f"Cannot archive label set version '{version_id}': listed by models {listed}.")

    # ── identity helpers ────────────────────────────────────────────────────

    @staticmethod
    def _validate_request(req: RegisterLabelSetRequest) -> _Spec:
        if not isinstance(req.name, str) or not req.name:
            raise ValueError("name must be a non-empty string")
        if not isinstance(req.builder_version, str) or not req.builder_version:
            raise ValueError("builder_version must be a non-empty string")
        config = req.label_config
        if not isinstance(config, dict) or set(config) != _LABEL_CONFIG_KEYS:
            raise ValueError("label_config must hold exactly 'builder' and 'params'")
        builder, params = config["builder"], config["params"]
        module, _, class_name = builder.partition(":") if isinstance(builder, str) else ("", "", "")
        if not module or not class_name:
            raise ValueError("label_config 'builder' must be an import path 'package.module:ClassName'")
        if not isinstance(params, dict):
            raise ValueError("label_config 'params' must be an object")
        try:
            LabelSpec(name=req.name, builder=builder, params={})
        except ValueError as exc:
            problems = "; ".join(str(error["msg"]) for error in getattr(exc, "errors", lambda: [])())
            raise ValueError(f"name is not a valid label set name: {problems or exc}") from exc
        try:
            schema = LabelSchema.model_validate(req.label_schema)
        except ValueError as exc:
            raise ValueError(f"label_schema is not a valid LabelSchema: {exc}") from exc
        try:
            spec_hash = _spec_hash(builder, req.builder_version, params, schema)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"label_config 'params' must be JSON without NaN or infinity: {exc}") from exc

        sha, text = req.source_sha256, req.source_text
        if (sha is None) != (text is None):
            missing = "source_text" if text is None else "source_sha256"
            raise ValueError(f"source_sha256 and source_text are set together; {missing} is missing")
        if text is not None and sha != hashlib.sha256(text.encode("utf-8")).hexdigest():
            raise ValueError("source_sha256 is not the lowercase hex SHA-256 of source_text")
        if _is_platform_builder(builder):
            if text is not None:
                raise ValueError(f"source_text is not accepted for the platform builder '{builder}'")
        elif text is None:
            raise ValueError(f"source_text is required for the user builder '{builder}'")
        return _Spec(
            name=req.name,
            builder=builder,
            builder_version=req.builder_version,
            params=params,
            label_schema=schema.model_dump(mode="json"),
            spec_hash=spec_hash,
            source_sha256=sha,
            source_text=text,
        )

    @staticmethod
    async def _bind_snapshot(conn: Any, spec: _Spec, *, write: bool) -> Any | None:
        """Bind a user builder's source text to its import path and version.

        With ``write`` the first registration stores the snapshot. A stored snapshot with a
        different SHA-256 is refused. Returns the snapshot row, or ``None`` for a platform
        builder and, without ``write``, for a pair not stored yet.
        """
        if not spec.is_user_builder:
            return None
        row = None
        if write:
            row = await conn.fetchrow(
                """INSERT INTO source_snapshots (kind, import_path, version, source_sha256, source_text)
                   VALUES ($1, $2, $3, $4, $5)
                   ON CONFLICT (import_path, version) DO NOTHING
                   RETURNING *""",
                _SNAPSHOT_KIND,
                spec.builder,
                spec.builder_version,
                spec.source_sha256,
                spec.source_text,
            )
            if row is not None:
                return row
        row = await conn.fetchrow(
            "SELECT * FROM source_snapshots WHERE import_path = $1 AND version = $2",
            spec.builder,
            spec.builder_version,
        )
        if row is None:
            if write:
                raise ConflictError(f"Source snapshot of '{spec.builder}' changed during registration; retry.")
            return None
        if row["source_sha256"] != spec.source_sha256:
            raise ConflictError(
                f"Builder '{spec.builder}' version '{spec.builder_version}' is already bound to different "
                f"source text (stored SHA-256 {row['source_sha256']}, request SHA-256 {spec.source_sha256}); "
                "a changed builder module needs a new builder version."
            )
        return row

    @staticmethod
    def _compare_definition(row: Any, spec: _Spec) -> None:
        """Raise a ``ConflictError`` naming the fields that differ from the stored definition."""
        if row["spec_hash"] == spec.spec_hash:
            return
        stored_config = _json_value(row["label_config"])
        stored = {
            "builder": _canonical_json(stored_config.get("builder")),
            "builder_version": _canonical_json(row["builder_version"]),
            "params": _canonical_json(stored_config.get("params")),
            "label_schema": _canonical_json(_json_value(row["label_schema"])),
        }
        requested = spec.fields()
        differing = [field for field in requested if requested[field] != stored[field]]
        detail = ", ".join(differing) if differing else "spec_hash"
        raise ConflictError(
            f"Label set '{spec.name}' already exists with a different specification; differing fields: {detail}. "
            "A changed specification needs a new label set name."
        )
