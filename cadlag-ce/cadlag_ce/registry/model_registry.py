# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Model artifact registry with 5-state FSM lifecycle management."""

from __future__ import annotations

import asyncio
import hashlib
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

import asyncpg
import structlog

if TYPE_CHECKING:
    import builtins

from cadlag_ce.core.artifact_hash import hash_file, model_file
from cadlag_ce.core.domain import ModelConfigJson
from cadlag_ce.core.exceptions import ConflictError

logger = structlog.get_logger(__name__)

MODEL_STATUSES = (
    "REGISTERED",
    "VALIDATING",
    "VALIDATED",
    "DEPLOYED",
    "RETIRED",
)

MODEL_TRANSITIONS: dict[tuple[str, str], str] = {
    ("REGISTERED", "VALIDATING"): "auto",
    ("VALIDATING", "VALIDATED"): "auto",
    ("VALIDATING", "REGISTERED"): "auto",
    ("VALIDATED", "DEPLOYED"): "auto",
    ("DEPLOYED", "RETIRED"): "manual",
    ("VALIDATED", "RETIRED"): "manual",
}


class InvalidTransitionError(Exception):
    """Raised when a lifecycle transition is not in the canonical FSM."""


@dataclass
class ModelArtifact:
    id: str
    version_tag: str
    framework: str
    model_path: str
    status: str
    feature_hash: str
    config_json: dict[str, Any]
    model_file: str | None = None
    latest_metrics: dict[str, Any] | None = None
    has_signature: bool = False
    metadata: dict[str, Any] | None = None
    created_at: str | None = None
    updated_at: str | None = None
    model_hash: str | None = None


@dataclass
class ModelSignature:
    id: str
    model_id: str
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]
    compatible_adapters: list[str] | None = None
    created_at: str | None = None


@dataclass
class RegisterModelRequest:
    model_name: str | None = None
    version_tag: str = ""
    framework: str = ""
    model_path: str = ""
    model_file: str | None = None
    config_json: dict[str, Any] | None = None
    feature_hash: str | None = None
    model_hash: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class ModelFilters:
    status: str | None = None
    framework: str | None = None
    version_tag: str | None = None


@dataclass
class CompatibilityResult:
    compatible: bool
    model_a_id: str
    model_b_id: str
    feature_hash_a: str
    feature_hash_b: str


@dataclass
class _PreparedInsert:
    insert_params: tuple[Any, ...]
    signature: dict[str, Any] | None
    label_version_ids: tuple[str, ...] = ()


class ModelRegistry:
    """Registry for model artifact lifecycle management."""

    def __init__(self, pool: asyncpg.Pool, audit: Any) -> None:
        self.pool = pool
        self.audit = audit

    async def register(self, req: RegisterModelRequest) -> ModelArtifact:

        prepared = await asyncio.to_thread(self._prepare_for_insert, req)

        async with self.pool.acquire() as conn, conn.transaction():
            try:
                row = await conn.fetchrow(
                    """INSERT INTO model_artifacts
                       (version_tag, framework, model_path, model_file,
                        status, feature_hash, config_json, metadata, has_signature, model_hash)
                       VALUES ($1, $2, $3, $4, 'REGISTERED', $5, $6::jsonb, $7::jsonb, $8, $9)
                       RETURNING *""",
                    *prepared.insert_params,
                )
            except asyncpg.UniqueViolationError as exc:
                if exc.constraint_name != "model_artifacts_version_tag_key":
                    raise
                raise ConflictError(f"A model with version_tag '{req.version_tag}' already exists.") from exc
            await self._insert_signature_if_present(conn, row, prepared.signature)
            await self._check_label_versions(conn, prepared.label_version_ids)

        ma = self._row_to_model_artifact(row)
        await self._audit_register(ma)
        return ma

    async def register_or_get(self, req: RegisterModelRequest) -> ModelArtifact:






        # Fast path: row already exists. Skip validation entirely and warn on mismatch.
        existing = await self.get_by_version_tag(req.version_tag)
        if existing is not None:
            self._maybe_warn_config_mismatch(req, existing)
            return existing

        # Slow path: validate and hash off the event loop, then attempt conflict-safe insert.
        # Race losers re-SELECT.
        prepared = await asyncio.to_thread(self._prepare_for_insert, req)

        async with self.pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                """INSERT INTO model_artifacts
                   (version_tag, framework, model_path, model_file,
                    status, feature_hash, config_json, metadata, has_signature, model_hash)
                   VALUES ($1, $2, $3, $4, 'REGISTERED', $5, $6::jsonb, $7::jsonb, $8, $9)
                   ON CONFLICT (version_tag) DO NOTHING
                   RETURNING *""",
                *prepared.insert_params,
            )

            if row is None:
                # Race loser: another writer inserted the same version_tag concurrently.

                existing_row = await conn.fetchrow(
                    "SELECT * FROM model_artifacts WHERE version_tag = $1",
                    req.version_tag,
                )
                if existing_row is None:
                    raise RuntimeError(
                        f"register_or_get: ON CONFLICT skipped insert for version_tag "
                        f"'{req.version_tag}' but no row found on follow-up SELECT."
                    )
                existing_ma = self._row_to_model_artifact(existing_row)
                self._maybe_warn_config_mismatch(req, existing_ma)
                return existing_ma

            await self._insert_signature_if_present(conn, row, prepared.signature)
            await self._check_label_versions(conn, prepared.label_version_ids)

        ma = self._row_to_model_artifact(row)
        await self._audit_register(ma)
        return ma

    def _prepare_for_insert(self, req: RegisterModelRequest) -> _PreparedInsert:
        if req.config_json is None:
            raise ValueError("config_json is required for model registration")

        model_config = self._validate_model_config(req.config_json)
        resolved_model_name, resolved_model_file = self._resolve_model_identity(req, model_config)
        derived_feature_hash = self._derive_feature_hash(model_config)

        if req.feature_hash is not None and req.feature_hash != derived_feature_hash:
            raise ValueError(
                f"Caller-supplied feature_hash '{req.feature_hash}' does not match "
                f"derived feature_hash '{derived_feature_hash}'. "
                f"The derived value is authoritative; caller value is treated as assertion."
            )

        self._assert_model_file_exists(req.model_path, resolved_model_file)

        computed_file_hash = self._compute_model_hash(req.model_path, resolved_model_file)
        if req.model_hash is not None and req.model_hash != computed_file_hash:
            raise ValueError(
                f"Caller-supplied model_hash '{req.model_hash}' does not match "
                f"computed model file hash '{computed_file_hash}'."
            )

        signature = self._extract_signature(model_config)

        config_json = dict(req.config_json)
        if resolved_model_name not in ("", None):
            config_json["model_name"] = resolved_model_name
        if resolved_model_file:
            config_json["model_file"] = resolved_model_file

        return _PreparedInsert(
            insert_params=(
                req.version_tag,
                req.framework,
                req.model_path,
                resolved_model_file,
                derived_feature_hash,
                json.dumps(config_json),
                json.dumps(req.metadata) if req.metadata else None,
                signature is not None,
                computed_file_hash,
            ),
            signature=signature,
            label_version_ids=tuple(model_config.training_label_set_version_ids),
        )

    @staticmethod
    async def _check_label_versions(conn: Any, label_version_ids: tuple[str, ...]) -> None:
        """Refuse a model that lists a label set version that does not exist or is archived.

        The listed versions are read ``FOR SHARE`` in ID order, so a concurrent archive of one of
        them waits for this transaction. An ID counts only in its canonical form, lowercase and
        hyphenated, because the archive guard matches the listed ID as text; any other form
        names no label version.
        """
        if not label_version_ids:
            return
        canonical: list[UUID] = []
        for value in label_version_ids:
            try:
                parsed = UUID(value)
            except ValueError:
                continue
            if str(parsed) == value:
                canonical.append(parsed)
        rows = await conn.fetch(
            "SELECT id, status FROM label_set_versions WHERE id = ANY($1::uuid[]) ORDER BY id FOR SHARE",
            canonical,
        )
        statuses = {str(row["id"]): row["status"] for row in rows}
        problems: list[str] = []
        for value in dict.fromkeys(label_version_ids):
            if value not in statuses:
                problems.append(f"label set version '{value}' does not exist")
            elif statuses[value] == "ARCHIVED":
                problems.append(f"label set version '{value}' is ARCHIVED")
        if problems:
            raise ConflictError(f"Cannot register the model: {'; '.join(problems)}.")

    @staticmethod
    async def _insert_signature_if_present(conn: Any, row: Any, signature: dict[str, Any] | None) -> None:
        if signature is None or row is None:
            return
        await conn.execute(
            """INSERT INTO model_signatures
               (model_id, input_schema, output_schema, compatible_adapters)
               VALUES ($1::uuid, $2::jsonb, $3::jsonb, $4)""",
            row["id"],
            json.dumps(signature["input_schema"]),
            json.dumps(signature["output_schema"]),
            signature.get("compatible_adapters"),
        )

    async def _audit_register(self, ma: ModelArtifact) -> None:
        await self.audit.log(
            entity_type="model_artifact",
            entity_id=str(ma.id),
            action="register",
            new_value={
                "status": ma.status,
                "version_tag": ma.version_tag,
                "framework": ma.framework,
            },
        )

    @staticmethod
    def _maybe_warn_config_mismatch(req: RegisterModelRequest, existing: ModelArtifact) -> None:
        if req.config_json is not None and existing.config_json != req.config_json:
            logger.warning(
                "register_or_get_config_mismatch",
                version_tag=req.version_tag,
                message="Persisted config_json differs from request; persisted config is authoritative.",
            )

    async def get(self, model_id: str) -> ModelArtifact:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM model_artifacts WHERE id = $1::uuid",
                UUID(model_id),
            )
        if row is None:
            raise ValueError(f"Model artifact '{model_id}' not found")
        return self._row_to_model_artifact(row)

    async def get_by_version_tag(self, version_tag: str) -> ModelArtifact | None:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM model_artifacts WHERE version_tag = $1",
                version_tag,
            )
        if row is None:
            return None
        return self._row_to_model_artifact(row)

    async def list(
        self,
        filters: ModelFilters | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ModelArtifact]:
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if filters is not None:
            if filters.status is not None:
                conditions.append(f"status = ${idx}")
                params.append(filters.status)
                idx += 1
            if filters.framework is not None:
                conditions.append(f"framework = ${idx}")
                params.append(filters.framework)
                idx += 1
            if filters.version_tag is not None:
                conditions.append(f"version_tag = ${idx}")
                params.append(filters.version_tag)
                idx += 1

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = f"SELECT * FROM model_artifacts {where_clause} ORDER BY created_at DESC LIMIT ${idx} OFFSET ${idx + 1}"
        params.extend([limit, offset])

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        return [self._row_to_model_artifact(r) for r in rows]

    async def update_status(
        self,
        model_id: str,
        new_status: str,
        reason: str = "",
        *,
        conn: asyncpg.Connection | None = None,
    ) -> ModelArtifact:
        if conn is None:
            async with self.pool.acquire() as owned, owned.transaction():
                return await self._update_status_on_connection(model_id, new_status, reason, conn=owned)
        return await self._update_status_on_connection(model_id, new_status, reason, conn=conn)

    async def _update_status_on_connection(
        self,
        model_id: str,
        new_status: str,
        reason: str = "",
        *,
        conn: asyncpg.Connection,
    ) -> ModelArtifact:
        if not conn.is_in_transaction():
            raise ValueError("status publication requires an active transaction")
        current_row = await conn.fetchrow(
            "SELECT * FROM model_artifacts WHERE id = $1::uuid FOR UPDATE", UUID(model_id)
        )
        if current_row is None:
            raise ValueError(f"Model artifact '{model_id}' not found")
        current = self._row_to_model_artifact(current_row)
        self._validate_transition(current.status, new_status)

        row = await conn.fetchrow(
            """UPDATE model_artifacts
                   SET status = $2, updated_at = now()
                   WHERE id = $1::uuid
                   RETURNING *""",
            UUID(model_id),
            new_status,
        )

        ma = self._row_to_model_artifact(row)

        await self.audit.log(
            entity_type="model_artifact",
            entity_id=str(ma.id),
            action=f"status_change:{current.status}->{new_status}",
            actor="system",
            old_value={"status": current.status},
            new_value={"status": new_status, "reason": reason},
            metadata={"reason": reason} if reason else None,
            conn=conn,
        )

        return ma

    async def get_config(self, model_id: str) -> dict[str, Any]:
        ma = await self.get(model_id)
        return ma.config_json

    async def check_feature_compatibility(self, model_id_a: str, model_id_b: str) -> CompatibilityResult:
        ma_a = await self.get(model_id_a)
        ma_b = await self.get(model_id_b)
        return CompatibilityResult(
            compatible=ma_a.feature_hash == ma_b.feature_hash,
            model_a_id=ma_a.id,
            model_b_id=ma_b.id,
            feature_hash_a=ma_a.feature_hash,
            feature_hash_b=ma_b.feature_hash,
        )

    async def find_orphaned(self) -> builtins.list[ModelArtifact]:
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT ma.* FROM model_artifacts ma
                   WHERE ma.status = 'DEPLOYED'
                     AND NOT EXISTS (
                       SELECT 1 FROM strategy_versions sv
                       WHERE ma.version_tag = ANY(sv.model_versions)
                         AND sv.status NOT IN ('RETIRED')
                     )
                   ORDER BY ma.updated_at"""
            )
        return [self._row_to_model_artifact(r) for r in rows]

    @staticmethod
    def _validate_model_config(config_json: dict[str, Any]) -> ModelConfigJson:
        try:
            return ModelConfigJson(**config_json)
        except Exception as exc:
            raise ValueError(f"Invalid model config_json: {exc}") from exc

    @staticmethod
    def _resolve_model_identity(
        req: RegisterModelRequest,
        model_config: ModelConfigJson,
    ) -> tuple[str | None, str | None]:
        resolved_name = model_config.model_name
        resolved_file = model_config.model_file

        if req.model_name is not None and req.model_name != resolved_name:
            raise ValueError(
                f"Caller-supplied model_name '{req.model_name}' does not match "
                f"config_json model_name '{resolved_name}'. "
                f"The config_json value is authoritative; caller value is treated as assertion."
            )

        if req.model_file is not None and req.model_file != resolved_file:
            raise ValueError(
                f"Caller-supplied model_file '{req.model_file}' does not match "
                f"config_json model_file '{resolved_file}'. "
                f"The config_json value is authoritative; caller value is treated as assertion."
            )

        return resolved_name, resolved_file

    @staticmethod
    def _derive_feature_hash(model_config: ModelConfigJson) -> str:
        if not model_config.feature_list:
            raise ValueError(
                "feature_list is missing or empty in model config. "
                "A valid feature_list is required to derive feature_hash."
            )
        if not isinstance(model_config.feature_list, list):
            raise ValueError("feature_list must be a list of feature name strings.")
        for item in model_config.feature_list:
            if not isinstance(item, str):
                raise ValueError(f"feature_list must contain only strings, got {type(item).__name__}.")
        canonical = json.dumps(model_config.feature_list, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _compute_model_hash(model_path: str, file_name: str | None) -> str:
        if file_name is None:
            raise ValueError("model_file is required to compute model_hash.")
        file_path = model_file(model_path, file_name)
        try:
            return hash_file(file_path)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise ValueError(f"Model file '{file_path}' cannot be read: {exc}") from exc

    @staticmethod
    def _assert_model_file_exists(model_path: str, model_file: str | None) -> None:
        import os

        if model_file is None:
            return
        file_path = os.path.join(model_path, model_file)
        if not os.path.exists(file_path):
            raise FileNotFoundError(
                f"Model file '{file_path}' does not exist. "
                f"Registration requires the model artifact to be present at model_path/model_file."
            )

    @staticmethod
    def _extract_signature(
        model_config: ModelConfigJson,
    ) -> dict[str, Any] | None:
        try:
            input_schema: dict[str, Any] = {
                "input_dims": list(model_config.input_dims),
                "window_size": model_config.window_size,
                "n_features": model_config.n_features,
                "feature_list": list(model_config.feature_list),
            }
            output_schema: dict[str, Any] = {
                "output_type": model_config.output_type,
                "output_dims": list(model_config.output_dims),
            }
            if model_config.n_classes is not None:
                output_schema["n_classes"] = model_config.n_classes
            if model_config.class_mapping is not None:
                output_schema["class_mapping"] = model_config.class_mapping
            result: dict[str, Any] = {
                "input_schema": input_schema,
                "output_schema": output_schema,
                "compatible_adapters": None,
            }
            return result
        except Exception:
            return None

    def _validate_transition(self, from_status: str, to_status: str) -> None:
        if (from_status, to_status) not in MODEL_TRANSITIONS:
            raise InvalidTransitionError(
                f"Transition '{from_status}' -> '{to_status}' is not allowed. "
                f"Canonical FSM permits: {sorted(MODEL_TRANSITIONS.keys())}."
            )

    @staticmethod
    def _row_to_model_artifact(row: Any) -> ModelArtifact:
        config_json = row["config_json"]
        if isinstance(config_json, str):
            config_json = json.loads(config_json)

        latest_metrics = row["latest_metrics"]
        if isinstance(latest_metrics, str):
            latest_metrics = json.loads(latest_metrics)

        metadata = row["metadata"]
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return ModelArtifact(
            id=str(row["id"]),
            version_tag=row["version_tag"],
            framework=row["framework"],
            model_path=row["model_path"],
            model_file=row.get("model_file"),
            status=row["status"],
            feature_hash=row["feature_hash"],
            config_json=config_json,
            latest_metrics=latest_metrics,
            has_signature=row["has_signature"],
            metadata=metadata,
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            model_hash=row.get("model_hash"),
        )
