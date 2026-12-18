# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Append-only audit log for registry entity lifecycle changes."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    from uuid import UUID

    import asyncpg

logger = structlog.get_logger(__name__)


@dataclass
class AuditEvent:
    entity_type: str
    entity_id: str
    action: str
    actor: str
    old_value: dict[str, Any] | None = None
    new_value: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    id: UUID | None = None
    created_at: datetime | None = None


class AuditLog:
    """Append-only audit event store for registry mutations."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        self._pool = pool

    async def log(
        self,
        entity_type: str,
        entity_id: str,
        action: str,
        actor: str = "system",
        old_value: dict[str, Any] | None = None,
        new_value: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        *,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        if conn is not None:
            await self._insert_event(conn, entity_type, entity_id, action, actor, old_value, new_value, metadata)
            return
        async with self._pool.acquire() as conn:
            await self._insert_event(
                conn,
                entity_type=entity_type,
                entity_id=entity_id,
                action=action,
                actor=actor,
                old_value=old_value,
                new_value=new_value,
                metadata=metadata,
            )

    @staticmethod
    async def _insert_event(
        conn: asyncpg.Connection,
        entity_type: str,
        entity_id: str,
        action: str,
        actor: str = "system",
        old_value: dict[str, Any] | None = None,
        new_value: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await conn.execute(
            """INSERT INTO audit_events
               (entity_type, entity_id, action, actor,
                old_value, new_value, metadata)
               VALUES ($1, $2, $3, $4, $5::jsonb, $6::jsonb, $7::jsonb)""",
            entity_type,
            entity_id,
            action,
            actor,
            json.dumps(old_value) if old_value is not None else None,
            json.dumps(new_value) if new_value is not None else None,
            json.dumps(metadata) if metadata is not None else None,
        )

    async def query(
        self,
        entity_type: str | None = None,
        entity_id: str | None = None,
        action: str | None = None,
        since: str | None = None,
        limit: int = 100,
    ) -> list[AuditEvent]:
        if limit > 1000:
            limit = 1000
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1
        if entity_type is not None:
            conditions.append(f"entity_type = ${idx}")
            params.append(entity_type)
            idx += 1
        if entity_id is not None:
            conditions.append(f"entity_id = ${idx}")
            params.append(entity_id)
            idx += 1
        if action is not None:
            conditions.append(f"action = ${idx}")
            params.append(action)
            idx += 1
        if since is not None:
            conditions.append(f"created_at >= ${idx}::timestamptz")
            params.append(datetime.fromisoformat(since))
            idx += 1
        conditions.append("true")
        where = " AND ".join(conditions)
        sql = f"SELECT * FROM audit_events WHERE {where} ORDER BY created_at DESC LIMIT ${idx}"
        params.append(limit)
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)
        return [_row_to_event(r) for r in rows]

    async def get_by_id(self, event_id: UUID) -> AuditEvent:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM audit_events WHERE id = $1::uuid",
                event_id,
            )
        if row is None:
            raise ValueError(f"Audit event '{event_id}' not found")
        return _row_to_event(row)


def _decode_jsonb(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        loaded: dict[str, Any] = json.loads(value)
        return loaded
    return {str(k): v for k, v in value.items()}


def _row_to_event(row: Any) -> AuditEvent:
    return AuditEvent(
        id=row["id"],
        entity_type=row["entity_type"],
        entity_id=row["entity_id"],
        action=row["action"],
        actor=row["actor"],
        old_value=_decode_jsonb(row["old_value"]),
        new_value=_decode_jsonb(row["new_value"]),
        metadata=_decode_jsonb(row["metadata"]),
        created_at=row["created_at"],
    )
