# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Async persistence boundary for live and paper deployment runtime rows."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, cast

from cadlag_ce.core.exceptions import InvalidBindingError, InvalidRequestError
from cadlag_ce.core.user_code import storable

if TYPE_CHECKING:
    from uuid import UUID

    import asyncpg

__all__ = ["LiveDeploymentRepository", "error_reason"]


_DEPLOYMENT_STATUSES = frozenset({"STARTING", "RUNNING", "STOPPING", "STOPPED", "ERROR"})
_SESSION_STATUSES = frozenset({"STARTING", "RUNNING", "PAUSED", "STOPPING", "STOPPED", "ERROR"})
_MODES = frozenset({"live", "paper"})
# The statuses that take a reason: an error, or a pause that the platform made itself.
_DEPLOYMENT_REASON_STATUSES = frozenset({"ERROR"})
_SESSION_REASON_STATUSES = frozenset({"ERROR", "PAUSED"})

# A new status stores the reason given, or null; the same status keeps a stored reason and fills a missing one.
_STATUS_REASON_RULE = "status_reason = CASE WHEN status = $2 THEN COALESCE(status_reason, $3) ELSE $3 END"



def error_reason(error: BaseException) -> str:
    """Return the stored reason of an error: its type and its text, or the type alone when it has no text."""
    text = str(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


class LiveDeploymentRepository:
    """PostgreSQL repository for deployment, session, and heartbeat rows."""

    def __init__(self, pg_pool: asyncpg.Pool) -> None:
        self._pool = pg_pool

    @property
    def pool(self) -> asyncpg.Pool:
        """Return the underlying asyncpg pool for caller-owned transactions."""

        return self._pool

    async def create_deployment(
        self,
        mode: str,
        broker: str,
        status: str,
        config_json: dict[str, Any],
        *,
        conn: asyncpg.Connection | None = None,
    ) -> UUID:
        """Create a deployment row and return its database identifier."""
        _validate_mode(mode)
        _validate_deployment_status(status)
        if conn is not None:
            return await self._create_deployment_on_connection(conn, mode, broker, status, config_json)
        async with self._pool.acquire() as conn:
            return await self._create_deployment_on_connection(conn, mode, broker, status, config_json)

    async def _create_deployment_on_connection(
        self,
        conn: asyncpg.Connection,
        mode: str,
        broker: str,
        status: str,
        config_json: dict[str, Any],
    ) -> UUID:
        row = await conn.fetchrow(
            """
            INSERT INTO live_deployments (deployment_type, broker, status, config_json)
            VALUES ($1, $2, $3, $4::jsonb)
            RETURNING id
            """,
            mode,
            broker,
            status,
            _jsonb(config_json),
        )
        return cast("UUID", row["id"])

    async def fail_create(self, deployment_id: UUID, reason: str) -> None:
        """Discard an unpublished create, or retain its published history in ERROR with the reason it failed."""
        async with self._pool.acquire() as conn, conn.transaction():
            # Lock the parent against new references, then inspect every session, including aborted ones.
            await conn.fetchval("SELECT id FROM live_deployments WHERE id = $1 FOR UPDATE", deployment_id)
            sessions = await conn.fetch(
                "SELECT id, config_json ? 'parameter_record' AS published FROM live_sessions "
                "WHERE deployment_id = $1 FOR UPDATE",
                deployment_id,
            )
            if any(row["published"] for row in sessions):
                for row in sessions:
                    await self.update_session_status(row["id"], "ERROR", reason=reason, conn=conn)
                await self.update_deployment_status(deployment_id, "ERROR", reason=reason, conn=conn)
            else:
                await conn.execute("DELETE FROM live_sessions WHERE deployment_id = $1", deployment_id)
                await conn.execute("DELETE FROM live_deployments WHERE id = $1", deployment_id)

    async def update_deployment_status(
        self,
        deployment_id: UUID,
        status: str,
        *,
        reason: str | None = None,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        """Update deployment status, its stored reason and timestamp side effects.

        ``reason`` says why the platform set ``ERROR``; no other status takes one. A write that keeps the status
        keeps a stored reason, and any other write replaces it.
        """
        _validate_deployment_status(status)
        _validate_reason("deployment", status, reason, _DEPLOYMENT_REASON_STATUSES)
        if conn is not None:
            await self._update_deployment_status_on_connection(conn, deployment_id, status, reason)
            return
        async with self._pool.acquire() as conn:
            await self._update_deployment_status_on_connection(conn, deployment_id, status, reason)

    async def _update_deployment_status_on_connection(
        self,
        conn: asyncpg.Connection,
        deployment_id: UUID,
        status: str,
        reason: str | None,
    ) -> None:
        await conn.execute(
            f"""
            UPDATE live_deployments
            SET status = $2,
                {_STATUS_REASON_RULE},
                updated_at = now(),
                started_at = CASE
                    WHEN $2 = 'RUNNING' AND started_at IS NULL THEN now()
                    ELSE started_at
                END,
                stopped_at = CASE
                    WHEN $2 IN ('STOPPED', 'ERROR') THEN now()
                    ELSE stopped_at
                END
            WHERE id = $1
            """,
            deployment_id,
            status,
            storable(reason),
        )

    async def update_deployment_config(
        self,
        deployment_id: UUID,
        config_json: dict[str, Any],
        *,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        """Persist deployment configuration JSON and refresh ``updated_at``."""
        if conn is not None:
            await self._update_deployment_config_on_connection(conn, deployment_id, config_json)
            return
        async with self._pool.acquire() as conn:
            await self._update_deployment_config_on_connection(conn, deployment_id, config_json)

    async def _update_deployment_config_on_connection(
        self,
        conn: asyncpg.Connection,
        deployment_id: UUID,
        config_json: dict[str, Any],
    ) -> None:
        await conn.execute(
            """
            UPDATE live_deployments
            SET config_json = $2::jsonb,
                updated_at = now()
            WHERE id = $1
            """,
            deployment_id,
            _jsonb(config_json),
        )

    async def get_deployment(self, deployment_id: UUID) -> dict[str, Any] | None:
        """Return one deployment row projected with ``mode`` or ``None``."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT {_DEPLOYMENT_COLUMNS}
                FROM live_deployments
                WHERE id = $1
                """,
                deployment_id,
            )
        if row is None:
            return None
        return _deployment_row(row)

    async def list_deployments(
        self,
        status: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List deployment rows with optional status and mode filters."""
        _check_filter("status", status, _DEPLOYMENT_STATUSES)
        _check_filter("mode", mode, _MODES)
        clauses: list[str] = []
        params: list[Any] = []
        _add_filter(clauses, params, "status", status)
        _add_filter(clauses, params, "deployment_type", mode)
        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        limit_placeholder = len(params) - 1
        offset_placeholder = len(params)

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {_DEPLOYMENT_COLUMNS}
                FROM live_deployments
                {where_clause}
                ORDER BY created_at DESC, id DESC
                LIMIT ${limit_placeholder} OFFSET ${offset_placeholder}
                """,
                *params,
            )
        return [_deployment_row(row) for row in rows]

    async def reserve_session(
        self,
        deployment_id: UUID,
        chain_id: str,
        strategy_version_id: UUID,
        broker: str,
        symbol: str | None,
        *,
        conn: asyncpg.Connection,
    ) -> UUID:
        """Count a starting chain before releasing the capacity lock."""
        session_id = await conn.fetchval(
            """
            INSERT INTO live_sessions (deployment_id, chain_id, strategy_version_id, broker, symbol, status, config_json)
            SELECT $1, $2, id, $4, COALESCE($5, symbol), 'STARTING', '{}'::jsonb
            FROM strategy_versions WHERE id = $3
            RETURNING id
            """,
            deployment_id,
            chain_id,
            strategy_version_id,
            broker,
            symbol,
        )
        if session_id is None:
            raise InvalidBindingError(f"strategy version not found: {strategy_version_id}")
        return cast("UUID", session_id)

    async def adopt_reserved_session(
        self,
        session_id: UUID,
        deployment_id: UUID,
        chain_id: str,
        strategy_version_id: UUID,
        symbol: str,
        config_json: dict[str, Any],
    ) -> None:
        """Complete a fresh reservation with its resolved runtime configuration."""
        result = await self._pool.execute(
            """
            UPDATE live_sessions SET symbol = $5, config_json = $6::jsonb
            WHERE id = $1 AND deployment_id = $2 AND chain_id = $3 AND strategy_version_id = $4
              AND status = 'STARTING' AND NOT (config_json ? 'parameter_record')
            """,
            session_id,
            deployment_id,
            chain_id,
            strategy_version_id,
            symbol,
            _jsonb(config_json),
        )
        if result != "UPDATE 1":
            raise RuntimeError(f"session reservation unavailable: {session_id}")

    async def create_session(
        self,
        deployment_id: UUID,
        chain_id: str,
        strategy_version_id: UUID,
        broker: str,
        symbol: str,
        status: str,
        config_json: dict[str, Any],
        *,
        conn: asyncpg.Connection | None = None,
    ) -> UUID:
        """Create a live session row and return its database identifier."""
        _validate_session_status(status)
        if conn is not None:
            return await self._create_session_on_connection(
                conn,
                deployment_id,
                chain_id,
                strategy_version_id,
                broker,
                symbol,
                status,
                config_json,
            )
        async with self._pool.acquire() as conn:
            return await self._create_session_on_connection(
                conn,
                deployment_id,
                chain_id,
                strategy_version_id,
                broker,
                symbol,
                status,
                config_json,
            )

    async def _create_session_on_connection(
        self,
        conn: asyncpg.Connection,
        deployment_id: UUID,
        chain_id: str,
        strategy_version_id: UUID,
        broker: str,
        symbol: str,
        status: str,
        config_json: dict[str, Any],
    ) -> UUID:
        row = await conn.fetchrow(
            """
            INSERT INTO live_sessions (
                deployment_id, chain_id, strategy_version_id, broker, symbol, status, config_json
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
            RETURNING id
            """,
            deployment_id,
            chain_id,
            strategy_version_id,
            broker,
            symbol,
            status,
            _jsonb(config_json),
        )
        return cast("UUID", row["id"])

    async def update_session_status(
        self,
        session_id: UUID,
        status: str,
        *,
        reason: str | None = None,
        conn: asyncpg.Connection | None = None,
    ) -> None:
        """Update session status, its stored reason and timestamp side effects.

        ``reason`` says why the platform set ``ERROR`` or paused the session itself; no other status takes one. A
        write that keeps the status keeps a stored reason, and any other write replaces it.
        """
        _validate_session_status(status)
        _validate_reason("session", status, reason, _SESSION_REASON_STATUSES)
        if conn is not None:
            await self._update_session_status_on_connection(conn, session_id, status, reason)
            return
        async with self._pool.acquire() as conn:
            await self._update_session_status_on_connection(conn, session_id, status, reason)

    async def _update_session_status_on_connection(
        self,
        conn: asyncpg.Connection,
        session_id: UUID,
        status: str,
        reason: str | None,
    ) -> None:
        await conn.execute(
            f"""
            UPDATE live_sessions
            SET status = $2,
                {_STATUS_REASON_RULE},
                started_at = CASE
                    WHEN $2 = 'RUNNING' AND started_at IS NULL THEN now()
                    ELSE started_at
                END,
                stopped_at = CASE
                    WHEN $2 IN ('STOPPED', 'ERROR') THEN now()
                    ELSE stopped_at
                END
            WHERE id = $1
            """,
            session_id,
            status,
            storable(reason),
        )


    async def finish_stopping_sessions(self) -> None:
        """Set every session left ``STOPPING`` by a stop that failed late to ``STOPPED``, whatever its deployment's status."""
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE live_sessions
                SET status = 'STOPPED', status_reason = NULL, stopped_at = now()
                WHERE status = 'STOPPING'
                """
            )

    async def update_session_metadata(self, session_id: UUID, metadata: dict[str, Any]) -> None:
        """Merge runtime metadata into the session config JSON."""
        async with self._pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT config_json FROM live_sessions WHERE id = $1 FOR UPDATE",
                session_id,
            )
            if row is None:
                return
            config = _json_object(row["config_json"])
            runtime_metadata = config.get("runtime_metadata")
            if not isinstance(runtime_metadata, dict):
                runtime_metadata = {}
            runtime_metadata.update(metadata)
            config["runtime_metadata"] = runtime_metadata
            await conn.execute(
                "UPDATE live_sessions SET config_json = $2::jsonb WHERE id = $1",
                session_id,
                _jsonb(config),
            )

    async def set_parameter_record(self, session_id: UUID, record: dict[str, Any], *, conn: asyncpg.Connection) -> None:
        """Set the session's parameter record whole, on the caller's connection, keeping the rest of its config.

        Raises ``KeyError`` when no session has the given ID.
        """
        status = await conn.execute(
            """
            UPDATE live_sessions
            SET config_json = jsonb_set(COALESCE(config_json, '{}'::jsonb), '{parameter_record}', $2::jsonb)
            WHERE id = $1
            """,
            session_id,
            _jsonb(record),
        )
        if status != "UPDATE 1":
            raise KeyError(f"session not found: {session_id}")

    async def get_session(self, session_id: UUID) -> dict[str, Any] | None:
        """Return one session row projected with parent deployment mode."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT {_SESSION_COLUMNS}
                FROM live_sessions s
                JOIN live_deployments d ON d.id = s.deployment_id
                WHERE s.id = $1
                """,
                session_id,
            )
        if row is None:
            return None
        return _session_row(row)

    async def list_sessions(
        self,
        deployment_id: UUID | None = None,
        status: str | None = None,
        mode: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List session rows with optional deployment, status, and mode filters."""
        _check_filter("status", status, _SESSION_STATUSES)
        _check_filter("mode", mode, _MODES)
        clauses: list[str] = []
        params: list[Any] = []
        _add_filter(clauses, params, "s.deployment_id", deployment_id)
        _add_filter(clauses, params, "s.status", status)
        _add_filter(clauses, params, "d.deployment_type", mode)
        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([limit, offset])
        limit_placeholder = len(params) - 1
        offset_placeholder = len(params)

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {_SESSION_COLUMNS}
                FROM live_sessions s
                JOIN live_deployments d ON d.id = s.deployment_id
                {where_clause}
                ORDER BY s.created_at DESC, s.id DESC
                LIMIT ${limit_placeholder} OFFSET ${offset_placeholder}
                """,
                *params,
            )
        return [_session_row(row) for row in rows]

    async def record_heartbeat(
        self,
        session_id: UUID,
        equity: float | None = None,
        open_positions: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> UUID:
        """Persist one session heartbeat and return its identifier."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO live_session_heartbeats (session_id, equity, open_positions, metadata)
                VALUES ($1, $2, $3, $4::jsonb)
                RETURNING id
                """,
                session_id,
                equity,
                open_positions,
                _jsonb_optional(metadata),
            )
        return cast("UUID", row["id"])

    async def get_active_deployments(self) -> list[dict[str, Any]]:
        """Return deployments eligible for startup reconciliation."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {_DEPLOYMENT_COLUMNS}
                FROM live_deployments
                WHERE status IN ('STARTING', 'RUNNING')
                ORDER BY created_at ASC, id ASC
                """
            )
        return [_deployment_row(row) for row in rows]

    async def get_active_sessions(self, deployment_id: UUID) -> list[dict[str, Any]]:
        """Return active or paused sessions for one deployment."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {_SESSION_COLUMNS}
                FROM live_sessions s
                JOIN live_deployments d ON d.id = s.deployment_id
                WHERE s.deployment_id = $1
                  AND s.status IN ('STARTING', 'RUNNING', 'PAUSED')
                ORDER BY s.created_at ASC, s.id ASC
                """,
                deployment_id,
            )
        return [_session_row(row) for row in rows]

    async def get_active_live_sessions_by_broker_symbol(self, broker: str, symbol: str) -> list[dict[str, Any]]:
        """Return the active sessions of live deployments that are starting or running, on one broker and symbol.

        A session is active in the statuses ``STARTING``, ``RUNNING``, ``PAUSED`` and ``STOPPING``. Each row carries
        its deployment and the broker account its session recorded, if any.
        """
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT {_SESSION_COLUMNS},
                       s.config_json -> 'runtime_metadata' ->> 'broker_account_id' AS broker_account_id
                FROM live_sessions s
                JOIN live_deployments d ON d.id = s.deployment_id
                WHERE d.deployment_type = 'live'
                  AND s.broker = $1
                  AND s.symbol = $2
                  AND d.status IN ('STARTING', 'RUNNING')
                  AND s.status IN ('STARTING', 'RUNNING', 'PAUSED', 'STOPPING')
                ORDER BY s.created_at ASC, s.id ASC
                """,
                broker,
                symbol,
            )
        return [_session_row(row) for row in rows]

    async def active_chain_count(self, *, conn: asyncpg.Connection | None = None) -> int:
        """Return the global active-chain count for license-limit enforcement."""
        if conn is not None:
            return await self._active_chain_count_on_connection(conn)
        async with self._pool.acquire() as conn:
            return await self._active_chain_count_on_connection(conn)

    async def _active_chain_count_on_connection(self, conn: asyncpg.Connection) -> int:
        count = await conn.fetchval(
            """
            SELECT count(*)
            FROM live_sessions
            WHERE status IN ('STARTING', 'RUNNING', 'PAUSED', 'STOPPING')
            """
        )
        return int(count or 0)


_DEPLOYMENT_COLUMNS = """
    id,
    deployment_type AS mode,
    broker,
    status,
    status_reason,
    config_json,
    started_at,
    stopped_at,
    created_at,
    updated_at
"""

_SESSION_COLUMNS = """
    s.id,
    s.deployment_id,
    s.chain_id,
    s.strategy_version_id,
    s.broker,
    s.symbol,
    s.status,
    s.status_reason,
    s.config_json,
    s.started_at,
    s.stopped_at,
    s.created_at,
    d.deployment_type AS mode
"""


def _check_filter(name: str, value: str | None, allowed: frozenset[str]) -> None:
    """Refuse a list filter whose value no row can have, naming the filter, the value and the values it takes."""
    if value is not None and value not in allowed:
        raise InvalidRequestError(f"{name}: '{value}' is not one of: {', '.join(sorted(allowed))}.")


def _validate_mode(mode: str) -> None:
    if mode not in _MODES:
        raise ValueError(f"mode must be one of {sorted(_MODES)}, got {mode!r}")


def _validate_deployment_status(status: str) -> None:
    if status not in _DEPLOYMENT_STATUSES:
        raise ValueError(f"deployment status must be one of {sorted(_DEPLOYMENT_STATUSES)}, got {status!r}")


def _validate_session_status(status: str) -> None:
    if status not in _SESSION_STATUSES:
        raise ValueError(f"session status must be one of {sorted(_SESSION_STATUSES)}, got {status!r}")


def _validate_reason(kind: str, status: str, reason: str | None, allowed: frozenset[str]) -> None:
    """Refuse a reason for a status that takes none, and one that is not a text or is empty."""
    if reason is None:
        return
    if status not in allowed:
        raise ValueError(f"a {kind} status {status!r} takes no reason")
    if not isinstance(reason, str) or not reason:
        raise ValueError(f"a {kind} status reason must be a text that is not empty, got {reason!r}")


def _add_filter(clauses: list[str], params: list[Any], column: str, value: Any | None) -> None:
    if value is None:
        return
    params.append(value)
    clauses.append(f"{column} = ${len(params)}")


def _deployment_row(row: asyncpg.Record) -> dict[str, Any]:
    data = _plain_row(row)
    data["config_json"] = _json_object(data.get("config_json"))
    return data


def _session_row(row: asyncpg.Record) -> dict[str, Any]:
    data = _plain_row(row)
    data["config_json"] = _json_object(data.get("config_json"))
    return data


def _plain_row(row: asyncpg.Record) -> dict[str, Any]:
    return cast("dict[str, Any]", dict(row))


def _jsonb(value: dict[str, Any]) -> str:
    return json.dumps(value)


def _jsonb_optional(value: dict[str, Any] | None) -> str | None:
    if value is None:
        return None
    return _jsonb(value)


def _json_object(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    decoded = json.loads(value) if isinstance(value, str) else value
    if not isinstance(decoded, dict):
        raise ValueError("JSONB value must decode to an object")
    return cast("dict[str, Any]", decoded)
