# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Pipeline stage execution, persistence, and audit support."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import TYPE_CHECKING, Any, TypeVar

from cadlag_ce.core.user_code import storable
from cadlag_ce.pipeline.types import StageResult

if TYPE_CHECKING:
    from cadlag_ce.pipeline.stages.base import PipelineStage

ContextT = TypeVar("ContextT")


class StageExecutor:
    """Execute a pipeline stage and persist its terminal outcome."""

    def __init__(self, registry: Any) -> None:
        self.registry = registry

    async def execute_stage(
        self,
        run: Any,
        stage_name: str,
        stage_fn: PipelineStage[ContextT],
        context: ContextT,
    ) -> StageResult:
        """Run one stage and record completion or failure."""

        run_id = _read_field(run, "id")
        stage_log_id = await self._log_stage_start(run_id, stage_name)
        try:
            result = await stage_fn(context)
        except Exception as exc:
            error = storable(str(exc))
            await self._log_stage_failed(stage_log_id, error)
            await self._audit_stage_failed(run_id, stage_name, error)
            return StageResult(status="FAILED", error=error)

        if result.status == "FAILED":
            error = storable(result.error or "Stage returned FAILED status")
            await self._log_stage_failed(stage_log_id, error, _stage_output(result))
            await self._audit_stage_failed(run_id, stage_name, error)
            return replace(result, error=error)

        if result.status != "COMPLETED":
            error = f"Stage returned unsupported status {result.status!r}"
            await self._log_stage_failed(stage_log_id, error, _stage_output(result))
            await self._audit_stage_failed(run_id, stage_name, error)
            return StageResult(status="FAILED", output=result.output, error=error, warnings=list(result.warnings))

        await self._log_stage_complete(stage_log_id, _stage_output(result))
        await self.registry.audit.log(
            "pipeline_stage",
            str(run_id),
            "STAGE_COMPLETED",
            new_value={"stage": stage_name, "status": result.status},
        )
        return result

    async def end_open_stages(self, run_id: str, error: str) -> str | None:
        """End as failed each stage of a run whose server stopped; return the last one's name, or ``None``."""
        async with self.registry.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, stage_name FROM pipeline_stage_logs
                WHERE run_id = $1::uuid AND status = 'RUNNING' ORDER BY stage_order
                """,
                run_id,
            )
        for row in rows:
            await self._log_stage_failed(row["id"], error)
            await self._audit_stage_failed(run_id, row["stage_name"], error)
        return rows[-1]["stage_name"] if rows else None

    async def _log_stage_start(self, run_id: Any, stage_name: str) -> Any:
        async with self.registry.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                WITH next_stage AS (
                    SELECT COALESCE(MAX(stage_order), 0) + 1 AS stage_order
                    FROM pipeline_stage_logs
                    WHERE run_id = $1::uuid
                )
                INSERT INTO pipeline_stage_logs
                    (run_id, stage_name, stage_order, status, started_at)
                SELECT $1::uuid, $2, stage_order, 'RUNNING', now()
                FROM next_stage
                RETURNING id
                """,
                str(run_id),
                stage_name,
            )
        return row["id"]

    async def _log_stage_complete(self, stage_log_id: Any, output: dict[str, Any] | None) -> None:
        async with self.registry.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE pipeline_stage_logs
                SET status = 'COMPLETED', output_json = $2::jsonb, completed_at = now()
                WHERE id = $1::uuid
                """,
                str(stage_log_id),
                _json_dumps(output),
            )

    async def _log_stage_failed(
        self,
        stage_log_id: Any,
        error: str,
        output: dict[str, Any] | None = None,
    ) -> None:
        async with self.registry.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE pipeline_stage_logs
                SET status = 'FAILED', output_json = $3::jsonb, error_message = $2, completed_at = now()
                WHERE id = $1::uuid
                """,
                str(stage_log_id),
                error,
                _json_dumps(output),
            )

    async def _audit_stage_failed(self, run_id: Any, stage_name: str, error: str) -> None:
        await self.registry.audit.log(
            "pipeline_stage",
            str(run_id),
            "STAGE_FAILED",
            new_value={"stage": stage_name, "status": "FAILED", "error": error},
        )


def _stage_output(result: StageResult) -> dict[str, Any] | None:
    """Return the stage output to store, with non-empty warnings under the ``warnings`` key."""

    if not result.warnings:
        return result.output
    return {**(result.output or {}), "warnings": list(result.warnings)}


def _json_dumps(value: dict[str, Any] | None) -> str | None:
    if value is None:
        return None
    return json.dumps(storable(value), default=str)


def _read_field(row: Any, field: str) -> Any:
    if hasattr(row, field):
        return getattr(row, field)
    return row[field]
