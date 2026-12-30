# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Backtest result persistence boundary."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, get_args, get_origin
from uuid import UUID, uuid4

import polars as pl

from cadlag_ce.core.domain import (
    BacktestResult,
    EquityCurvePoint,
    FillRecord,
    OrderRecord,
    RunSettings,
    TradingStatistics,
    VersionBindings,
)
from cadlag_ce.data.ohlcv_locks import run_in_thread_to_completion

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Sequence

    import asyncpg
    from pydantic import BaseModel

_ARTIFACT_SCHEMA_VERSION = 1
_MANIFEST_VERSION = 1
# Limit for the whole check after a failed COMMIT, connecting included.
_COMMIT_CHECK_SECONDS = 10.0
_COMMIT_POLL_SECONDS = 0.05

log = logging.getLogger(__name__)


class BacktestResultRepository:
    """Persist and reconstruct backtest results with lakehouse artifacts."""

    def __init__(self, pg_pool: asyncpg.Pool, lakehouse_root: str) -> None:
        self._pool = pg_pool
        self._lakehouse_root = Path(lakehouse_root)
        self._execution_root = self._lakehouse_root / "execution"

    @asynccontextmanager
    async def _artifact_transaction(
        self, folder: Callable[[], Path], undo: Callable[[], None], keep: Callable[[], None] = lambda: None
    ) -> AsyncIterator[asyncpg.Connection]:
        """Run ``undo`` when the save does not commit and ``keep`` when a COMMIT that raised was applied.

        Run neither when the outcome cannot be told.
        """
        commit_failed = False
        try:
            async with self._pool.acquire() as conn:
                committing = False
                try:
                    async with conn.transaction():
                        try:
                            yield conn
                            xact_id = await conn.fetchval("SELECT pg_current_xact_id()::text")
                        except (Exception, asyncio.CancelledError):
                            # Restore files before rollback releases the sweep parent lock.
                            await run_in_thread_to_completion(undo)
                            raise
                        committing = True
                except Exception:
                    commit_failed = committing
                    raise
        except Exception:
            # A lost connection does not tell whether the server committed. The failed connection is
            # back in the pool here, so the check never waits for the slot this save held.
            if commit_failed:
                committed = await self._transaction_committed(xact_id)
                if committed is None:
                    log.warning("Backtest files kept in %s: the database did not confirm the save", folder())
                else:
                    await run_in_thread_to_completion(keep if committed else undo)
            raise

    async def _transaction_committed(self, xact_id: str) -> bool | None:
        """Return whether the server committed a transaction, or ``None`` when that cannot be told."""
        try:
            async with asyncio.timeout(_COMMIT_CHECK_SECONDS), self._pool.acquire() as conn:
                try:
                    while True:
                        status = await conn.fetchval("SELECT pg_xact_status($1::text::xid8)", xact_id)
                        # The server can still be committing after the client lost the connection.
                        if status != "in progress":
                            break
                        await asyncio.sleep(_COMMIT_POLL_SECONDS)
                except (Exception, asyncio.CancelledError):
                    # Pool release would wait, past the limit, for a silent server to confirm the cancel.
                    conn.terminate()
                    raise
        except Exception:
            log.warning("Could not check whether a failed COMMIT was applied", exc_info=True)
            return None
        if status == "committed":
            return True
        return False if status == "aborted" else None

    async def persist(self, result: BacktestResult) -> UUID:
        """Persist one non-sweep backtest result and return its database ID."""
        if result.mode == "sweep":
            raise ValueError("persist() is for non-sweep results; use persist_sweep() for sweep results")
        if result.run_id is not None:
            raise ValueError("BacktestResult.run_id must be unset before repository persistence")

        run_id: UUID | None = None

        def folder() -> Path:
            return self._artifact_dir(cast("UUID", run_id))

        def undo() -> None:
            if run_id is not None:
                self._remove_artifact_dir(folder())

        async with self._artifact_transaction(folder, undo) as conn:
            row = await self._insert_result_row(conn, result)
            run_id = cast("UUID", row["run_id"])
            artifact_uri, artifact_manifest = await run_in_thread_to_completion(self._write_artifacts, run_id, result)
            await self._update_artifact_metadata(conn, run_id, artifact_uri, artifact_manifest)

        result.run_id = run_id
        result.artifact_uri = artifact_uri
        result.artifact_manifest = artifact_manifest
        return run_id

    async def get_by_run_id(self, run_id: UUID) -> BacktestResult | None:
        """Return a detail result for ``run_id`` or ``None`` when missing."""
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow("SELECT * FROM backtest_results WHERE run_id = $1", run_id)
        if row is None:
            return None
        return await run_in_thread_to_completion(self._db_row_to_detail_result, row)

    async def list_results(
        self,
        strategy_version_id: UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[BacktestResult]:
        """List non-sweep result summaries from database projections only."""
        if strategy_version_id is None:
            query = """
                SELECT * FROM backtest_results
                WHERE mode <> 'sweep'
                ORDER BY created_at DESC
                LIMIT $1 OFFSET $2
            """
            params: tuple[Any, ...] = (limit, offset)
        else:
            query = """
                SELECT * FROM backtest_results
                WHERE mode <> 'sweep' AND strategy_version_id = $1
                ORDER BY created_at DESC
                LIMIT $2 OFFSET $3
            """
            params = (strategy_version_id, limit, offset)

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return [self._db_row_to_result(row) for row in rows]

    async def delete_result(self, run_id: UUID) -> None:
        """Delete one non-sweep result row and its artifact directory."""
        async with self._pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT run_id, mode, artifact_uri FROM backtest_results WHERE run_id = $1",
                run_id,
            )
            if row is None:
                parent_row = await conn.fetchrow(
                    "SELECT 1 FROM backtest_results WHERE sweep_parent_run_id = $1 LIMIT 1",
                    run_id,
                )
                if parent_row is not None:
                    raise ValueError("delete_result() does not accept sweep parent IDs")
                return
            if row["mode"] == "sweep":
                raise ValueError("delete_result() does not accept sweep combo run IDs")
            await conn.execute("DELETE FROM backtest_results WHERE run_id = $1", run_id)

        artifact_uri = cast("str | None", row["artifact_uri"])
        path = Path(artifact_uri) if artifact_uri is not None else self._artifact_dir(run_id)
        await run_in_thread_to_completion(self._remove_artifact_dir, path)

    async def persist_sweep(
        self,
        results: Sequence[BacktestResult],
        parent_run_id: UUID,
        replace_existing: bool = False,
    ) -> list[UUID]:
        """Persist a sweep result batch."""
        self._validate_sweep_results(results, parent_run_id)
        parent_dir = self._artifact_dir(parent_run_id)
        backup_dir: Path | None = None
        run_ids: list[UUID] = []
        write_started = False

        def move_to_backup() -> None:
            # Cancellation can discard the return value of an awaited move.
            nonlocal backup_dir
            backup_dir = self._move_artifact_dir_to_backup(parent_dir)

        def undo() -> None:
            if backup_dir is not None:
                self._restore_artifact_dir_backup(backup_dir, parent_dir)
            elif write_started:
                self._remove_artifact_dir(parent_dir)

        def drop_backup() -> None:
            if backup_dir is not None:
                self._remove_artifact_dir(backup_dir)

        async with self._artifact_transaction(lambda: parent_dir, undo, drop_backup) as conn:
            await self._lock_sweep_parent(conn, parent_run_id)
            if not replace_existing and await self._sweep_parent_exists(conn, parent_run_id):
                raise ValueError("persist_sweep() rejects existing sweep parents unless replace_existing=True")

            if replace_existing:
                await run_in_thread_to_completion(move_to_backup)
                await conn.execute("DELETE FROM backtest_results WHERE sweep_parent_run_id = $1", parent_run_id)

            for result in results:
                row = await self._insert_result_row(conn, result)
                run_ids.append(cast("UUID", row["run_id"]))

            write_started = True
            artifact_uri, manifests = await run_in_thread_to_completion(
                self._write_sweep_artifacts, parent_run_id, results, run_ids
            )
            for run_id in run_ids:
                await self._update_artifact_metadata(conn, run_id, artifact_uri, manifests[run_id])

        await run_in_thread_to_completion(drop_backup)

        for result, run_id in zip(results, run_ids, strict=True):
            result.run_id = run_id
            result.artifact_uri = artifact_uri
            result.artifact_manifest = manifests[run_id]
        return run_ids

    async def sweep_parent_exists(self, parent_run_id: UUID) -> bool:
        """Return whether a sweep parent row or artifact directory exists."""
        async with self._pool.acquire() as conn:
            return await self._sweep_parent_exists(conn, parent_run_id)

    async def list_sweeps(
        self,
        strategy_version_id: UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List persisted sweep parent runs."""
        if strategy_version_id is None:
            query = _LIST_SWEEPS_QUERY
            params: tuple[Any, ...] = (limit, offset)
        else:
            query = _LIST_SWEEPS_FOR_STRATEGY_QUERY
            params = (strategy_version_id, limit, offset)

        async with self._pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return [_sweep_history_row(row) for row in rows]

    async def sweep_summary(self, parent_run_id: UUID) -> dict[str, Any] | None:
        """Return one sweep parent summary."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM backtest_results
                WHERE mode = 'sweep' AND sweep_parent_run_id = $1
                ORDER BY sweep_rank ASC
                """,
                parent_run_id,
            )
        if not rows:
            return None

        history = _sweep_history_from_rows(rows)
        best = rows[0]
        return {
            **history,
            "best_run_id": cast("UUID", best["run_id"]),
            "best_metrics": _best_metrics(best),
        }

    async def list_sweep_results(
        self,
        parent_run_id: UUID,
        include_artifacts: bool = False,
    ) -> list[BacktestResult]:
        """List combo results for one sweep parent."""
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM backtest_results
                WHERE mode = 'sweep' AND sweep_parent_run_id = $1
                ORDER BY sweep_rank ASC
                """,
                parent_run_id,
            )
        if include_artifacts:
            return await run_in_thread_to_completion(lambda: [self._db_row_to_detail_result(row) for row in rows])
        return [self._db_row_to_result(row) for row in rows]

    async def delete_sweep(self, parent_run_id: UUID) -> None:
        """Delete a sweep parent and all combo rows."""
        async with self._pool.acquire() as conn, conn.transaction():
            row = await conn.fetchrow(
                "SELECT run_id, mode FROM backtest_results WHERE run_id = $1",
                parent_run_id,
            )
            if row is not None:
                if row["mode"] == "sweep":
                    raise ValueError("delete_sweep() does not accept sweep combo run IDs")
                raise ValueError("delete_sweep() does not accept non-sweep result run IDs")
            await conn.execute(
                "DELETE FROM backtest_results WHERE mode = 'sweep' AND sweep_parent_run_id = $1",
                parent_run_id,
            )

        await run_in_thread_to_completion(self._remove_artifact_dir, self._artifact_dir(parent_run_id))

    async def list_orphan_artifacts(self) -> list[Path]:
        """Return execution artifact directories with no result row reference."""
        if not await run_in_thread_to_completion(self._execution_root.exists):
            return []

        referenced = await self._referenced_artifact_dirs()
        return await run_in_thread_to_completion(self._scan_orphans, referenced)

    def _scan_orphans(self, referenced: set[Path]) -> list[Path]:
        orphans = []
        for child in self._execution_root.iterdir():
            if child.is_dir() and _normalized_path(child) not in referenced:
                orphans.append(child)
        return sorted(orphans)

    async def purge_orphan_artifacts(self) -> list[Path]:
        """Remove execution artifact directories with no result row reference."""
        orphans = await self.list_orphan_artifacts()
        for path in orphans:
            await run_in_thread_to_completion(self._remove_artifact_dir, path)
        return orphans

    def _write_artifacts(self, run_id: UUID, result: BacktestResult) -> tuple[str, dict[str, Any]]:
        artifact_dir = self._artifact_dir(run_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        artifacts: dict[str, dict[str, Any]] = {}
        artifacts["orders"] = self._write_artifact_file(
            artifact_dir=artifact_dir,
            filename="orders.parquet",
            kind="orders",
            models=result.orders or [],
            model_type=OrderRecord,
        )
        artifacts["fills"] = self._write_artifact_file(
            artifact_dir=artifact_dir,
            filename="fills.parquet",
            kind="fills",
            models=result.fills or [],
            model_type=FillRecord,
        )
        artifacts["equity_curve"] = self._write_artifact_file(
            artifact_dir=artifact_dir,
            filename="equity_curve.parquet",
            kind="equity_curve",
            models=result.equity_curve or [],
            model_type=EquityCurvePoint,
        )

        artifact_uri = str(artifact_dir)
        manifest = {
            "manifest_version": _MANIFEST_VERSION,
            "layout": "single",
            "base_uri": artifact_uri,
            "created_at": datetime.now(UTC).isoformat(),
            "run_id": str(run_id),
            "result": {"promotion_grade": result.promotion_grade},
            "artifacts": artifacts,
        }
        return artifact_uri, manifest

    def _write_sweep_artifacts(
        self,
        parent_run_id: UUID,
        results: Sequence[BacktestResult],
        run_ids: Sequence[UUID],
    ) -> tuple[str, dict[UUID, dict[str, Any]]]:
        artifact_dir = self._artifact_dir(parent_run_id)
        artifact_dir.mkdir(parents=True, exist_ok=True)

        artifacts_by_combo: dict[UUID, dict[str, dict[str, Any]]] = {run_id: {} for run_id in run_ids}
        for filename, kind, model_type in (
            ("orders.parquet", "orders", OrderRecord),
            ("fills.parquet", "fills", FillRecord),
            ("equity_curve.parquet", "equity_curve", EquityCurvePoint),
        ):
            entries = self._write_sweep_artifact_file(
                artifact_dir=artifact_dir,
                filename=filename,
                kind=kind,
                model_type=model_type,
                parent_run_id=parent_run_id,
                results=results,
                run_ids=run_ids,
            )
            for run_id, entry in entries.items():
                artifacts_by_combo[run_id][kind] = entry

        artifact_uri = str(artifact_dir)
        created_at = datetime.now(UTC).isoformat()
        manifests: dict[UUID, dict[str, Any]] = {}
        for result, run_id in zip(results, run_ids, strict=True):
            combo_id = _sweep_combo_id(result)
            manifests[run_id] = {
                "manifest_version": _MANIFEST_VERSION,
                "layout": "sweep",
                "base_uri": artifact_uri,
                "created_at": created_at,
                "parent_run_id": str(parent_run_id),
                "run_id": str(run_id),
                "combo_id": combo_id,
                "result": {"promotion_grade": result.promotion_grade},
                "artifacts": artifacts_by_combo[run_id],
            }
        return artifact_uri, manifests

    def _read_artifacts(
        self,
        artifact_manifest: dict[str, Any] | None,
    ) -> tuple[list[OrderRecord] | None, list[FillRecord] | None, list[EquityCurvePoint] | None]:
        if artifact_manifest is None:
            return None, None, None

        base_uri = Path(cast("str", artifact_manifest["base_uri"]))
        artifacts = cast("dict[str, dict[str, Any]]", artifact_manifest.get("artifacts", {}))
        orders = self._read_artifact_file(base_uri, artifacts.get("orders"), OrderRecord)
        fills = self._read_artifact_file(base_uri, artifacts.get("fills"), FillRecord)
        equity_curve = self._read_artifact_file(base_uri, artifacts.get("equity_curve"), EquityCurvePoint)
        return orders, fills, equity_curve

    def _result_to_db_row(self, result: BacktestResult) -> dict[str, Any]:
        bindings = result.bindings
        sweep_projection = _sweep_projection(result)
        trading_statistics = result.trading_statistics or TradingStatistics(
            total_pnl=result.total_pnl,
            sharpe_ratio=result.sharpe_ratio,
            max_drawdown=result.max_drawdown,
            profit_factor=result.profit_factor,
            win_rate=result.win_rate,
            total_trades=result.total_trades,
        )
        return {
            "strategy_version_id": bindings.strategy_version_id,
            "model_version_ids": [str(model_id) for model_id in bindings.model_version_ids],
            "dataset_version_id": bindings.dataset_version_id,
            "feature_set_version_id": bindings.feature_set_version_id,
            "risk_profile_id": bindings.risk_profile_id,
            "bindings_json": _to_jsonb(bindings.model_dump(mode="json")),
            "mode": result.mode,
            "symbol": result.symbol,
            "interval": result.interval,
            "start_date": result.start_date,
            "end_date": result.end_date,
            "initial_cash": result.initial_cash,
            "total_pnl": result.total_pnl,
            "total_return": None,
            "sharpe_ratio": result.sharpe_ratio,
            "max_drawdown": result.max_drawdown,
            "win_rate": result.win_rate,
            "total_trades": result.total_trades,
            "profit_factor": result.profit_factor,
            "trading_statistics": _to_jsonb(trading_statistics.model_dump(mode="json")),
            "sweep_metadata": _to_jsonb(result.sweep_metadata),
            "run_settings": _to_jsonb(result.run_settings.model_dump() if result.run_settings else None),
            "sweep_parent_run_id": sweep_projection["parent_run_id"],
            "sweep_combo_id": sweep_projection["combo_id"],
            "sweep_rank": sweep_projection["rank"],
            "optimizer_target": sweep_projection["optimizer_target"],
            "use_platform_portfolio": result.use_platform_portfolio,
            "duration_seconds": result.duration_seconds,
            "created_at": result.created_at,
        }

    def _validate_sweep_results(self, results: Sequence[BacktestResult], parent_run_id: UUID) -> None:
        if not results:
            raise ValueError("persist_sweep() requires at least one sweep result")

        combo_ids: set[str] = set()
        ranks: set[int] = set()
        for result in results:
            if result.mode != "sweep":
                raise ValueError("persist_sweep() accepts sweep-mode results only")
            if result.run_id is not None:
                raise ValueError("BacktestResult.run_id must be unset before sweep persistence")
            projection = _sweep_projection(result)
            if projection["parent_run_id"] != parent_run_id:
                raise ValueError("Sweep result parent_run_id does not match persist_sweep() parent_run_id")
            combo_id = cast("str", projection["combo_id"])
            rank = cast("int", projection["rank"])
            if combo_id in combo_ids:
                raise ValueError("Sweep combo IDs must be unique within a parent sweep")
            if rank in ranks:
                raise ValueError("Sweep ranks must be unique within a parent sweep")
            combo_ids.add(combo_id)
            ranks.add(rank)

    def _db_row_to_result(self, row: Any) -> BacktestResult:
        artifact_manifest = _decode_jsonb(row["artifact_manifest"])
        bindings_payload = _decode_jsonb(row["bindings_json"]) or {}
        trading_statistics_payload = _decode_jsonb(row["trading_statistics"])
        sweep_metadata = _decode_jsonb(row["sweep_metadata"])
        run_settings_payload = _decode_jsonb(row["run_settings"])

        return BacktestResult(
            run_id=cast("UUID", row["run_id"]),
            mode=cast("Any", row["mode"]),
            promotion_grade=_promotion_grade_from_manifest(artifact_manifest),
            total_pnl=cast("float", row["total_pnl"]),
            sharpe_ratio=cast("float", row["sharpe_ratio"]),
            max_drawdown=cast("float", row["max_drawdown"]),
            profit_factor=cast("float | None", row["profit_factor"]),
            win_rate=cast("float", row["win_rate"]),
            total_trades=cast("int", row["total_trades"]),
            initial_cash=cast("float", row["initial_cash"]),
            symbol=cast("str", row["symbol"]),
            interval=cast("str", row["interval"]),
            start_date=cast("datetime", row["start_date"]),
            end_date=cast("datetime", row["end_date"]),
            use_platform_portfolio=cast("bool", row["use_platform_portfolio"]),
            bindings=VersionBindings.model_validate(bindings_payload),
            trading_statistics=TradingStatistics.model_validate(trading_statistics_payload)
            if trading_statistics_payload is not None
            else None,
            artifact_uri=cast("str | None", row["artifact_uri"]),
            artifact_manifest=artifact_manifest,
            sweep_metadata=sweep_metadata,
            run_settings=RunSettings.model_validate(run_settings_payload) if run_settings_payload is not None else None,
            created_at=cast("datetime", row["created_at"]),
            duration_seconds=cast("float", row["duration_seconds"]),
        )

    def _db_row_to_detail_result(self, row: Any) -> BacktestResult:
        result = self._db_row_to_result(row)
        orders, fills, equity_curve = self._read_artifacts(result.artifact_manifest)
        return result.model_copy(update={"orders": orders, "fills": fills, "equity_curve": equity_curve})

    async def _insert_result_row(self, conn: Any, result: BacktestResult) -> Any:
        db_row = self._result_to_db_row(result)
        return await conn.fetchrow(
            """
            INSERT INTO backtest_results (
                strategy_version_id,
                model_version_ids,
                dataset_version_id,
                feature_set_version_id,
                risk_profile_id,
                bindings_json,
                mode,
                symbol,
                interval,
                start_date,
                end_date,
                initial_cash,
                total_pnl,
                total_return,
                sharpe_ratio,
                max_drawdown,
                win_rate,
                total_trades,
                profit_factor,
                trading_statistics,
                artifact_uri,
                artifact_manifest,
                sweep_metadata,
                sweep_parent_run_id,
                sweep_combo_id,
                sweep_rank,
                optimizer_target,
                use_platform_portfolio,
                duration_seconds,
                created_at,
                run_settings
            ) VALUES (
                $1::uuid,
                $2::text[],
                $3::uuid,
                $4::uuid,
                $5::uuid,
                $6::jsonb,
                $7,
                $8,
                $9,
                $10,
                $11,
                $12,
                $13,
                $14,
                $15,
                $16,
                $17,
                $18,
                $19,
                $20::jsonb,
                NULL,
                NULL,
                $21::jsonb,
                $22::uuid,
                $23,
                $24,
                $25,
                $26,
                $27,
                $28,
                $29::jsonb
            )
            RETURNING run_id
            """,
            db_row["strategy_version_id"],
            db_row["model_version_ids"],
            db_row["dataset_version_id"],
            db_row["feature_set_version_id"],
            db_row["risk_profile_id"],
            db_row["bindings_json"],
            db_row["mode"],
            db_row["symbol"],
            db_row["interval"],
            db_row["start_date"],
            db_row["end_date"],
            db_row["initial_cash"],
            db_row["total_pnl"],
            db_row["total_return"],
            db_row["sharpe_ratio"],
            db_row["max_drawdown"],
            db_row["win_rate"],
            db_row["total_trades"],
            db_row["profit_factor"],
            db_row["trading_statistics"],
            db_row["sweep_metadata"],
            db_row["sweep_parent_run_id"],
            db_row["sweep_combo_id"],
            db_row["sweep_rank"],
            db_row["optimizer_target"],
            db_row["use_platform_portfolio"],
            db_row["duration_seconds"],
            db_row["created_at"],
            db_row["run_settings"],
        )

    async def _lock_sweep_parent(self, conn: Any, parent_run_id: UUID) -> None:
        key1, key2 = _advisory_lock_keys(parent_run_id)
        await conn.execute("SELECT pg_advisory_xact_lock($1::integer, $2::integer)", key1, key2)

    async def _sweep_parent_exists(self, conn: Any, parent_run_id: UUID) -> bool:
        row = await conn.fetchrow(
            "SELECT 1 FROM backtest_results WHERE sweep_parent_run_id = $1 LIMIT 1",
            parent_run_id,
        )
        return row is not None or await run_in_thread_to_completion(self._artifact_dir(parent_run_id).exists)

    async def _update_artifact_metadata(
        self,
        conn: Any,
        run_id: UUID,
        artifact_uri: str,
        artifact_manifest: dict[str, Any],
    ) -> None:
        await conn.execute(
            """
            UPDATE backtest_results
            SET artifact_uri = $2,
                artifact_manifest = $3::jsonb
            WHERE run_id = $1
            """,
            run_id,
            artifact_uri,
            _to_jsonb(artifact_manifest),
        )

    def _write_artifact_file(
        self,
        *,
        artifact_dir: Path,
        filename: str,
        kind: str,
        models: Sequence[BaseModel],
        model_type: type[BaseModel],
    ) -> dict[str, Any]:
        path = artifact_dir / filename
        columns = list(model_type.model_fields)
        rows = [_artifact_row(model, columns) for model in models]
        data = _artifact_frame(rows, columns, model_type)
        tmp = path.with_suffix(".tmp")
        data.write_parquet(tmp, compression="zstd", compression_level=3)
        os.replace(tmp, path)
        return {
            "path": filename,
            "kind": kind,
            "row_count": len(rows),
            "schema_version": _ARTIFACT_SCHEMA_VERSION,
            "columns": columns,
        }

    def _write_sweep_artifact_file(
        self,
        *,
        artifact_dir: Path,
        filename: str,
        kind: str,
        model_type: type[BaseModel],
        parent_run_id: UUID,
        results: Sequence[BacktestResult],
        run_ids: Sequence[UUID],
    ) -> dict[UUID, dict[str, Any]]:
        path = artifact_dir / filename
        identity_columns = ["parent_run_id", "run_id", "combo_id"]
        model_columns = list(model_type.model_fields)
        columns = [*identity_columns, *model_columns]
        rows: list[dict[str, Any]] = []
        row_counts: dict[UUID, int] = {}

        for result, run_id in zip(results, run_ids, strict=True):
            combo_id = _sweep_combo_id(result)
            models = cast("Sequence[BaseModel]", getattr(result, kind) or [])
            row_counts[run_id] = len(models)
            for model in models:
                row = {
                    "parent_run_id": str(parent_run_id),
                    "run_id": str(run_id),
                    "combo_id": combo_id,
                }
                row.update(_artifact_row(model, model_columns))
                rows.append(row)

        data = _artifact_frame(rows, columns, model_type)
        tmp = path.with_suffix(".tmp")
        data.write_parquet(tmp, compression="zstd", compression_level=3)
        os.replace(tmp, path)

        entries: dict[UUID, dict[str, Any]] = {}
        for result, run_id in zip(results, run_ids, strict=True):
            combo_id = _sweep_combo_id(result)
            entries[run_id] = {
                "path": filename,
                "kind": kind,
                "row_count": row_counts[run_id],
                "schema_version": _ARTIFACT_SCHEMA_VERSION,
                "columns": model_columns,
                "identity_columns": identity_columns,
                "row_filter": {
                    "parent_run_id": str(parent_run_id),
                    "run_id": str(run_id),
                    "combo_id": combo_id,
                },
            }
        return entries

    def _read_artifact_file(
        self,
        base_uri: Path,
        entry: dict[str, Any] | None,
        model_type: type[BaseModel],
    ) -> list[Any] | None:
        if entry is None:
            return None
        if cast("int", entry.get("row_count", 0)) == 0:
            return []
        path = base_uri / cast("str", entry["path"])
        data = pl.read_parquet(path)
        row_filter = entry.get("row_filter")
        if isinstance(row_filter, dict):
            for column, value in row_filter.items():
                data = data.filter(pl.col(str(column)) == str(value))

        # A file written before the model changed can lack a field, which then takes the model's default, or hold a
        # column that the model no longer has, which is left out.
        columns = [column for column in model_type.model_fields if column in data.columns]
        rows = data.select(columns).to_dicts()
        for column in _mapping_fields(model_type):
            if column in columns:
                for row in rows:
                    row[column] = _decode_jsonb(row[column])
        return [model_type.model_validate(row) for row in rows]

    def _artifact_dir(self, run_id: UUID) -> Path:
        return self._execution_root / str(run_id)

    def _remove_artifact_dir(self, path: Path) -> None:
        shutil.rmtree(path, ignore_errors=True)

    def _move_artifact_dir_to_backup(self, path: Path) -> Path | None:
        if not path.exists():
            return None
        backup = path.with_name(f".{path.name}.replace-{uuid4().hex}")
        shutil.move(str(path), str(backup))
        return backup

    def _restore_artifact_dir_backup(self, backup: Path, path: Path) -> None:
        if not backup.exists():
            return
        self._remove_artifact_dir(path)
        shutil.move(str(backup), str(path))

    async def _referenced_artifact_dirs(self) -> set[Path]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT run_id, mode, artifact_uri, sweep_parent_run_id
                FROM backtest_results
                """
            )

        return await run_in_thread_to_completion(self._normalized_artifact_dirs, rows)

    def _normalized_artifact_dirs(self, rows: Sequence[asyncpg.Record]) -> set[Path]:
        referenced: set[Path] = set()
        for row in rows:
            artifact_uri = cast("str | None", row["artifact_uri"])
            if artifact_uri is not None:
                referenced.add(_normalized_path(Path(artifact_uri)))
            elif row["mode"] == "sweep":
                parent_run_id = cast("UUID | None", row["sweep_parent_run_id"])
                if parent_run_id is not None:
                    referenced.add(_normalized_path(self._artifact_dir(parent_run_id)))
            else:
                referenced.add(_normalized_path(self._artifact_dir(cast("UUID", row["run_id"]))))
        return referenced


_LIST_SWEEPS_SELECT = """
    SELECT
        sweep_parent_run_id AS parent_run_id,
        (array_agg(strategy_version_id ORDER BY sweep_rank ASC))[1] AS strategy_version_id,
        (array_agg(symbol ORDER BY sweep_rank ASC))[1] AS symbol,
        (array_agg(interval ORDER BY sweep_rank ASC))[1] AS interval,
        (array_agg(start_date ORDER BY sweep_rank ASC))[1] AS start_date,
        (array_agg(end_date ORDER BY sweep_rank ASC))[1] AS end_date,
        COUNT(*)::integer AS total_combinations,
        (array_agg(optimizer_target ORDER BY sweep_rank ASC))[1] AS optimizer_target,
        MAX(created_at) AS created_at
    FROM backtest_results
    WHERE mode = 'sweep'
"""

_LIST_SWEEPS_QUERY = f"""
{_LIST_SWEEPS_SELECT}
    GROUP BY sweep_parent_run_id
    ORDER BY MAX(created_at) DESC
    LIMIT $1 OFFSET $2
"""

_LIST_SWEEPS_FOR_STRATEGY_QUERY = f"""
{_LIST_SWEEPS_SELECT}
      AND strategy_version_id = $1
    GROUP BY sweep_parent_run_id
    ORDER BY MAX(created_at) DESC
    LIMIT $2 OFFSET $3
"""


def _mapping_fields(model_type: type[BaseModel]) -> list[str]:
    """Return the names of the model's mapping fields, which an artifact file holds as JSON text."""
    return [
        name
        for name, field in model_type.model_fields.items()
        if any(get_origin(kind) is dict for kind in (field.annotation, *get_args(field.annotation)))
    ]


def _artifact_frame(rows: list[dict[str, Any]], columns: list[str], model_type: type[BaseModel]) -> pl.DataFrame:
    """Build an artifact file's table; a mapping field is a text column even when every row is null."""
    text_columns = {column: pl.String() for column in _mapping_fields(model_type)}
    if not rows:
        return pl.DataFrame({column: [] for column in columns}, schema_overrides=text_columns)
    return pl.DataFrame(rows, schema_overrides=text_columns).select(columns)


def _artifact_row(model: BaseModel, columns: Sequence[str]) -> dict[str, Any]:
    dumped = model.model_dump(mode="python")
    return {column: _artifact_value(dumped.get(column)) for column in columns}


def _artifact_value(value: Any) -> Any:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, list):
        return [_artifact_value(item) for item in value]
    if isinstance(value, dict):
        return _to_jsonb(value)
    return value


def _to_jsonb(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, allow_nan=False, sort_keys=True)


def _decode_jsonb(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, str):
        loaded = json.loads(value)
        return cast("dict[str, Any]", loaded)
    return cast("dict[str, Any]", value)


def _sweep_projection(result: BacktestResult) -> dict[str, Any]:
    if result.mode != "sweep":
        if result.sweep_metadata is not None:
            raise ValueError("Non-sweep results must not include sweep metadata")
        return {
            "parent_run_id": None,
            "combo_id": None,
            "rank": None,
            "optimizer_target": None,
        }

    metadata = result.sweep_metadata
    if not isinstance(metadata, dict):
        raise ValueError("Sweep results require sweep_metadata")

    try:
        parent_run_id = UUID(str(metadata["parent_run_id"]))
        combo_id = str(metadata["combo_id"])
        rank = int(metadata["rank"])
        optimizer_target = str(metadata["optimizer_target"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Sweep metadata must include parent_run_id, combo_id, rank, and optimizer_target") from exc

    if not combo_id:
        raise ValueError("Sweep combo_id must be non-empty")
    if rank < 1:
        raise ValueError("Sweep rank must be positive")
    if not optimizer_target:
        raise ValueError("Sweep optimizer_target must be non-empty")

    return {
        "parent_run_id": parent_run_id,
        "combo_id": combo_id,
        "rank": rank,
        "optimizer_target": optimizer_target,
    }


def _sweep_combo_id(result: BacktestResult) -> str:
    return cast("str", _sweep_projection(result)["combo_id"])


def _sweep_history_row(row: Any) -> dict[str, Any]:
    return {
        "parent_run_id": cast("UUID", row["parent_run_id"]),
        "strategy_version_id": cast("UUID | None", row["strategy_version_id"]),
        "symbol": cast("str", row["symbol"]),
        "interval": cast("str", row["interval"]),
        "start_date": cast("datetime", row["start_date"]),
        "end_date": cast("datetime", row["end_date"]),
        "total_combinations": int(row["total_combinations"]),
        "optimizer_target": cast("str", row["optimizer_target"]),
        "created_at": cast("datetime", row["created_at"]),
    }


def _sweep_history_from_rows(rows: Sequence[Any]) -> dict[str, Any]:
    first = rows[0]
    latest_created_at = max(cast("datetime", row["created_at"]) for row in rows)
    return {
        "parent_run_id": cast("UUID", first["sweep_parent_run_id"]),
        "strategy_version_id": cast("UUID | None", first["strategy_version_id"]),
        "symbol": cast("str", first["symbol"]),
        "interval": cast("str", first["interval"]),
        "start_date": cast("datetime", first["start_date"]),
        "end_date": cast("datetime", first["end_date"]),
        "total_combinations": len(rows),
        "optimizer_target": cast("str", first["optimizer_target"]),
        "created_at": latest_created_at,
    }


def _best_metrics(row: Any) -> dict[str, Any]:
    return {
        "total_pnl": cast("float", row["total_pnl"]),
        "sharpe_ratio": cast("float", row["sharpe_ratio"]),
        "max_drawdown": cast("float", row["max_drawdown"]),
        "profit_factor": cast("float | None", row["profit_factor"]),
        "win_rate": cast("float", row["win_rate"]),
        "total_trades": cast("int", row["total_trades"]),
    }


def _normalized_path(path: Path) -> Path:
    return path.resolve(strict=False)


def _advisory_lock_keys(parent_run_id: UUID) -> tuple[int, int]:
    folded = (parent_run_id.int >> 64) ^ (parent_run_id.int & ((1 << 64) - 1))
    return _signed_int32(folded >> 32), _signed_int32(folded & 0xFFFFFFFF)


def _signed_int32(value: int) -> int:
    masked = value & 0xFFFFFFFF
    return masked - (1 << 32) if masked >= (1 << 31) else masked


def _promotion_grade_from_manifest(artifact_manifest: dict[str, Any] | None) -> bool:
    if artifact_manifest is None:
        return False
    result_metadata = artifact_manifest.get("result")
    if not isinstance(result_metadata, dict):
        return False
    return bool(result_metadata.get("promotion_grade", False))
