# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.




"""Experiment tracker with lifecycle FSM and comparison support."""

from __future__ import annotations

import asyncio
import json
import math
import threading
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import asyncpg
import structlog

from cadlag_ce.core.exceptions import InvalidRequestError
from cadlag_ce.core.user_code import storable
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

logger = structlog.get_logger(__name__)

EXPERIMENT_STATUSES = frozenset({"RUNNING", "COMPLETED", "FAILED"})

_MIN_METRICS = frozenset({"loss", "mae", "rmse"})
_MAX_METRICS = frozenset({"accuracy", "f1_score", "precision", "recall", "auc_roc"})


@dataclass
class Experiment:
    """DDL source: experiments."""

    id: str
    name: str
    model_version: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    hyperparams: dict[str, Any] = field(default_factory=dict)
    status: str = "RUNNING"
    started_at: str | None = None
    completed_at: str | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class ExperimentMetric:
    """DDL source: experiment_metrics."""

    id: str
    experiment_id: str
    epoch: int
    metric_name: str
    metric_value: float
    logged_at: str | None = None


@dataclass
class ExperimentArtifact:
    """DDL source: experiment_artifacts."""

    id: str
    experiment_id: str
    artifact_type: str
    artifact_path: str
    created_at: str | None = None


@dataclass
class RegisterExperimentRequest:
    name: str
    model_version: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    hyperparams: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] | None = None


@dataclass
class ComparisonResult:
    experiment_ids: list[str]
    metrics: dict[str, dict[str, float]]
    best_per_metric: dict[str, str]
    metadata: dict[str, Any] | None = None


class ExperimentTracker:
    """Registry for experiment lifecycle management and metric tracking."""

    def __init__(self, pool: asyncpg.Pool, audit: Any) -> None:
        self.pool = pool
        self.audit = audit

    async def log_experiment(self, req: RegisterExperimentRequest) -> Experiment:
        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """INSERT INTO experiments
                       (name, model_version, dataset_version_id,
                        feature_set_version_id, hyperparams, status, metadata)
                       VALUES ($1, $2, $3::uuid, $4::uuid, $5::jsonb, 'RUNNING', $6::jsonb)
                       RETURNING *""",
                    req.name,
                    req.model_version,
                    UUID(req.dataset_version_id) if req.dataset_version_id else None,
                    UUID(req.feature_set_version_id) if req.feature_set_version_id else None,
                    json.dumps(req.hyperparams),
                    json.dumps(req.metadata) if req.metadata else None,
                )
        except asyncpg.ForeignKeyViolationError as exc:
            field = {
                "experiments_dataset_version_id_fkey": "dataset_version_id",
                "experiments_feature_set_version_id_fkey": "feature_set_version_id",
            }.get(exc.constraint_name)
            if field is None:
                raise
            raise InvalidRequestError(f"Experiment reference {field} not found.") from exc

        exp = self._row_to_experiment(row)

        await self.audit.log(
            entity_type="experiment",
            entity_id=exp.id,
            action="log_experiment",
            new_value={"status": "RUNNING", "name": exp.name},
        )

        return exp

    async def get_experiment(self, experiment_id: str) -> Experiment:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM experiments WHERE id = $1::uuid",
                UUID(experiment_id),
            )
        if row is None:
            raise ValueError(f"Experiment '{experiment_id}' not found")
        return self._row_to_experiment(row)

    async def list_experiments(
        self,
        status: str | None = None,
        model_version: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Experiment]:
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if status is not None:
            conditions.append(f"status = ${idx}")
            params.append(status)
            idx += 1
        if model_version is not None:
            conditions.append(f"model_version = ${idx}")
            params.append(model_version)
            idx += 1

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = f"SELECT * FROM experiments {where_clause} ORDER BY started_at DESC LIMIT ${idx} OFFSET ${idx + 1}"
        params.extend([limit, offset])

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        return [self._row_to_experiment(r) for r in rows]

    async def log_metric(
        self,
        experiment_id: str,
        epoch: int,
        metric_name: str,
        metric_value: float,
    ) -> ExperimentMetric:
        try:
            async with self.pool.acquire() as conn:
                row = await conn.fetchrow(
                    """INSERT INTO experiment_metrics
                       (experiment_id, epoch, metric_name, metric_value)
                       VALUES ($1::uuid, $2, $3, $4)
                       RETURNING *""",
                    UUID(experiment_id),
                    epoch,
                    storable(metric_name),
                    metric_value,
                )
        except asyncpg.ForeignKeyViolationError as exc:
            if exc.constraint_name != "experiment_metrics_experiment_id_fkey":
                raise
            raise ValueError(f"Experiment '{experiment_id}' not found") from exc

        return self._row_to_metric(row)

    async def complete(
        self,
        experiment_id: str,
        final_metrics: dict[str, float] | None = None,
    ) -> Experiment:
        current = await self.get_experiment(experiment_id)

        if current.status == "COMPLETED":
            return current
        if current.status == "FAILED":
            raise InvalidTransitionError("Cannot transition experiment from 'FAILED' to 'COMPLETED'.")

        metadata = dict(current.metadata) if current.metadata else {}
        if final_metrics is not None:
            metadata["final_metrics"] = storable(final_metrics)

        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """UPDATE experiments
                   SET status = 'COMPLETED',
                       completed_at = now(),
                       metadata = $2::jsonb
                   WHERE id = $1::uuid
                   RETURNING *""",
                UUID(experiment_id),
                json.dumps(metadata),
            )

        exp = self._row_to_experiment(row)

        await self.audit.log(
            entity_type="experiment",
            entity_id=exp.id,
            action="status_change:RUNNING->COMPLETED",
            actor="system",
            old_value={"status": "RUNNING"},
            new_value={"status": "COMPLETED"},
        )

        return exp

    async def fail(
        self,
        experiment_id: str,
        error_detail: str,
    ) -> Experiment:
        current = await self.get_experiment(experiment_id)

        if current.status == "FAILED":
            return current
        if current.status == "COMPLETED":
            raise InvalidTransitionError("Cannot transition experiment from 'COMPLETED' to 'FAILED'.")

        metadata = dict(current.metadata) if current.metadata else {}
        error_detail = storable(error_detail)
        metadata["error_detail"] = error_detail

        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """UPDATE experiments
                   SET status = 'FAILED',
                       completed_at = now(),
                       metadata = $2::jsonb
                   WHERE id = $1::uuid
                   RETURNING *""",
                UUID(experiment_id),
                json.dumps(metadata),
            )

        exp = self._row_to_experiment(row)

        await self.audit.log(
            entity_type="experiment",
            entity_id=exp.id,
            action="status_change:RUNNING->FAILED",
            actor="system",
            old_value={"status": "RUNNING"},
            new_value={"status": "FAILED", "error_detail": error_detail},
        )

        return exp

    async def compare_experiments(self, experiment_ids: list[str]) -> ComparisonResult:
        experiments: list[Experiment] = []
        for eid in experiment_ids:
            experiments.append(await self.get_experiment(eid))

        if not experiment_ids:
            return ComparisonResult(experiment_ids=[], metrics={}, best_per_metric={}, metadata=None)

        uuid_ids = [UUID(eid) for eid in experiment_ids]

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT DISTINCT ON (experiment_id, metric_name)
                          experiment_id, metric_name, metric_value, epoch
                   FROM experiment_metrics
                   WHERE experiment_id = ANY($1::uuid[])
                   ORDER BY experiment_id, metric_name, epoch DESC""",
                uuid_ids,
            )

        metrics_by_name: dict[str, dict[str, float]] = {}

        for r in rows:
            eid = str(r["experiment_id"])
            mname = r["metric_name"]
            mval = float(r["metric_value"])
            # A value that is not finite cannot be ranked or returned as a number.
            if not math.isfinite(mval):
                continue
            metrics_by_name.setdefault(mname, {})[eid] = mval

        best_per_metric: dict[str, str] = {}
        for mname, values in metrics_by_name.items():
            if mname in _MIN_METRICS:
                best_eid = min(values, key=lambda k: values[k])
            else:
                best_eid = max(values, key=lambda k: values[k])
            best_per_metric[mname] = best_eid

        return ComparisonResult(
            experiment_ids=[e.id for e in experiments],
            metrics=metrics_by_name,
            best_per_metric=best_per_metric,
            metadata=None,
        )

    def create_callback(self, experiment_id: str) -> _ExperimentCallbackImpl:
        return _ExperimentCallbackImpl(experiment_id, self)

    @staticmethod
    def _row_to_experiment(row: Any) -> Experiment:
        hyperparams = row.get("hyperparams")
        if isinstance(hyperparams, str):
            hyperparams = json.loads(hyperparams)

        metadata = row.get("metadata")
        if isinstance(metadata, str):
            metadata = json.loads(metadata)

        return Experiment(
            id=str(row["id"]),
            name=row["name"],
            model_version=row.get("model_version"),
            dataset_version_id=str(row["dataset_version_id"]) if row.get("dataset_version_id") else None,
            feature_set_version_id=str(row["feature_set_version_id"]) if row.get("feature_set_version_id") else None,
            hyperparams=dict(hyperparams) if hyperparams else {},
            status=row["status"],
            started_at=str(row["started_at"]) if row.get("started_at") else None,
            completed_at=str(row["completed_at"]) if row.get("completed_at") else None,
            metadata=dict(metadata) if metadata else None,
        )

    @staticmethod
    def _row_to_metric(row: Any) -> ExperimentMetric:
        return ExperimentMetric(
            id=str(row["id"]),
            experiment_id=str(row["experiment_id"]),
            epoch=row["epoch"],
            metric_name=row["metric_name"],
            metric_value=float(row["metric_value"]),
            logged_at=str(row["logged_at"]) if row.get("logged_at") else None,
        )


class _ExperimentCallbackImpl:
    """Synchronous facade implementing ExperimentCallback Protocol.

    Captures the running event loop in __init__, maintains local terminal
    state under a lock, and schedules async work with loop.create_task()
    when called on the loop thread and asyncio.run_coroutine_threadsafe()
    only from non-loop threads.
    """

    def __init__(self, experiment_id: str, tracker: ExperimentTracker) -> None:
        self._experiment_id = experiment_id
        self._tracker = tracker
        self._loop = asyncio.get_running_loop()
        self._loop_thread = threading.current_thread()
        self._lock = threading.Lock()
        self._local_status: str | None = None

    def on_epoch_end(self, epoch: int, metrics: dict[str, float]) -> None:
        tasks = []
        for metric_name, metric_value in metrics.items():
            tasks.append(self._tracker.log_metric(self._experiment_id, epoch, metric_name, metric_value))

        async def _dispatch_all() -> None:
            for t in tasks:
                await t

        self._schedule(_dispatch_all())

    def on_training_end(self, final_metrics: dict[str, float] | None = None) -> None:
        with self._lock:
            if self._local_status == "COMPLETED":
                return
            if self._local_status == "FAILED":
                raise InvalidTransitionError("Cannot transition experiment from 'FAILED' to 'COMPLETED'.")
            self._local_status = "COMPLETED"

        coro = self._tracker.complete(self._experiment_id, final_metrics=final_metrics)
        self._schedule(coro)

    def on_training_failed(self, error_detail: str) -> None:
        with self._lock:
            if self._local_status == "FAILED":
                return
            if self._local_status == "COMPLETED":
                raise InvalidTransitionError("Cannot transition experiment from 'COMPLETED' to 'FAILED'.")
            self._local_status = "FAILED"

        coro = self._tracker.fail(self._experiment_id, error_detail)
        self._schedule(coro)

    def _schedule(self, coro: Any) -> None:
        if threading.current_thread() is self._loop_thread:
            self._loop.create_task(coro)
        else:
            asyncio.run_coroutine_threadsafe(coro, self._loop)


NO_END_REPORTED = "The trainer reported no end of training; its experiment was completed when its model was registered"


class ExperimentWriter:
    """Write the training calls reported for one experiment, one at a time, in the order received.

    Each reported epoch's metrics are written and awaited before the next call. A reported end is held
    until :meth:`finish_success`; a reported failure is kept for :meth:`finish_failure`. A write that
    fails becomes an entry of :attr:`warnings`, and later calls are still written. Create it on the
    event loop's thread and call :meth:`put` there.

    Attributes:
        warnings: What could not be written, one sentence each.
        reported_failure: The detail of a failure the trainer reported, or ``None``.
    """

    def __init__(self, tracker: Any, experiment_id: str) -> None:
        self._tracker = tracker
        self._experiment_id = experiment_id
        self._queue: asyncio.Queue[Any] = asyncio.Queue()
        self._closed = False
        self._reported_end: dict[str, Any] | None = None
        self.reported_failure: str | None = None
        self.warnings: list[str] = []
        self._task = asyncio.get_running_loop().create_task(self._write_all())

    def put(self, event: Any) -> None:
        """Queue one reported call: an epoch, an end or a failure."""
        if not self._closed:
            self._queue.put_nowait(event)

    async def drain(self) -> None:
        """Write every call queued so far, and accept no more."""
        if not self._closed:
            self._closed = True
            self._queue.put_nowait(None)
        await self._task

    async def abort(self) -> None:
        """Accept no more calls, end the write in progress and wait until the writer has stopped.

        Nothing is written after it returns; calls still queued are dropped and the experiment's end is not written.
        """
        self._closed = True
        self._task.cancel()
        await asyncio.wait({self._task})

    async def finish_success(self) -> None:
        """Complete the experiment with the reported final metrics, or with none and a warning if no end was reported."""
        await self.drain()
        if self._reported_end is None:
            self.warnings.append(NO_END_REPORTED)
            final_metrics = None
        else:
            final_metrics = self._reported_end.get("final_metrics")
        await self._settle(
            "COMPLETED", lambda: self._tracker.complete(self._experiment_id, final_metrics=final_metrics)
        )

    async def finish_failure(self, cause: str) -> None:
        """Fail the experiment with the failure the trainer reported, or else with *cause*."""
        await self.drain()
        detail = self.reported_failure if self.reported_failure is not None else cause
        await self._settle("FAILED", lambda: self._tracker.fail(self._experiment_id, detail))

    async def _write_all(self) -> None:
        while (event := await self._queue.get()) is not None:
            kind = event.get("kind") if isinstance(event, dict) else None
            if kind == "epoch":
                await self._write_epoch(int(event["epoch"]), dict(event["metrics"]))
            elif kind == "end" and self.reported_failure is None and self._reported_end is None:
                self._reported_end = event
            elif kind == "failed" and self._reported_end is None and self.reported_failure is None:
                self.reported_failure = str(event.get("error_detail"))

    async def _write_epoch(self, epoch: int, metrics: dict[str, Any]) -> None:
        for name, value in metrics.items():
            try:
                await self._tracker.log_metric(self._experiment_id, epoch, name, float(value))
            except Exception as exc:
                self.warnings.append(f"Metric {name!r} of epoch {epoch} was not stored: {exc}")

    async def _settle(self, status: str, write: Any) -> None:
        try:
            await write()
            return
        except Exception as exc:
            error = exc
        # The write failed: it may still have taken effect, so read the status back. The opposite end is never written.
        try:
            stored = (await self._tracker.get_experiment(self._experiment_id)).status
        except Exception as exc:
            self.warnings.append(
                f"The experiment's end ({status}) may not be stored: {error}; reading it back failed: {exc}"
            )
            return
        if stored != status:
            self.warnings.append(f"The experiment's end ({status}) was not stored: {error}; it is {stored}")
