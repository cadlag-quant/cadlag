# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Pipeline run orchestration and prediction materialization."""

from __future__ import annotations

import asyncio
import json
import threading
from typing import TYPE_CHECKING, Any, TypeVar, cast

import asyncpg
import structlog

from cadlag_ce.core import user_code
from cadlag_ce.core.exceptions import InvalidRequestError, ResourceNotFoundError, TrainingCapacityError
from cadlag_ce.execution.prediction_cache import PredictionCacheService
from cadlag_ce.pipeline.admission import admit_training_request, admit_validation_request
from cadlag_ce.pipeline.training_pipeline import TrainingPipeline, fail_bound_experiment
from cadlag_ce.pipeline.types import (
    PipelineError,
    PipelineResult,
    PipelineRunStatus,
    TrainingPipelineRequest,
    ValidationPipelineRequest,
)
from cadlag_ce.pipeline.validation_pipeline import ValidationPipeline

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence
    from datetime import datetime

    from cadlag_ce.core.protocols import InputShaper
    from cadlag_ce.core.user_code import ChildCall
    from cadlag_ce.data.data_service import DataService
    from cadlag_ce.execution.router import ExecutionRouter
    from cadlag_ce.registry.registry import Registry

logger = structlog.get_logger(__name__)

FacadeT = TypeVar("FacadeT")
CANCELLED = "cancelled"
SHUTDOWN = "shutdown"
# The part of the shutdown wait kept to cancel and await the training runs still going at its end.
_CANCEL_JOIN_SECONDS = 0.5


class RunControl:
    """The stop cause of one pipeline run and the training child attached to it, if any.

    A stop kills an attached training child and prevents late attachments from running.
    Validation checks this control between stages. Materialization only observes shutdown.

    Attributes:
        cause: ``"cancelled"`` or ``"shutdown"`` once the run is stopped, else ``None``.
        took_effect: Whether a stage ended because of the stop; a stage that failed for another reason
            keeps its own outcome.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._call: ChildCall | None = None
        self.cause: str | None = None
        self.took_effect = False
        self._at_shutdown = False

    @property
    def stop_message(self) -> str:
        """The run's error when it is stopped."""
        return "Pipeline run cancelled at server shutdown" if self.cause == SHUTDOWN else "Pipeline run cancelled"

    @property
    def at_shutdown(self) -> bool:
        """Whether the server's shutdown has stopped the run, even after a cancel that came first."""
        return self._at_shutdown

    @property
    def experiment_detail(self) -> str:
        """The reason a stopped run gives its experiment."""
        return "cancelled at server shutdown" if self.cause == SHUTDOWN else "cancelled"

    def interrupted(self, exc: Exception) -> bool:
        """Distinguish a child stopped at shutdown from a failure whose writes are still pending."""
        return self.at_shutdown and (
            (isinstance(exc, user_code.UserCodeStartError) and exc.shutting_down)
            or (isinstance(exc, user_code.UserCodeError) and exc.kind in {"stopped", "killed"})
        )

    def attach(self, call: ChildCall) -> None:
        """Hold the run's running child, killing it at once if the run is already stopped."""
        with self._lock:
            self._call = call
            stopped = self.cause is not None
        if stopped:
            call.kill()

    def detach(self) -> None:
        """Forget the run's child once its call has ended."""
        with self._lock:
            self._call = None

    def stop(self, cause: str) -> None:
        """Stop the run for *cause*, killing the child it is running.

        A later stop keeps the first cause; a shutdown that follows a cancel is still recorded in :attr:`at_shutdown`.
        """
        with self._lock:
            if cause == SHUTDOWN:
                self._at_shutdown = True
            if self.cause is not None:
                return
            self.cause = cause
            call = self._call
        if call is not None:
            call.kill()


_PIPELINE_STAGE_TOTALS: dict[str, int] = {
    "training": len(TrainingPipeline.STAGES),
    "validation": 5,
}


def run_materialization(cache: PredictionCacheService, *inputs: Any) -> int:
    """Resolve a prediction range off the server and accept only its count."""
    from cadlag_ce.execution.router import execution_scratch

    with execution_scratch(cache.data_service, cache.input_shaper, inputs) as payload:
        count = user_code.run("cadlag_ce.pipeline.orchestrator:_materialize", payload, timeout=None)
        if type(count) is not int or count < 0:
            raise RuntimeError("Invalid prediction count from child")
        return count


def _materialize(payload: dict[str, Any]) -> int:
    from cadlag_ce.execution.router import execution_inputs
    from cadlag_ce.execution.simulation_engine import model_environment

    service, inputs = execution_inputs(payload)
    with model_environment(inputs[0], payload["shaper"]) as shaper:
        return len(PredictionCacheService(service, shaper).resolve_predictions(*inputs))


class PipelineOrchestrator:
    """Dispatch and track pipeline runs."""

    def __init__(
        self,
        registry: Registry,
        data_service: DataService,
        execution_router: ExecutionRouter,
        input_shaper: InputShaper,
        max_concurrent_trainings: int = 1,
    ) -> None:
        if max_concurrent_trainings < 1:
            raise ValueError("max_concurrent_trainings must be at least 1")

        self.registry = registry
        self.data_service = data_service
        self.execution_router = execution_router
        self.input_shaper = input_shaper
        self.max_concurrent_trainings = max_concurrent_trainings
        self.training_pipeline = TrainingPipeline(registry, data_service, self)
        self.validation_pipeline = ValidationPipeline(registry, data_service, execution_router, self.run_control)
        self._training_capacity_lock = asyncio.Lock()
        self._in_flight_trainings = 0
        self._cancelled_run_ids: set[str] = set()
        self._tasks: set[asyncio.Task[None]] = set()
        self._run_controls: dict[str, RunControl] = {}
        self._training_tasks: dict[str, asyncio.Task[None]] = {}
        # Each start in progress, with its run's ID once the run exists.
        self._training_starts: dict[asyncio.Task[str], str | None] = {}
        self._training_closed = False
        self._other_closed = False
        self._other_starts: dict[asyncio.Task[str], str | None] = {}
        self._other_tasks: dict[str, asyncio.Task[None]] = {}

    async def start_training(self, request: TrainingPipelineRequest) -> str:
        """Start a training pipeline run and return its run identifier.

        A request that fails admission is refused before it reserves capacity or writes anything. A run
        created after the server began to shut down is ended ``CANCELLED`` without training.
        """

        await admit_training_request(request, self.registry)
        if self._training_closed:
            raise TrainingCapacityError("The server is shutting down. Retry later.", retry_after_seconds=60)
        # The start is tracked from here, with no wait in between, so a shutdown waits for it and its run.
        start = asyncio.create_task(self._begin_training(request))
        self._training_starts[start] = None
        start.add_done_callback(lambda task: self._training_starts.pop(task, None))
        return await asyncio.shield(start)

    async def _begin_training(self, request: TrainingPipelineRequest) -> str:
        await self._reserve_training_capacity()
        try:
            run = await self._create_run(
                "training",
                run_label=request.run_label,
                config={"request_type": "training", "run_label": request.run_label},
            )
        except BaseException:
            await self._release_training_capacity()
            raise

        run_id = str(_read_field(run, "id"))
        if self._training_closed:
            # The server began to shut down while the run was being created: it ends here, without training,
            # within this start, which the shutdown awaits; a cancel received meanwhile stays its first cause.
            control = self.run_control(run_id)
            control.stop(SHUTDOWN)
            try:
                warnings = await fail_bound_experiment(self.registry, request.experiment_id, control.experiment_detail)
                result = PipelineResult(status="CANCELLED", error=control.stop_message, warnings=warnings)
                await self._persist_run_result(run_id, result)
                await self._audit_result(run_id, result)
            finally:
                self._cancelled_run_ids.discard(run_id)
                self._run_controls.pop(run_id, None)
                await self._release_training_capacity()
            return run_id
        # A cancel received while the run was being created stops it from its first stage.
        self.run_control(run_id)
        task = asyncio.create_task(self._guarded_training(run, request))
        self._track_task(task)
        self._training_tasks[run_id] = task
        return run_id

    async def _guarded_training(self, run: Any, request: TrainingPipelineRequest) -> None:
        """Execute a training run and always release its reserved capacity."""

        run_id = str(_read_field(run, "id"))
        try:
            result = await self.training_pipeline.execute(run, request)
        except Exception as exc:
            await self._persist_run_failure(run_id, str(exc))
            await self._audit_run(run_id, "PIPELINE_FAILED", {"status": "FAILED", "error": str(exc)})
        else:
            await self._persist_run_result(run_id, result)
            await self._audit_result(run_id, result)
        finally:
            self._cancelled_run_ids.discard(run_id)
            self._run_controls.pop(run_id, None)
            self._training_tasks.pop(run_id, None)
            await self._release_training_capacity()

    async def start_validation(self, request: ValidationPipelineRequest) -> str:
        """Start a validation pipeline run and return its run identifier.

        A request that fails admission is refused before it writes anything.
        """


        self._check_admission()
        await admit_validation_request(request, self.registry)
        return await self._start_other(
            "validation",
            lambda run: self.validation_pipeline.execute(run, request),
            run_label=request.run_label,
            model_version_id=request.model_version_id,
            dataset_version_id=request.dataset_version_id,
            feature_set_version_id=request.feature_set_version_id,
            config={"request_type": "validation", "run_label": request.run_label},
        )

    def _check_admission(self) -> None:
        if self._other_closed:
            raise TrainingCapacityError("The server is shutting down. Retry later.", retry_after_seconds=60)

    async def _start_other(self, kind: str, work: Callable[[Any], Awaitable[PipelineResult]], **fields: Any) -> str:
        self._check_admission()

        async def begin() -> str:
            run = await self._create_run(kind, **fields)
            run_id = str(_read_field(run, "id"))
            if self._other_closed:
                await self._guarded_other(run, kind, work)
            else:
                task = asyncio.create_task(self._guarded_other(run, kind, work))
                self._other_tasks[run_id] = task
                self._track_task(task)
            return run_id

        start = asyncio.create_task(begin())
        self._other_starts[start] = None
        start.add_done_callback(lambda task: self._other_starts.pop(task, None))
        return await asyncio.shield(start)

    async def _guarded_other(self, run: Any, kind: str, work: Callable[[Any], Awaitable[PipelineResult]]) -> None:
        run_id = str(_read_field(run, "id"))
        try:
            control = self.run_control(run_id)
            if self._other_closed:
                control.stop(SHUTDOWN)
            try:
                if control.at_shutdown or (kind == "validation" and control.cause):
                    result = PipelineResult(status="CANCELLED", error=control.stop_message)
                else:
                    result = await work(run)
            except Exception as exc:
                if control.interrupted(exc):
                    result = PipelineResult(status="CANCELLED", error=control.stop_message)
                else:
                    result = PipelineResult(
                        status="FAILED", error=str(exc), warnings=(await self.stage_warnings([run_id])).get(run_id, [])
                    )
            await self._persist_run_result(run_id, result)
            await self._audit_result(run_id, result)
        finally:
            self._forget_other(run_id)

    def _forget_other(self, run_id: str) -> None:
        self._cancelled_run_ids.discard(run_id)
        self._run_controls.pop(run_id, None)
        self._other_tasks.pop(run_id, None)

    async def materialize_predictions(
        self,
        model_version_id: str,
        dataset_version_id: str,
        feature_set_version_id: str,
        start: datetime,
        end: datetime,
        symbol: str | None = None,
        interval: str | None = None,
    ) -> str:
        """Start backend prediction materialization and return its run identifier.

        The dataset version must be the one the feature-set version was built on, and the feature-set version
        must use the feature definition the model records from its training. An omitted symbol or interval takes
        the dataset's value, and a different one is refused. A refusal starts no run.
        """

        self._check_admission()
        model_registry = _require_facade(self.registry.model, "registry.model")
        feature_registry = _require_facade(self.registry.feature, "registry.feature")
        dataset_registry = _require_facade(self.registry.dataset, "registry.dataset")

        try:
            model_version = await model_registry.get(model_version_id)
            feature_set_version = await feature_registry.resolve_version(feature_set_version_id)
            dataset_version = await dataset_registry.resolve_version(dataset_version_id)
            dataset = await dataset_registry.get_dataset(str(dataset_version.dataset_id))
        except ValueError as exc:
            raise ResourceNotFoundError(str(exc)) from exc


        if str(feature_set_version.dataset_version_id) != str(dataset_version.id):
            raise InvalidRequestError(
                f"dataset_version_id '{dataset_version_id}' is not the dataset version of feature_set_version_id "
                f"'{feature_set_version_id}', which was built on '{feature_set_version.dataset_version_id}'."
            )
        training_ids = model_version.config_json.get("training_feature_set_version_ids")
        if training_ids:
            # The first ID is the training partition's version.
            try:
                training_version = await feature_registry.resolve_version(str(training_ids[0]))
            except ValueError as exc:
                raise InvalidRequestError(
                    f"The model's training_feature_set_version_ids names '{training_ids[0]}', "
                    f"which cannot be resolved: {exc}"
                ) from exc
            if str(feature_set_version.definition_id) != str(training_version.definition_id):
                raise InvalidRequestError(
                    f"feature_set_version_id '{feature_set_version_id}' has feature definition "
                    f"'{feature_set_version.definition_id}', but the model was trained on definition "
                    f"'{training_version.definition_id}'."
                )
        for field, supplied, actual in (("symbol", symbol, dataset.symbol), ("interval", interval, dataset.interval)):
            if supplied is not None and actual is not None and supplied != actual:
                raise InvalidRequestError(f"{field} '{supplied}' is not the dataset's {field} '{actual}'.")
        symbol = dataset.symbol
        interval = dataset.interval or interval or model_version.config_json.get("interval") or "D1"

        feature_definition = await feature_registry.get_definition(str(feature_set_version.definition_id))

        async def resolve(run: Any) -> PipelineResult:
            cache = PredictionCacheService(self.data_service, self.input_shaper)
            count = await asyncio.to_thread(
                run_materialization,
                cache,
                model_version,
                start,
                end,
                dataset_version_id,
                feature_set_version_id,
                dict(feature_definition.feature_config),
                int(feature_definition.feature_lookback),
                symbol,
                interval,
                str(feature_set_version.storage_uri) if feature_set_version.storage_uri else None,
            )
            return PipelineResult(
                status="COMPLETED",
                output={
                    "model_version_id": str(_read_field(model_version, "id")),
                    "dataset_version_id": dataset_version_id,
                    "feature_set_version_id": feature_set_version_id,
                    "prediction_count": count,
                },
            )

        return await self._start_other(
            "prediction_materialization",
            resolve,
            model_version_id=model_version_id,
            dataset_version_id=dataset_version_id,
            feature_set_version_id=feature_set_version_id,
            config={
                "request_type": "prediction_materialization",
                "start": start.isoformat(),
                "end": end.isoformat(),
                "symbol": symbol,
                "interval": interval,
            },
        )

    async def get_status(self, run_id: str) -> PipelineRunStatus:
        """Return run metadata, stage records, progress, and active stage."""

        async with self.registry.pool.acquire() as conn:
            run = await conn.fetchrow("SELECT * FROM pipeline_runs WHERE id = $1::uuid", run_id)
            stages = await conn.fetch(
                "SELECT * FROM pipeline_stage_logs WHERE run_id = $1::uuid ORDER BY stage_order",
                run_id,
            )
        if run is None:
            raise PipelineError(f"Pipeline run '{run_id}' not found")
        stage_rows = list(stages)
        return PipelineRunStatus(
            run=run,
            stages=stage_rows,
            progress=_calculate_progress(run, stage_rows),
            current_stage=_current_stage(stage_rows),
        )

    async def list_runs(
        self,
        pipeline_type: str | None = None,
        status: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Any]:
        """List pipeline runs using optional type and status filters."""

        conditions: list[str] = []
        params: list[Any] = []
        index = 1
        if pipeline_type is not None:
            conditions.append(f"pipeline_type = ${index}")
            params.append(pipeline_type)
            index += 1
        if status is not None:
            conditions.append(f"status = ${index}")
            params.append(status)
            index += 1

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"""
            SELECT * FROM pipeline_runs
            {where_clause}
            ORDER BY created_at DESC
            LIMIT ${index} OFFSET ${index + 1}
        """
        params.extend([limit, offset])
        async with self.registry.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)
        return list(rows)

    async def cancel_run(self, run_id: str) -> bool:
        """Request cooperative cancellation for a running or pending run."""

        async with self.registry.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id, status, pipeline_type FROM pipeline_runs WHERE id = $1::uuid",
                run_id,
            )
        if row is None:
            return False

        status = str(_read_field(row, "status"))
        if status in {"COMPLETED", "FAILED", "CANCELLED"}:
            return False

        kind = _read_field(row, "pipeline_type")
        if kind == "training" or (kind == "validation" and not self._other_closed):
            self._stop(str(_read_field(row, "id")), CANCELLED)
        return True

    def _stop(self, run_id: str, cause: str) -> None:
        self._cancelled_run_ids.add(run_id)
        control = self._run_controls.get(run_id)
        if control is not None:
            control.stop(cause)

    def is_cancelled(self, run_id: str) -> bool:
        """Return whether cooperative cancellation has been requested."""

        return run_id in self._cancelled_run_ids

    def run_control(self, run_id: str) -> RunControl:
        """Return the stop control of a run, made on first use."""
        control = self._run_controls.get(run_id)
        if control is None:
            control = self._run_controls[run_id] = RunControl()
            if run_id in self._cancelled_run_ids:
                control.stop(CANCELLED)
        return control

    def stop_training(self) -> None:
        """Refuse new training runs and stop each running one, with shutdown as the cause."""
        self._training_closed = True
        for run_id in list(self._training_tasks):
            self._stop(run_id, SHUTDOWN)

    async def wait_training(self, seconds: float) -> list[str]:
        """Wait for the stopped training runs and the starts in progress to end, all within *seconds*.

        Past the last part of the time, kept for it, each one still going is cancelled and awaited until the
        time is up, so none of its writes runs after the database pool closes. Returns the IDs of the runs that
        had not ended, a start with no run yet named ``"starting"``.
        """
        return await self._wait_runs(seconds, self._training_starts, self._training_tasks, "training")

    def stop_other_runs(self) -> None:
        """Close validation and materialization admission before stopping child groups."""
        self._other_closed = True
        for run_id in self._other_tasks:
            self.run_control(run_id).stop(SHUTDOWN)

    async def wait_other_runs(self, seconds: float) -> list[str]:
        return await self._wait_runs(seconds, self._other_starts, self._other_tasks, "pipeline")

    @staticmethod
    async def _wait_runs(
        seconds: float,
        starts: dict[asyncio.Task[str], str | None],
        running: dict[str, asyncio.Task[None]],
        category: str,
    ) -> list[str]:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, seconds)
        cancel_at = deadline - min(_CANCEL_JOIN_SECONDS, max(0.0, seconds) / 2)
        # A start that ends creates its run's task, so the starts are awaited before the runs are listed.
        if starts:
            await asyncio.wait(set(starts), timeout=max(0.0, cancel_at - loop.time()))
        tasks: list[tuple[str, asyncio.Task[Any]]] = list(running.items())
        tasks += [(run_id or "starting", task) for task, run_id in starts.items()]
        if not tasks:
            return []
        _done, pending = await asyncio.wait([task for _, task in tasks], timeout=max(0.0, cancel_at - loop.time()))
        unfinished = [(run_id, task) for run_id, task in tasks if task in pending]
        for run_id, task in unfinished:
            logger.warning(f"shutdown.{category}_run_unfinished", run_id=run_id)
            task.cancel()
        if pending:
            await asyncio.wait(pending, timeout=max(0.0, deadline - loop.time()))
        return [run_id for run_id, _ in unfinished]

    async def _reserve_training_capacity(self) -> None:
        async with self._training_capacity_lock:
            if self._in_flight_trainings >= self.max_concurrent_trainings:
                raise TrainingCapacityError("All training slots are occupied. Retry later.", retry_after_seconds=60)
            self._in_flight_trainings += 1

    async def _release_training_capacity(self) -> None:
        async with self._training_capacity_lock:
            self._in_flight_trainings = max(0, self._in_flight_trainings - 1)

    async def _create_run(
        self,
        pipeline_type: str,
        *,
        run_label: str | None = None,
        model_version_id: str | None = None,
        dataset_version_id: str | None = None,
        feature_set_version_id: str | None = None,
        config: dict[str, Any] | None = None,
    ) -> Any:
        config_json = dict(config or {})
        if run_label is not None:
            config_json["run_label"] = run_label

        async with self.registry.pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """
                    INSERT INTO pipeline_runs
                        (pipeline_type, status, model_version_id, dataset_version_id,
                         feature_set_version_id, config_json, started_at)
                    VALUES ($1, 'RUNNING', $2::uuid, $3::uuid, $4::uuid, $5::jsonb, now())
                    RETURNING *
                    """,
                    pipeline_type,
                    model_version_id,
                    dataset_version_id,
                    feature_set_version_id,
                    _json_dumps(config_json),
                )
            except asyncpg.ForeignKeyViolationError as exc:
                field = {
                    "pipeline_runs_dataset_version_id_fkey": "dataset_version_id",
                    "pipeline_runs_feature_set_version_id_fkey": "feature_set_version_id",
                    "pipeline_runs_model_version_id_fkey": "model_version_id",
                }.get(exc.constraint_name)
                if field is None:
                    raise
                raise ResourceNotFoundError(f"Pipeline input {field} not found.") from exc
            # Name the start before releasing the connection, which can itself wait.
            start = asyncio.current_task()
            starts = self._training_starts if pipeline_type == "training" else self._other_starts
            if row is not None and start in starts:
                starts[cast("asyncio.Task[str]", start)] = str(_read_field(row, "id"))
        if row is None:
            raise PipelineError("Failed to create pipeline run")
        return row

    async def stage_warnings(self, run_ids: Sequence[str]) -> dict[str, list[str]]:
        """Return the warnings the stage logs of each run hold, in stage order."""

        if not run_ids:
            return {}
        async with self.registry.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT run_id::text AS run_id, output_json -> 'warnings' AS warnings
                FROM pipeline_stage_logs
                WHERE run_id = ANY($1::uuid[]) AND output_json ? 'warnings'
                ORDER BY run_id, stage_order
                """,
                [str(run_id) for run_id in run_ids],
            )
        collected: dict[str, list[str]] = {}
        for row in rows:
            entries = _json_list(_read_field(row, "warnings"))
            collected.setdefault(str(_read_field(row, "run_id")), []).extend(entries)
        return collected

    async def _persist_run_result(self, run_id: str, result: PipelineResult) -> None:
        status = result.status if result.status in {"COMPLETED", "FAILED", "CANCELLED"} else "FAILED"
        payload = {
            "status": result.status,
            "stage": result.stage,
            "output": result.output,
            "error": result.error,
            "warnings": result.warnings,
        }
        async with self.registry.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE pipeline_runs
                SET status = $2, result_json = $3::jsonb, error = $4, completed_at = now()
                WHERE id = $1::uuid
                """,
                run_id,
                status,
                _json_dumps(payload),
                user_code.storable(result.error),
            )

    async def _persist_run_failure(self, run_id: str, error: str) -> None:
        # An exception outside a stage leaves no PipelineResult; keep what the finished stages reported.
        warnings = (await self.stage_warnings([run_id])).get(run_id, [])
        await self._persist_run_result(run_id, PipelineResult(status="FAILED", error=error, warnings=warnings))

    async def _audit_result(self, run_id: str, result: PipelineResult) -> None:
        action = {
            "COMPLETED": "PIPELINE_COMPLETED",
            "FAILED": "PIPELINE_FAILED",
            "CANCELLED": "PIPELINE_CANCELLED",
        }.get(result.status, "PIPELINE_FAILED")
        await self._audit_run(
            run_id,
            action,
            {"status": result.status, "stage": result.stage, "error": result.error},
        )

    async def _audit_run(self, run_id: str, action: str, new_value: dict[str, Any]) -> None:
        await self.registry.audit.log("pipeline_run", run_id, action, new_value=user_code.storable(new_value))

    def _track_task(self, task: asyncio.Task[None]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)


def _require_facade(value: FacadeT | None, name: str) -> FacadeT:
    if value is None:
        raise PipelineError(f"{name} is required")
    return value


def _json_dumps(value: dict[str, Any] | None) -> str | None:
    if value is None:
        return None
    return json.dumps(user_code.storable(value), default=str)


def _json_list(value: Any) -> list[str]:
    """Return the string entries of a stored JSON list, tolerating an undecoded value."""

    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list):
        return []
    return [entry for entry in parsed if isinstance(entry, str)]


def _calculate_progress(run: Any, stages: list[Any]) -> float:
    run_status = str(_read_field(run, "status"))
    total_stages = _expected_stage_count(run, stages)
    if total_stages == 0:
        return 1.0 if run_status in {"COMPLETED", "FAILED", "CANCELLED"} else 0.0
    if run_status == "COMPLETED":
        return 1.0
    terminal = {"COMPLETED", "FAILED", "SKIPPED"}
    completed = sum(1 for stage in stages if str(_read_field(stage, "status")) in terminal)
    return completed / total_stages


def _expected_stage_count(run: Any, stages: list[Any]) -> int:
    pipeline_type = str(_read_field(run, "pipeline_type"))
    return _PIPELINE_STAGE_TOTALS.get(pipeline_type, len(stages))


def _current_stage(stages: list[Any]) -> str | None:
    for stage in stages:
        if str(_read_field(stage, "status")) == "RUNNING":
            return str(_read_field(stage, "stage_name"))
    return None


def _read_field(row: Any, field: str) -> Any:
    if hasattr(row, field):
        return getattr(row, field)
    return row[field]
