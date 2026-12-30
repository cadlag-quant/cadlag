# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Validation pipeline orchestration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from cadlag_ce.core.domain import interval_to_timeframe_minutes
from cadlag_ce.pipeline.stage_executor import StageExecutor
from cadlag_ce.pipeline.stages.compare_baseline import stage_compare_baseline
from cadlag_ce.pipeline.stages.compute_trading_metrics import stage_compute_trading_metrics
from cadlag_ce.pipeline.stages.generate_reports import stage_generate_reports
from cadlag_ce.pipeline.stages.load_dataset import stage_load_dataset
from cadlag_ce.pipeline.stages.run_backtest import stage_run_backtest
from cadlag_ce.pipeline.types import (
    PipelineError,
    PipelineResult,
    ValidationContext,
    ValidationPipelineRequest,
)
from cadlag_ce.registry.strategy_registry import RegisterStrategyRequest

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from cadlag_ce.pipeline.orchestrator import RunControl
    from cadlag_ce.pipeline.stages.base import PipelineStage


class _ValidationRouter:
    """Remember an interrupted child before the backtest stage turns exceptions into text."""

    def __init__(self, router: Any, control: RunControl) -> None:
        self.router = router
        self.control = control

    async def run_backtest(self, *args: Any, **kwargs: Any) -> Any:
        try:
            return await self.router.run_backtest(*args, **kwargs)
        except Exception as exc:
            self.control.took_effect = self.control.interrupted(exc)
            raise


class ValidationPipeline:
    """Execute the end-to-end validation workflow."""

    STAGES: ClassVar[list[str]] = [
        "load_dataset",
        "run_backtest",
        "compute_trading_metrics",
        "compare_baseline",
        "generate_reports",
    ]
    _STAGE_FUNCTIONS: ClassVar[dict[str, PipelineStage[ValidationContext]]] = {
        "load_dataset": stage_load_dataset,
        "run_backtest": stage_run_backtest,
        "compute_trading_metrics": stage_compute_trading_metrics,
        "compare_baseline": stage_compare_baseline,
        "generate_reports": stage_generate_reports,
    }

    def __init__(
        self,
        registry: Any,
        data_service: Any,
        execution_router: Any,
        run_control: Callable[[str], RunControl] | None = None,
    ) -> None:
        self.run_control = run_control
        self.registry = registry
        self.data_service = data_service
        self.execution_router = execution_router
        self.stage_executor: Any = StageExecutor(registry)

    async def execute(
        self,
        run: Any,
        request: ValidationPipelineRequest,
        *,
        chained: bool = False,
        unchecked_models: Sequence[str] = (),
    ) -> PipelineResult:
        """Run all validation stages in order and return the terminal result.

        Args:
            run: The run's stored row.
            request: The admitted validation request.
            chained: Whether a training run started this one, so the replay stays inside its validation partition.
            unchecked_models: The version tags of the models whose training range was not known at admission.
        """

        control = self.run_control(str(_read_field(run, "id"))) if self.run_control else None
        strategy_version_id = await self._resolve_or_register_strategy(request, run)
        context = self._build_context(
            run, request, strategy_version_id, chained=chained, unchecked_models=unchecked_models
        )
        if control:
            context._services["execution_router"] = _ValidationRouter(self.execution_router, control)
        if not (control and control.cause):
            await self._transition_to_testing_if_registered(strategy_version_id)

        warnings: list[str] = []

        async def abort(
            stage: str, error: str, *, cancelled: bool, output: dict[str, Any] | None = None
        ) -> PipelineResult:
            try:
                await self._rollback_strategy_if_needed(context, stage, error)
            except Exception as exc:
                warnings.append(f"Failed to restore strategy {strategy_version_id} to REGISTERED: {exc}")
            return PipelineResult(
                status="CANCELLED" if cancelled else "FAILED",
                stage=stage,
                output=output,
                error=error,
                warnings=warnings,
            )

        for stage_name in self.STAGES:
            if control and control.cause:
                return await abort(stage_name, control.stop_message, cancelled=True)
            stage_fn = self._STAGE_FUNCTIONS[stage_name]
            result = await self.stage_executor.execute_stage(run, stage_name, stage_fn, context)
            warnings.extend(result.warnings)
            if result.status == "FAILED":
                if control and control.took_effect:
                    return await abort(stage_name, control.stop_message, cancelled=True)
                return await abort(
                    stage_name, result.error or "Validation stage failed", cancelled=False, output=result.output
                )

        return PipelineResult(status="COMPLETED", output=context.to_result_dict(), warnings=warnings)

    async def _resolve_or_register_strategy(self, request: ValidationPipelineRequest, run: Any) -> str:
        """Resolve an existing strategy or register one for this validation run."""

        if request.strategy_version_id is not None:
            strategy = await self.registry.strategy.get(request.strategy_version_id)
            if request.model_version_id is None and _has_bound_models(strategy):
                raise PipelineError("rule-based validation requires a strategy with no bound model versions")
            return str(_read_field(strategy, "id"))

        dataset_version = await self.registry.dataset.resolve_version(request.dataset_version_id)
        dataset = await self.registry.dataset.get_dataset(str(_read_field(dataset_version, "dataset_id")))
        interval = _read_field(dataset, "interval")
        if interval is None:
            raise PipelineError("Dataset.interval is required for validation strategy auto-registration")

        if request.model_version_id is None:
            model_versions: list[str] = []
            model_name = "rule_based"
            adapter_class = request.adapter_class or "RuleBasedAdapter"
        else:
            model = await self.registry.model.get(request.model_version_id)
            model_versions = [str(_read_field(model, "version_tag"))]
            model_name = _model_name(model)
            adapter_class = request.adapter_class or "ThresholdStrategyAdapter"

        strategy = await self.registry.strategy.register(
            RegisterStrategyRequest(
                strategy_name=request.strategy_name or f"{model_name}_strategy",
                version_tag=f"val-{_read_field(run, 'id')}",
                model_versions=model_versions,
                symbol=str(_read_field(dataset, "symbol")),
                timeframes=_timeframes(request, str(interval)),
                risk_profile_id=request.risk_profile_id,
                selected_params=request.selected_params,
                adapter_class=adapter_class,
            )
        )
        return str(_read_field(strategy, "id"))

    def _build_context(
        self,
        run: Any,
        request: ValidationPipelineRequest,
        strategy_version_id: str,
        *,
        chained: bool = False,
        unchecked_models: Sequence[str] = (),
    ) -> ValidationContext:
        """Build the shared context passed through validation stages."""

        context = ValidationContext(
            run_id=str(_read_field(run, "id")),
            model_version_id=request.model_version_id,
            strategy_version_id=strategy_version_id,
            dataset_version_id=request.dataset_version_id,
            feature_set_version_id=request.feature_set_version_id,
            requested_criteria=dict(request.validation_config or {}),
            predictive_metrics=request.chained_predictive_metrics,
            chained_label_set_version_id=request.chained_label_set_version_id,
            risk_profile_id=request.risk_profile_id,
            chained_experiment_id=request.chained_experiment_id,
            fill_sim_config=request.fill_sim_config,
            window_start=request.window_start,
            window_end=request.window_end,
            chained=chained,
            unchecked_models=list(unchecked_models),
        )
        context._services.update(
            {
                "registry": self.registry,
                "data_service": self.data_service,
                "execution_router": self.execution_router,
            }
        )
        return context

    async def _transition_to_testing_if_registered(self, strategy_version_id: str) -> None:
        strategy = await self.registry.strategy.get(strategy_version_id)
        if str(_read_field(strategy, "status")) == "REGISTERED":
            await self.registry.strategy.update_status(strategy_version_id, "TESTING")

    async def _rollback_strategy_if_needed(self, context: ValidationContext, stage_name: str, error: str) -> None:
        strategy = await self.registry.strategy.get(context.strategy_version_id)
        if str(_read_field(strategy, "status")) != "TESTING":
            return
        await self.registry.strategy.update_status(
            context.strategy_version_id,
            "REGISTERED",
            reason=f"Validation stage {stage_name} failed: {error}",
        )


def _has_bound_models(strategy: Any) -> bool:
    return bool(_read_field(strategy, "model_versions"))


def _model_name(model: Any) -> str:
    config = _model_config(model)
    value = config.get("model_name") or config.get("name") or _read_field(model, "version_tag")
    return str(value)


def _model_config(model: Any) -> dict[str, Any]:
    config_json = _read_field(model, "config_json")
    if isinstance(config_json, dict):
        return dict(config_json)
    model_dump = getattr(config_json, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump()
        if isinstance(dumped, dict):
            return dict(dumped)
    if hasattr(config_json, "__dict__"):
        return dict(config_json.__dict__)
    return {}


def _timeframes(request: ValidationPipelineRequest, interval: str) -> list[int]:
    if request.timeframes is not None:
        return list(request.timeframes)
    return [interval_to_timeframe_minutes(interval)]


def _read_field(row: Any, field: str) -> Any:
    if hasattr(row, field):
        return getattr(row, field)
    return row[field]
