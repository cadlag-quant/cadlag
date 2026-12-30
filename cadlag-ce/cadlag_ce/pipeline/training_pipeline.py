# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Training pipeline orchestration."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from cadlag_ce.core.config import LabelsSettings
from cadlag_ce.execution.dataset_bars import to_utc_datetime
from cadlag_ce.pipeline.stage_executor import StageExecutor
from cadlag_ce.pipeline.stages.dataset_freeze import stage_dataset_freeze
from cadlag_ce.pipeline.stages.dataset_split import stage_dataset_split
from cadlag_ce.pipeline.stages.feature_materialize import stage_feature_materialize
from cadlag_ce.pipeline.stages.label_materialize import stage_label_materialize
from cadlag_ce.pipeline.stages.predictive_validation import stage_predictive_validation
from cadlag_ce.pipeline.stages.schema_validation import stage_schema_validation
from cadlag_ce.pipeline.stages.trainer_execution import EXPERIMENT_END_OWNED, stage_trainer_execution
from cadlag_ce.pipeline.types import (
    EMPTY_STAGE_ERROR,
    PipelineError,
    PipelineResult,
    TrainingConfig,
    TrainingContext,
    TrainingPipelineRequest,
    ValidationPipelineRequest,
    default_training_config,
)
from cadlag_ce.registry.experiment_tracker import ExperimentWriter

if TYPE_CHECKING:
    from cadlag_ce.pipeline.stages.base import PipelineStage


# The stages that record on the run's control that they ended for its stop.
_STOP_MARKING_STAGES = frozenset({"trainer_execution", "predictive_validation"})


class TrainingPipeline:
    """Execute the end-to-end model training workflow."""

    STAGES: ClassVar[list[str]] = [
        "dataset_freeze",
        "dataset_split",
        "feature_materialize",
        "schema_validation",
        "label_materialize",
        "trainer_execution",
        "predictive_validation",
    ]
    _STAGE_FUNCTIONS: ClassVar[dict[str, PipelineStage[TrainingContext]]] = {
        "dataset_freeze": stage_dataset_freeze,
        "dataset_split": stage_dataset_split,
        "feature_materialize": stage_feature_materialize,
        "schema_validation": stage_schema_validation,
        "label_materialize": stage_label_materialize,
        "trainer_execution": stage_trainer_execution,
        "predictive_validation": stage_predictive_validation,
    }

    def __init__(
        self,
        registry: Any,
        data_service: Any,
        orchestrator: Any,
        *,
        label_check_rows: int | None = None,
        training_defaults: TrainingConfig | None = None,
    ) -> None:
        self.registry = registry
        self.data_service = data_service
        self.orchestrator = orchestrator
        self.label_check_rows = (
            LabelsSettings().conformance_check_rows if label_check_rows is None else label_check_rows
        )
        self.training_defaults = default_training_config() if training_defaults is None else training_defaults
        self.stage_executor: Any = StageExecutor(registry)

    async def execute(self, run: Any, request: TrainingPipelineRequest) -> PipelineResult:
        """Run all training stages in order and return the terminal result."""

        if request.val_dataset_version_id is not None and request.dataset_split_mode != "separate_versions":
            raise PipelineError(
                f"val_dataset_version_id is only valid in separate_versions mode, not '{request.dataset_split_mode}'"
            )
        context = self._context_from_request(run, request)
        run_id = str(_read_field(run, "id"))
        warnings: list[str] = []

        for stage_name in self.STAGES:
            if await self._is_cancelled(run_id):
                return await self._cancelled(context, stage_name, warnings)

            stage_fn = self._STAGE_FUNCTIONS[stage_name]
            result = await self.stage_executor.execute_stage(run, stage_name, stage_fn, context)
            warnings.extend(result.warnings)
            if result.status == "FAILED":
                error = result.error or EMPTY_STAGE_ERROR
                control = context.config.get("run_control")
                if control is not None and (
                    control.took_effect or (control.at_shutdown and stage_name not in _STOP_MARKING_STAGES)
                ):
                    # The stage ended because of the cancel, so the run ends CANCELLED, not FAILED. A stage before
                    # training fails at shutdown because its child was killed or refused, and does not mark it.
                    try:
                        await self._rollback_model_if_needed(context, stage_name, error)
                    except Exception as exc:
                        warnings.append(f"Model {context.model_version_id} was not returned to REGISTERED: {exc}")
                    return await self._cancelled(context, stage_name, warnings)
                await self._rollback_model_if_needed(context, stage_name, error)
                return PipelineResult(
                    status="FAILED",
                    stage=stage_name,
                    output=result.output,
                    error=error,
                    warnings=warnings,
                )

        if context.chain_validation and context.predictive_pass:
            await self._chain_full_validation(context)

        return PipelineResult(status="COMPLETED", output=context.to_result_dict(), warnings=warnings)

    async def _chain_full_validation(self, context: TrainingContext) -> None:
        """Start a full validation pipeline run after predictive validation passes."""

        if context.model_version_id is None:
            raise PipelineError("Chained validation requires model_version_id")
        # Validate the validation partition only: its feature set, the dataset version that feature set links to
        # (the validation dataset version, or the frozen one when the split is a file partition) and its bar window.
        if context.val_feature_set_version_id is None:
            raise PipelineError("Chained validation requires val_feature_set_version_id")
        dataset_version_id = (
            context.val_dataset_version_id
            if context.dataset_split_mode == "separate_versions"
            else context.dataset_version_id
        )
        if dataset_version_id is None:
            raise PipelineError("Chained validation requires dataset_version_id")

        # A partition file stored without a time zone holds UTC times; the request must say so.
        window_start, window_end = (
            None if bound is None else to_utc_datetime(bound)
            for bound in (context.val_window_start, context.val_window_end)
        )
        validation_request = ValidationPipelineRequest(
            model_version_id=context.model_version_id,
            strategy_version_id=context.strategy_version_id,
            strategy_name=context.strategy_name,
            adapter_class=context.adapter_class,
            selected_params=context.selected_params,
            timeframes=context.timeframes,
            dataset_version_id=dataset_version_id,
            feature_set_version_id=context.val_feature_set_version_id,
            window_start=window_start,
            window_end=window_end,
            risk_profile_id=context.risk_profile_id,
            fill_sim_config=context.fill_sim_config,
            chained_predictive_metrics=context.predictive_metrics,
            chained_label_set_version_id=context.val_label_set_version_id,
            chained_experiment_id=context.experiment_id,
            # The request's own keys, not the criteria this run applied, so the chained run takes its own defaults.
            validation_config=dict(context.validation_config),
        )
        context.chained_validation_run_id = await self.orchestrator.start_validation(validation_request, chained=True)

    def _load_model_config(self, context: TrainingContext) -> dict[str, Any] | None:
        """Return model configuration captured by trainer execution, when present."""

        manifest = context.__dict__.get("artifact_manifest")
        if manifest is None:
            return None

        config_json = getattr(manifest, "config_json", None)
        if config_json is None:
            return None
        if isinstance(config_json, dict):
            return dict(config_json)
        if hasattr(config_json, "model_dump"):
            dumped = config_json.model_dump()
            if isinstance(dumped, dict):
                return dict(dumped)
        if hasattr(config_json, "__dict__"):
            return dict(config_json.__dict__)
        return None

    def _context_from_request(self, run: Any, request: TrainingPipelineRequest) -> TrainingContext:
        context = TrainingContext(
            run_id=str(_read_field(run, "id")),
            symbol=request.symbol,
            interval=request.interval,
            train_start=request.train_start,
            train_end=request.train_end,
            val_start=request.val_start,
            val_end=request.val_end,
            validation_split=request.validation_split,
            trainer_val_fraction=request.trainer_val_fraction,
            dataset_split_mode=request.dataset_split_mode,
            feature_set_definition_id=request.feature_set_definition_id,
            dataset_id=request.dataset_id,
            trainer_module=request.trainer_module_path,
            training_config=dict(request.hyperparameters),
            model_name=request.model_name,
            framework=request.framework,
            chain_validation=request.chain_validation,
            strategy_name=request.strategy_name,
            adapter_class=request.adapter_class,
            selected_params=request.selected_params,
            timeframes=request.timeframes,
            risk_profile_id=request.risk_profile_id,
            fill_sim_config=request.fill_sim_config,
            experiment_id=request.experiment_id,
            label=request.label,
            label_check_rows=request.label_check_rows,
            class_mapping=request.class_mapping,
            ingestion_ref=request.ingestion_ref,
            purge_gap_bars=request.purge_gap_bars,
            dataset_version_id=request.dataset_version_id,
            val_dataset_version_id=request.val_dataset_version_id,
            feature_set_version_id=request.feature_set_version_id,
            val_feature_set_version_id=request.val_feature_set_version_id,
        )
        context.validation_config = dict(request.validation_config or {})
        context.config["registry"] = self.registry
        context.config["data_service"] = self.data_service
        context.config["label_check_rows_default"] = self.label_check_rows
        context.config["training_defaults"] = self.training_defaults
        lakehouse_root = getattr(self.data_service, "parquet_root", None)
        if not isinstance(lakehouse_root, str) or not lakehouse_root.strip() or not Path(lakehouse_root).is_absolute():
            raise PipelineError("Training pipeline requires a canonical lakehouse root")
        context.config["lakehouse_root"] = lakehouse_root
        input_shaper = getattr(self.orchestrator, "input_shaper", None)
        if input_shaper is not None:
            context.config["input_shaper"] = input_shaper
        run_control = getattr(self.orchestrator, "run_control", None)
        if callable(run_control):
            context.config["run_control"] = run_control(str(_read_field(run, "id")))
        return context

    async def _is_cancelled(self, run_id: str) -> bool:
        is_cancelled = getattr(self.orchestrator, "is_cancelled", None)
        if is_cancelled is None:
            return False
        result = is_cancelled(run_id)
        if inspect.isawaitable(result):
            return bool(await result)
        return bool(result)

    async def _cancelled(self, context: TrainingContext, stage_name: str, warnings: list[str]) -> PipelineResult:
        """The result of a run stopped before ``stage_name``; a bound experiment fails if no model was registered."""
        control = context.config.get("run_control")
        error = control.stop_message if control is not None else "Pipeline run cancelled"
        # The training stage, when it ran with the experiment, has made its terminal call already: one owner.
        if context.model_version_id is None and not context.config.get(EXPERIMENT_END_OWNED):
            detail = control.experiment_detail if control is not None else "cancelled"
            warnings.extend(await fail_bound_experiment(self.registry, context.experiment_id, detail))
        return PipelineResult(status="CANCELLED", stage=stage_name, error=error, warnings=warnings)

    async def _rollback_model_if_needed(self, context: TrainingContext, stage_name: str, error: str) -> None:
        if context.model_version_id is None:
            return
        model_registry = getattr(self.registry, "model", None)
        if model_registry is None:
            return
        await model_registry.update_status(
            context.model_version_id,
            "REGISTERED",
            reason=f"Training stage {stage_name} failed: {error}",
        )


async def fail_bound_experiment(registry: Any, experiment_id: str | None, detail: str) -> list[str]:
    """Fail the experiment a stopped run is bound to, before any model is registered; return what was not stored."""
    tracker = getattr(registry, "experiment", None)
    if not experiment_id or not hasattr(tracker, "fail"):
        return []
    writer = ExperimentWriter(tracker, experiment_id)
    await writer.finish_failure(detail)
    return writer.warnings


def _read_field(row: Any, field: str) -> Any:
    if hasattr(row, field):
        return getattr(row, field)
    return row[field]
