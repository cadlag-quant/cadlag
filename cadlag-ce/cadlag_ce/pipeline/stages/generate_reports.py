# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Validation report generation stage for validation pipelines."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.validation_criteria import PREDICTIVE_CRITERIA, TRADING_CRITERIA
from cadlag_ce.pipeline.types import (
    PipelineError,
    PredictiveMetrics,
    StageResult,
    ValidationConfig,
    ValidationContext,
    applied_criteria,
    criteria_record,
    predictive_misses,
    trading_misses,
    validation_defaults,
    validation_policy,
)
from cadlag_ce.registry.validation_registry import (
    PromotionStatus,
    RegisterPredictiveReportRequest,
    RegisterTradingReportRequest,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from uuid import UUID

# The strategy statuses whose validated run a passing validation does not replace.
_REBASELINE_STATUSES = frozenset({"VALIDATED", "PAPER_TRADING", "LIVE"})


async def stage_generate_reports(context: ValidationContext) -> StageResult:
    """Persist validation reports and apply the registry promotion decision.

    A passing result moves a strategy version in ``TESTING`` to ``VALIDATED`` on the backtest run,
    and a failing one moves it back to ``REGISTERED``. A version in ``VALIDATED``, ``PAPER_TRADING``
    or ``LIVE`` keeps its status and its validated run: a pass for it adds one warning that names
    the run and the status call that re-baselines the version on it.

    The trading report is judged by the ``holding`` defaults, with one warning, when the run ends with an open
    position and closed fewer trades than the ``standard`` default asks for, and by the ``standard`` defaults
    otherwise. A criterion the request set applies under either policy.
    """

    registry = _require_registry(context)
    metrics = context.trading_metrics
    if metrics is None:
        return StageResult(status="FAILED", error="GenerateReports requires context.trading_metrics")
    if context.backtest_result is None:
        return StageResult(status="FAILED", error="GenerateReports requires context.backtest_result")

    predictive_report: Any | None = None
    trading_report: Any | None = None
    # Kept outside the try, so a failure still returns the warnings given so far.
    warnings: list[str] = []
    try:

        switch: dict[str, Any] = {
            "ending_position": metrics.ending_position,
            "closed_trades": metrics.total_trades,
            "standard_min_total_trades": validation_defaults("standard").min_total_trades,
        }
        policy = validation_policy(**switch)
        criteria = applied_criteria(context.requested_criteria, policy)
        context.policy = policy
        context.config = criteria
        if policy == "holding":
            warnings.append(_policy_warning(switch))
        # A predictive report is about a model, so metrics sent without one write none.
        if context.model_version_id is not None and context.predictive_metrics is not None:
            outputs = await _expected_outputs(registry, context.model_version_id, context.predictive_metrics)
            predictive_status = "FAIL" if predictive_misses(context.predictive_metrics, criteria, outputs) else "PASS"
            predictive_report = await registry.validation.register_report(
                _build_predictive_report_request(context, predictive_status, criteria, outputs)
            )

        trading_status = "FAIL" if trading_misses(metrics, criteria) else "PASS"
        trading_report = await registry.validation.register_report(
            _build_trading_report_request(context, trading_status, criteria, policy, switch)
        )

        promotion_status = await registry.validation.get_promotion_status(context.strategy_version_id)

        warnings += await _auto_transition_strategy(
            registry,
            context.strategy_version_id,
            promotion_status,
            _backtest_run_id(context),
        )
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc), warnings=warnings)

    return StageResult(
        status="COMPLETED",
        output={
            "predictive_report_id": _report_id(predictive_report),
            "trading_report_id": _report_id(trading_report),
            "overall_status": "PASS" if promotion_status.eligible else "FAIL",
            "promotion_reason": promotion_status.reason,
            "policy": policy,
            "policy_switch": switch,
        },
        warnings=warnings,
    )


async def _expected_outputs(registry: Any, model_version_id: str, metrics: PredictiveMetrics) -> list[str]:
    """Return the output names a multi-output model's config promises, in label column order.

    The metrics may come from the caller, so the model, not the metrics, says which outputs must be there. The list
    is empty for any other output type, and when the config names neither its label columns nor its output size.
    """
    if metrics.output_type != "multi_output":
        return []
    model = await registry.model.get(model_version_id)
    config = getattr(model, "config_json", None)
    config = config if isinstance(config, dict) else {}
    label_columns = config.get("label_columns")
    output_dims = config.get("output_dims")
    count = 0
    if isinstance(label_columns, list) and label_columns:
        count = len(label_columns)
    elif isinstance(output_dims, list) and output_dims:
        size = output_dims[0]
        count = size if isinstance(size, int) and not isinstance(size, bool) and size > 0 else 0
    return [f"dim_{index}" for index in range(count)]



def _measured(metrics: PredictiveMetrics, outputs: Sequence[str]) -> dict[str, Any]:
    """Return the values the predictive verdict was judged on that have no report column of their own."""
    measured: dict[str, Any] = {"leakage_detected": metrics.leakage_detected, "overlap_bars": metrics.overlap_bars}
    if metrics.output_type == "classification":
        measured["majority_class"] = metrics.majority_class
        measured["majority_class_accuracy"] = metrics.majority_class_accuracy
    elif metrics.output_type == "regression":
        measured["naive_forecast_rmse"] = metrics.naive_forecast_rmse
    else:
        per_output = metrics.per_output_metrics or {}
        measured["per_output"] = {
            output: {
                name: per_output.get(output, {}).get(name)
                for name in ("mae", "rmse", "r_squared", "naive_forecast_rmse")
            }
            for output in outputs
        }
    return measured


def _build_predictive_report_request(
    context: ValidationContext,
    status: str,
    criteria: ValidationConfig,
    outputs: Sequence[str],
) -> RegisterPredictiveReportRequest:
    metrics = context.predictive_metrics
    if metrics is None:
        raise PipelineError("Predictive report requires context.predictive_metrics")
    if context.model_version_id is None:
        raise PipelineError("Predictive report requires context.model_version_id")

    return RegisterPredictiveReportRequest(
        model_version_id=context.model_version_id,
        strategy_version_id=context.strategy_version_id,
        dataset_version_id=context.dataset_version_id,
        feature_set_version_id=context.feature_set_version_id,
        label_set_version_id=context.chained_label_set_version_id,
        accuracy=metrics.accuracy,
        f1_score=metrics.f1_score,
        precision_score=metrics.precision,
        recall_score=metrics.recall,
        r_squared=metrics.r_squared,
        mae=metrics.mae,
        rmse=metrics.rmse,
        pass_fail=status,
        gate_details={
            **criteria_record(criteria, PREDICTIVE_CRITERIA[metrics.output_type]),
            "output_type": metrics.output_type,
            "measured": _measured(metrics, outputs),
        },
        leakage_findings=metrics.leakage_findings,
        promotion_eligible=status == "PASS",
        metadata=_metadata(context),
    )


def _policy_warning(switch: Mapping[str, Any]) -> str:
    # Ten significant digits never show an open position as 0, and drop float dust.
    return (
        "Validation policy holding applied: the run ended with an open position of "
        f"{format(switch['ending_position'], '.10g')} and closed {switch['closed_trades']} trades, "
        f"fewer than {switch['standard_min_total_trades']}"
    )


def _window(backtest_result: Any) -> dict[str, str | None]:
    """Return the first and last instant of the run's window as ISO 8601 text."""
    start, end = backtest_result.start_date, backtest_result.end_date
    return {
        "start": None if start is None else start.isoformat(),
        "end": None if end is None else end.isoformat(),
    }


def _costs(backtest_result: Any) -> dict[str, Any] | None:
    """Return a copy of the costs the run used and where they came from; ``None`` when the result records neither."""
    settings = backtest_result.run_settings
    if settings is None or (settings.fill_sim_config is None and settings.fill_sim_source is None):
        return None
    return {"fill_sim_config": copy.deepcopy(settings.fill_sim_config), "fill_sim_source": settings.fill_sim_source}



def _build_trading_report_request(
    context: ValidationContext, status: str, criteria: ValidationConfig, policy: str, switch: Mapping[str, Any]
) -> RegisterTradingReportRequest:
    metrics = context.trading_metrics
    if metrics is None:
        raise PipelineError("Trading report requires context.trading_metrics")

    backtest_result = context.backtest_result
    costs = _costs(backtest_result)
    return RegisterTradingReportRequest(
        model_version_id=context.model_version_id,
        strategy_version_id=context.strategy_version_id,
        dataset_version_id=context.dataset_version_id,
        feature_set_version_id=context.feature_set_version_id,
        backtest_run_id=_backtest_run_id(context),
        duration_seconds=_duration_seconds(backtest_result),
        sharpe_ratio=metrics.sharpe_ratio,
        max_drawdown=metrics.max_drawdown,
        win_rate=metrics.win_rate,
        profit_factor=_report_profit_factor(metrics.profit_factor),
        total_trades=metrics.total_trades,
        total_return=metrics.total_return,
        pass_fail=status,
        gate_details={
            **criteria_record(criteria, TRADING_CRITERIA),
            "policy": policy,
            "policy_switch": dict(switch),
            "window": _window(backtest_result),
            **({} if costs is None else {"costs": costs}),
            "baseline_comparison": context.baseline_comparison,
        },
        promotion_eligible=status == "PASS",
        metadata=_metadata(context),
    )




async def _auto_transition_strategy(
    registry: Any,
    strategy_version_id: str,
    promotion_status: PromotionStatus,
    backtest_run_id: str | UUID | None,
) -> list[str]:
    """Apply the promotion decision to a ``TESTING`` version and return the stage's warnings."""

    if promotion_status.eligible and backtest_run_id is None:
        raise PipelineError("BacktestResult.run_id is required before strategy validation promotion")

    # The status is read and the transition applied under one row lock, so a concurrent run that has
    # just moved the version out of TESTING cannot turn this run's promotion into a re-baseline.
    async with registry.pool.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            "SELECT status FROM strategy_versions WHERE id = $1::uuid FOR UPDATE", strategy_version_id
        )
        if row is None:
            raise PipelineError(f"Strategy version '{strategy_version_id}' not found")
        status = str(row["status"])
        if status == "TESTING":
            if promotion_status.eligible:
                await registry.strategy.update_status(
                    strategy_version_id,
                    "VALIDATED",
                    validated_bindings_id=str(backtest_run_id),
                    conn=conn,
                )
            else:
                await registry.strategy.update_status(
                    strategy_version_id,
                    "REGISTERED",
                    reason="validation_gate_failed",
                    conn=conn,
                )
            return []

    if promotion_status.eligible and status in _REBASELINE_STATUSES:
        return [_rebaseline_warning(strategy_version_id, status, str(backtest_run_id))]
    return []


def _rebaseline_warning(strategy_version_id: str, status: str, backtest_run_id: str) -> str:
    return (
        f"Validation passed for strategy version {strategy_version_id}, which stays {status} on its validated run. "
        f"To re-baseline it on run {backtest_run_id}, call PATCH /api/v1/strategies/{strategy_version_id}/status "
        f'with {{"status": "{status}", "validated_bindings_id": "{backtest_run_id}"}}.'
    )


def _require_registry(context: ValidationContext) -> Any:
    registry = context._services.get("registry")
    if registry is None:
        raise PipelineError("ValidationContext._services['registry'] is required for GenerateReports")
    return registry


def _report_profit_factor(profit_factor: float | None) -> float | None:
    if profit_factor is None:
        return None
    value = float(profit_factor)
    if not math.isfinite(value):
        return None
    return value


def _backtest_run_id(context: ValidationContext) -> str | None:
    run_id = getattr(context.backtest_result, "run_id", None)
    if run_id is None:
        return None
    return str(run_id)


def _duration_seconds(backtest_result: Any) -> float | None:
    if backtest_result is None:
        return None
    duration_seconds = getattr(backtest_result, "duration_seconds", None)
    if duration_seconds is None:
        return None
    return float(duration_seconds)


def _metadata(context: ValidationContext) -> dict[str, Any]:
    metadata: dict[str, Any] = {"pipeline_run_id": context.run_id}
    chained_experiment_id = getattr(context, "chained_experiment_id", None)
    if chained_experiment_id is not None:
        metadata["chained_experiment_id"] = chained_experiment_id
    return metadata


def _report_id(report: Any | None) -> str | None:
    if report is None:
        return None
    report_id = getattr(report, "id", None)
    if report_id is None:
        return None
    return str(report_id)
