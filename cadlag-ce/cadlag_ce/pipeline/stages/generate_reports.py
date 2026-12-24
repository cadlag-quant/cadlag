# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Validation report generation stage for validation pipelines."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from cadlag_ce.pipeline.types import (
    PipelineError,
    PredictiveMetrics,
    StageResult,
    TradingMetrics,
    ValidationConfig,
    ValidationContext,
)
from cadlag_ce.registry.validation_registry import (
    PromotionStatus,
    RegisterPredictiveReportRequest,
    RegisterTradingReportRequest,
)

if TYPE_CHECKING:
    from uuid import UUID

# The strategy statuses whose validated run a passing validation does not replace.
_REBASELINE_STATUSES = frozenset({"VALIDATED", "PAPER_TRADING", "LIVE"})


async def stage_generate_reports(context: ValidationContext) -> StageResult:
    """Persist validation reports and apply the registry promotion decision.

    A passing result moves a strategy version in ``TESTING`` to ``VALIDATED`` on the backtest run,
    and a failing one moves it back to ``REGISTERED``. A version in ``VALIDATED``, ``PAPER_TRADING``
    or ``LIVE`` keeps its status and its validated run: a pass for it adds one warning that names
    the run and the status call that re-baselines the version on it.
    """

    registry = _require_registry(context)
    if context.trading_metrics is None:
        return StageResult(status="FAILED", error="GenerateReports requires context.trading_metrics")
    if context.backtest_result is None:
        return StageResult(status="FAILED", error="GenerateReports requires context.backtest_result")

    predictive_report: Any | None = None
    trading_report: Any | None = None
    try:
        if context.predictive_metrics is not None:
            predictive_status = (
                "PASS" if _evaluate_predictive_gate(context.predictive_metrics, context.config) else "FAIL"
            )
            predictive_report = await registry.validation.register_report(
                _build_predictive_report_request(context, predictive_status)
            )

        trading_status = "PASS" if _evaluate_trading_gate(context.trading_metrics, context.config) else "FAIL"
        trading_report = await registry.validation.register_report(
            _build_trading_report_request(context, trading_status)
        )

        promotion_status = await registry.validation.get_promotion_status(context.strategy_version_id)

        warnings = await _auto_transition_strategy(
            registry,
            context.strategy_version_id,
            promotion_status,
            _backtest_run_id(context),
        )
    except Exception as exc:
        return StageResult(status="FAILED", error=str(exc))

    return StageResult(
        status="COMPLETED",
        output={
            "predictive_report_id": _report_id(predictive_report),
            "trading_report_id": _report_id(trading_report),
            "overall_status": "PASS" if promotion_status.eligible else "FAIL",
            "promotion_reason": promotion_status.reason,
        },
        warnings=warnings,
    )


def _evaluate_trading_gate(metrics: TradingMetrics, config: ValidationConfig) -> bool:
    return bool(
        metrics.sharpe_ratio >= config.min_sharpe
        and abs(metrics.max_drawdown) <= config.max_drawdown
        and _profit_factor_passes_gate(metrics, config)
        and metrics.total_trades >= config.min_total_trades
    )


def _profit_factor_passes_gate(metrics: TradingMetrics, config: ValidationConfig) -> bool:
    if metrics.total_trades == 0:
        return False
    if metrics.profit_factor is None:
        return True
    return bool(metrics.profit_factor >= config.min_profit_factor)


def _evaluate_predictive_gate(predictive_metrics: PredictiveMetrics, config: ValidationConfig) -> bool:
    if predictive_metrics.leakage_detected:
        return False
    if predictive_metrics.output_type == "classification":
        return bool(predictive_metrics.accuracy is not None and predictive_metrics.accuracy >= config.min_accuracy)
    if predictive_metrics.output_type == "regression":
        return bool(predictive_metrics.r_squared is not None and predictive_metrics.r_squared >= config.min_r_squared)
    if predictive_metrics.output_type == "multi_output":
        per_output = predictive_metrics.per_output_metrics or {}
        return bool(per_output and all(_passes_output_r_squared(row, config) for row in per_output.values()))
    raise PipelineError(f"Unknown predictive output_type: {predictive_metrics.output_type}")


def _build_predictive_report_request(
    context: ValidationContext,
    status: str,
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
            "output_type": metrics.output_type,
            "min_accuracy": context.config.min_accuracy,
            "min_r_squared": context.config.min_r_squared,
        },
        leakage_findings=metrics.leakage_findings,
        promotion_eligible=status == "PASS",
        metadata=_metadata(context),
    )


def _build_trading_report_request(context: ValidationContext, status: str) -> RegisterTradingReportRequest:
    metrics = context.trading_metrics
    if metrics is None:
        raise PipelineError("Trading report requires context.trading_metrics")

    backtest_result = context.backtest_result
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
            "min_sharpe": context.config.min_sharpe,
            "max_drawdown": context.config.max_drawdown,
            "min_profit_factor": context.config.min_profit_factor,
            "min_total_trades": context.config.min_total_trades,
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


def _passes_output_r_squared(row: dict[str, float], config: ValidationConfig) -> bool:
    value = row.get("r_squared")
    return value is not None and value >= config.min_r_squared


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
