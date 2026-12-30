# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.



"""Validation registry with promotion gate evaluation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

import asyncpg
import structlog

from cadlag_ce.core.exceptions import InvalidRequestError, ResourceNotFoundError
from cadlag_ce.core.validation_criteria import PREDICTIVE_CRITERIA, TRADING_CRITERIA, is_valid_criterion
from cadlag_ce.pipeline.types import validation_defaults

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from cadlag_ce.pipeline.types import ValidationConfig

logger = structlog.get_logger(__name__)

VALID_REPORT_TYPES = frozenset({"PREDICTIVE", "TRADING", "BENCHMARK", "PAPER"})

VALID_PASS_FAIL = frozenset({"PENDING", "PASS", "FAIL", "CONDITIONAL"})

_POLICIES = ("standard", "holding")
_OUTPUT_TYPES = tuple(PREDICTIVE_CRITERIA)


@dataclass
class ValidationReport:
    """DDL source: validation_reports."""

    id: str
    report_type: str
    pass_fail: str = "PENDING"
    promotion_eligible: bool = False
    model_version_id: str | None = None
    report_subtype: str | None = None
    accuracy: float | None = None
    f1_score: float | None = None
    precision_score: float | None = None
    recall_score: float | None = None
    auc_roc: float | None = None
    r_squared: float | None = None
    mae: float | None = None
    rmse: float | None = None
    sharpe_ratio: float | None = None
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None
    max_drawdown: float | None = None
    win_rate: float | None = None
    profit_factor: float | None = None
    total_trades: int | None = None
    sqn: float | None = None
    total_return: float | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    label_set_version_id: str | None = None
    strategy_version_id: str | None = None
    backtest_run_id: str | None = None
    session_id: str | None = None
    duration_seconds: float | None = None
    gate_details: dict[str, Any] | None = None
    leakage_findings: dict[str, Any] | None = None
    drift_findings: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None
    created_at: str | None = None


@dataclass
class RegisterPredictiveReportRequest:
    model_version_id: str
    report_type: str = "PREDICTIVE"
    strategy_version_id: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    label_set_version_id: str | None = None
    accuracy: float | None = None
    f1_score: float | None = None
    precision_score: float | None = None
    recall_score: float | None = None
    auc_roc: float | None = None
    r_squared: float | None = None
    mae: float | None = None
    rmse: float | None = None
    pass_fail: str = "PENDING"
    gate_details: dict[str, Any] | None = None
    leakage_findings: dict[str, Any] | None = None
    drift_findings: dict[str, Any] | None = None
    promotion_eligible: bool = False
    metadata: dict[str, Any] | None = None


@dataclass
class RegisterTradingReportRequest:
    model_version_id: str | None = None
    report_type: str = "TRADING"
    report_subtype: str | None = None
    strategy_version_id: str | None = None
    dataset_version_id: str | None = None
    feature_set_version_id: str | None = None
    backtest_run_id: str | None = None
    session_id: str | None = None
    duration_seconds: float | None = None
    sharpe_ratio: float | None = None
    max_drawdown: float | None = None
    win_rate: float | None = None
    profit_factor: float | None = None
    total_trades: int | None = None
    total_return: float | None = None
    sortino_ratio: float | None = None
    calmar_ratio: float | None = None
    sqn: float | None = None
    pass_fail: str = "PENDING"
    gate_details: dict[str, Any] | None = None
    leakage_findings: dict[str, Any] | None = None
    drift_findings: dict[str, Any] | None = None
    promotion_eligible: bool = False
    metadata: dict[str, Any] | None = None


RegisterValidationReportRequest = RegisterPredictiveReportRequest | RegisterTradingReportRequest


@dataclass
class PromotionStatus:
    """Whether a strategy version has the validation evidence its next status needs.

    ``eligible`` is the answer for ``VALIDATED``. ``live_eligible`` is the answer for ``LIVE``: every gate also has
    a PASS judged by criteria no looser than the current defaults. ``live_gates`` holds one entry per gate, and
    ``live_reason`` names each gate that does not count and why.
    """

    eligible: bool
    reason: str
    missing_gates: list[str] | None = None
    leakage_detected: bool = False
    live_eligible: bool = False
    live_reason: str | None = None
    live_gates: list[dict[str, Any]] | None = None


def _records_criterion(value: object) -> bool:
    return value is None or isinstance(value, bool | int | float)


def _is_looser(name: str, value: Any, default: Any) -> bool:
    """Return whether a valid recorded *value* is looser than the current *default* of the criterion *name*."""
    # Identity tests: a default of 0 is a bound, and in Python 0 == False.
    if default is None or default is False:
        return False
    if value is None:
        return True
    if default is True:
        return value is False
    return bool(value < default if name.startswith("min_") else value > default)


def _counts_for_live(
    report: ValidationReport, defaults: Mapping[str, ValidationConfig], model_output_type: object
) -> tuple[bool, list[dict[str, Any]], str | None]:
    """Judge one PASS: whether it counts for LIVE, its looser criteria, and why it does not count."""
    details = report.gate_details or {}
    # A recorded null is recorded, so it never falls back. Tuple membership, since filed details hold any JSON.
    if report.report_type == "TRADING":
        policy = details.get("policy", "standard")
        if policy not in _POLICIES:
            return False, [], f"unknown policy {policy!r}"
        names, block = TRADING_CRITERIA, defaults[policy]
    else:
        output_type = details.get("output_type", model_output_type)
        if output_type not in _OUTPUT_TYPES:
            return False, [], f"unknown output_type {output_type!r}"
        # The predictive criteria are the same under both policies.
        names, block = PREDICTIVE_CRITERIA[output_type], defaults["standard"]

    recorded = {name: details[name] for name in names if name in details}
    if not any(_records_criterion(value) for value in recorded.values()):
        return False, [], "records no criteria"
    for name, value in recorded.items():
        if not is_valid_criterion(name, value):
            return False, [], f"invalid value for {name}"
    looser = [
        {"criterion": name, "applied": value, "default": getattr(block, name)}
        for name, value in recorded.items()
        if _is_looser(name, value, getattr(block, name))
    ]
    return not looser, looser, "looser than the current defaults" if looser else None


def _live_gate(
    gate: str,
    reports: Sequence[ValidationReport],
    defaults: Mapping[str, ValidationConfig],
    model_output_type: object = None,
) -> dict[str, Any]:
    """Return the ``live_gates`` entry of one gate from its reports, newest first."""
    judged = [(r, *_counts_for_live(r, defaults, model_output_type)) for r in reports if r.pass_fail == "PASS"]
    # The latest PASS that counts, else the latest PASS.
    named = next((row for row in judged if row[1]), judged[0] if judged else None)
    report, counts, looser, reason = named or (None, False, [], "no PASS")
    if any(r.leakage_findings for r in reports):
        counts = False
        reason = f"{reason} and data leakage detected" if reason else "data leakage detected"
    policy = None
    if report is not None and report.report_type == "TRADING":
        recorded = (report.gate_details or {}).get("policy", "standard")
        policy = recorded if recorded in _POLICIES else None
    return {
        "gate": gate,
        "report_id": report.id if report is not None else None,
        "counts_for_live": counts,
        "policy": policy,
        "looser_criteria": looser,
        "reason": reason,
    }



def _recorded_costs(value: object) -> dict[str, Any] | None:
    """Return the costs *value* records and their source; ``None`` when it records neither."""
    if not isinstance(value, dict):
        return None
    costs = {key: value.get(key) for key in ("fill_sim_config", "fill_sim_source")}
    return None if all(item is None for item in costs.values()) else costs


async def _insert_report_row(conn: asyncpg.Connection, query: str, *args: Any) -> asyncpg.Record:
    try:
        row = await conn.fetchrow(query, *args)
    except asyncpg.CheckViolationError as exc:
        if exc.constraint_name != "validation_reports_pass_fail_check":
            raise
        raise InvalidRequestError(f"pass_fail must be one of {sorted(VALID_PASS_FAIL)}.") from exc
    except asyncpg.ForeignKeyViolationError as exc:
        field = {
            "validation_reports_model_version_id_fkey": "model_version_id",
            "validation_reports_strategy_version_id_fkey": "strategy_version_id",
            "validation_reports_dataset_version_id_fkey": "dataset_version_id",
            "validation_reports_feature_set_version_id_fkey": "feature_set_version_id",
            "validation_reports_label_set_version_id_fkey": "label_set_version_id",
            "validation_reports_session_id_fkey": "session_id",
        }.get(exc.constraint_name)
        if field is None:
            raise
        raise ResourceNotFoundError(f"Report reference {field} not found.") from exc
    assert row is not None
    return row


class ValidationRegistry:
    """Registry for validation reports and promotion gate evaluation."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        audit: Any,
        extension_registry: Any | None = None,
    ) -> None:
        self.pool = pool
        self.audit = audit
        self.extension_registry = extension_registry

    async def register_report(
        self,
        req: RegisterValidationReportRequest,
    ) -> ValidationReport:
        if req.report_type not in VALID_REPORT_TYPES:
            raise ValueError(f"Invalid report_type '{req.report_type}'. Valid types: {sorted(VALID_REPORT_TYPES)}.")

        if isinstance(req, RegisterPredictiveReportRequest):
            return await self._insert_predictive_report(req)
        elif isinstance(req, RegisterTradingReportRequest):
            return await self._insert_trading_report(req)
        else:
            raise ValueError(f"Unsupported request type: {type(req).__name__}")

    async def get_report(self, report_id: str) -> ValidationReport:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM validation_reports WHERE id = $1::uuid",
                UUID(report_id),
            )
        if row is None:
            raise ValueError(f"Validation report '{report_id}' not found")
        return self._row_to_report(row)

    async def list_reports(
        self,
        model_version_id: str | None = None,
        report_type: str | None = None,
        pass_fail: str | None = None,
        strategy_version_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ValidationReport]:
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if model_version_id is not None:
            conditions.append(f"model_version_id = ${idx}::uuid")
            params.append(UUID(model_version_id))
            idx += 1
        if report_type is not None:
            conditions.append(f"report_type = ${idx}")
            params.append(report_type)
            idx += 1
        if pass_fail is not None:
            conditions.append(f"pass_fail = ${idx}")
            params.append(pass_fail)
            idx += 1
        if strategy_version_id is not None:
            conditions.append(f"strategy_version_id = ${idx}::uuid")
            params.append(UUID(strategy_version_id))
            idx += 1

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = (
            f"SELECT * FROM validation_reports {where_clause} ORDER BY created_at DESC LIMIT ${idx} OFFSET ${idx + 1}"
        )
        params.extend([limit, offset])

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        return [self._row_to_report(r) for r in rows]

    async def get_promotion_status(
        self,
        strategy_version_id: str,
    ) -> PromotionStatus:
        strategy = await self._get_strategy(strategy_version_id)
        model_version_ids: list[str] = list(strategy.model_versions)

        if self.extension_registry is not None:
            gate_provider = self.extension_registry.get("cadlag.promotion", "three_tier_gate")
            if gate_provider is not None:
                result = gate_provider.evaluate_strategy(strategy_version_id, model_version_ids)
                assert isinstance(result, PromotionStatus)
                return result

        trading_reports = await self._get_reports(
            strategy_version_id=strategy_version_id,
            report_type="TRADING",
        )
        defaults = {policy: validation_defaults(policy) for policy in _POLICIES}
        live_gates = [_live_gate("strategy: trading", trading_reports, defaults)]
        # Every model's reports are read before any return, so every answer carries all the gates.
        predictive_reports: dict[str, list[ValidationReport]] = {}
        for model_tag in model_version_ids:
            model = await self._resolve_model_by_tag(model_tag)
            predictive_reports[model_tag] = await self._get_reports(
                model_version_id=str(model["id"]),
                report_type="PREDICTIVE",
            )
            live_gates.append(
                _live_gate(
                    f"{model_tag}: predictive",
                    predictive_reports[model_tag],
                    defaults,
                    model["config_json"].get("output_type"),
                )
            )
        # Shown only: the costs never decide whether a PASS counts.
        live_gates[0]["costs"] = await self._report_costs(
            next((r for r in trading_reports if r.id == live_gates[0]["report_id"]), None)
        )
        live_reason = "; ".join(f"{g['gate']}: {g['reason']}" for g in live_gates if not g["counts_for_live"]) or None

        if any(r.leakage_findings for r in trading_reports):
            return PromotionStatus(
                eligible=False,
                reason=f"Data leakage detected for strategy {strategy_version_id}",
                missing_gates=["strategy: trading"],
                leakage_detected=True,
                live_reason=live_reason,
                live_gates=live_gates,
            )

        has_trading_pass = any(r.pass_fail == "PASS" for r in trading_reports)

        if not model_version_ids:
            if not has_trading_pass:
                return PromotionStatus(
                    eligible=False,
                    reason="Rule-based strategy: no passing strategy-scoped TRADING validation report",
                    missing_gates=["strategy: trading"],
                    live_reason=live_reason,
                    live_gates=live_gates,
                )
            return PromotionStatus(
                eligible=True,
                reason="Rule-based strategy: trading gate passed (no predictive gate required)",
                live_eligible=live_reason is None,
                live_reason=live_reason,
                live_gates=live_gates,
            )

        missing_gates: list[str] = []
        for model_tag, predictive in predictive_reports.items():
            if any(r.leakage_findings for r in predictive):
                return PromotionStatus(
                    eligible=False,
                    reason=f"Data leakage detected in model {model_tag}",
                    missing_gates=[f"{model_tag}: predictive"],
                    leakage_detected=True,
                    live_reason=live_reason,
                    live_gates=live_gates,
                )
            if not any(r.pass_fail == "PASS" for r in predictive):
                missing_gates.append(f"{model_tag}: predictive")

        if not has_trading_pass:
            missing_gates.append("strategy: trading")

        if missing_gates:
            return PromotionStatus(
                eligible=False,
                reason=f"Missing promotion gates: {', '.join(missing_gates)}",
                missing_gates=missing_gates,
                live_reason=live_reason,
                live_gates=live_gates,
            )

        return PromotionStatus(
            eligible=True,
            reason="All model predictive gates and the strategy-scoped trading gate passed (2-tier)",
            live_eligible=live_reason is None,
            live_reason=live_reason,
            live_gates=live_gates,
        )


    async def _report_costs(self, report: ValidationReport | None) -> dict[str, Any] | None:
        if report is None:
            return None
        costs = _recorded_costs((report.gate_details or {}).get("costs"))
        if costs is None and report.backtest_run_id:
            costs = _recorded_costs(await self._run_settings(report.backtest_run_id))
        return costs or {"fill_sim_config": None, "fill_sim_source": "unknown"}

    async def _run_settings(self, backtest_run_id: str) -> object:
        """Return the settings of a stored run; ``None`` when the ID names no run."""
        try:
            run_id = UUID(backtest_run_id)
        except ValueError:
            # A filed report's run ID is free text.
            return None
        async with self.pool.acquire() as conn:
            settings = await conn.fetchval("SELECT run_settings FROM backtest_results WHERE run_id = $1", run_id)
        return json.loads(settings) if isinstance(settings, str) else settings

    async def _insert_predictive_report(
        self,
        req: RegisterPredictiveReportRequest,
    ) -> ValidationReport:
        async with self.pool.acquire() as conn:
            row = await _insert_report_row(
                conn,
                """INSERT INTO validation_reports
                   (model_version_id, report_type, strategy_version_id,
                    dataset_version_id, feature_set_version_id, label_set_version_id,
                    accuracy, f1_score, precision_score, recall_score, auc_roc,
                    r_squared, mae, rmse,
                    pass_fail, gate_details, leakage_findings, drift_findings,
                    promotion_eligible, metadata)
                   VALUES ($1::uuid, $2, $3::uuid, $4::uuid, $5::uuid, $6::uuid,
                           $7, $8, $9, $10, $11,
                           $12, $13, $14,
                           $15, $16::jsonb, $17::jsonb, $18::jsonb,
                           $19, $20::jsonb)
                   RETURNING *""",
                UUID(req.model_version_id),
                req.report_type,
                UUID(req.strategy_version_id) if req.strategy_version_id else None,
                UUID(req.dataset_version_id) if req.dataset_version_id else None,
                UUID(req.feature_set_version_id) if req.feature_set_version_id else None,
                UUID(req.label_set_version_id) if req.label_set_version_id else None,
                req.accuracy,
                req.f1_score,
                req.precision_score,
                req.recall_score,
                req.auc_roc,
                req.r_squared,
                req.mae,
                req.rmse,
                req.pass_fail,
                json.dumps(req.gate_details) if req.gate_details else None,
                json.dumps(req.leakage_findings) if req.leakage_findings else None,
                json.dumps(req.drift_findings) if req.drift_findings else None,
                req.promotion_eligible,
                json.dumps(req.metadata) if req.metadata else None,
            )

        report = self._row_to_report(row)

        await self.audit.log(
            entity_type="validation_report",
            entity_id=report.id,
            action="register_report",
            new_value={
                "report_type": report.report_type,
                "pass_fail": report.pass_fail,
                "model_version_id": report.model_version_id,
            },
        )

        return report

    async def _insert_trading_report(
        self,
        req: RegisterTradingReportRequest,
    ) -> ValidationReport:
        async with self.pool.acquire() as conn:
            row = await _insert_report_row(
                conn,
                """INSERT INTO validation_reports
                   (model_version_id, report_type, report_subtype,
                    strategy_version_id, dataset_version_id, feature_set_version_id,
                    backtest_run_id, session_id, duration_seconds,
                    sharpe_ratio, sortino_ratio, calmar_ratio,
                    max_drawdown, win_rate, profit_factor,
                    total_trades, sqn, total_return,
                        pass_fail, gate_details, leakage_findings, drift_findings,
                    promotion_eligible, metadata)
                   VALUES ($1::uuid, $2, $3,
                           $4::uuid, $5::uuid, $6::uuid,
                           $7, $8::uuid, $9,
                           $10, $11, $12,
                           $13, $14, $15,
                           $16, $17, $18,
                           $19, $20::jsonb, $21::jsonb, $22::jsonb,
                           $23, $24::jsonb)
                   RETURNING *""",
                UUID(req.model_version_id) if req.model_version_id else None,
                req.report_type,
                req.report_subtype,
                UUID(req.strategy_version_id) if req.strategy_version_id else None,
                UUID(req.dataset_version_id) if req.dataset_version_id else None,
                UUID(req.feature_set_version_id) if req.feature_set_version_id else None,
                req.backtest_run_id,
                UUID(req.session_id) if req.session_id else None,
                req.duration_seconds,
                req.sharpe_ratio,
                req.sortino_ratio,
                req.calmar_ratio,
                req.max_drawdown,
                req.win_rate,
                req.profit_factor,
                req.total_trades,
                req.sqn,
                req.total_return,
                req.pass_fail,
                json.dumps(req.gate_details) if req.gate_details else None,
                json.dumps(req.leakage_findings) if req.leakage_findings else None,
                json.dumps(req.drift_findings) if req.drift_findings else None,
                req.promotion_eligible,
                json.dumps(req.metadata) if req.metadata else None,
            )

        report = self._row_to_report(row)

        await self.audit.log(
            entity_type="validation_report",
            entity_id=report.id,
            action="register_report",
            new_value={
                "report_type": report.report_type,
                "pass_fail": report.pass_fail,
                "strategy_version_id": report.strategy_version_id,
            },
        )

        return report

    async def _get_strategy(self, strategy_version_id: str) -> Any:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id, model_versions FROM strategy_versions WHERE id = $1::uuid",
                UUID(strategy_version_id),
            )
        if row is None:
            raise ValueError(f"Strategy version '{strategy_version_id}' not found")

        class _StrategyShim:
            id: str
            model_versions: list[str]

        shim = _StrategyShim()
        shim.id = str(row["id"])
        shim.model_versions = list(row["model_versions"]) if row["model_versions"] else []
        return shim

    async def _resolve_model_by_tag(self, version_tag: str) -> dict[str, Any]:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT id, version_tag, status, config_json FROM model_artifacts WHERE version_tag = $1",
                version_tag,
            )
        if row is None:
            raise ValueError(f"Model version tag '{version_tag}' not found")
        config = row["config_json"]
        return {**dict(row), "config_json": (json.loads(config) if isinstance(config, str) else config) or {}}

    async def _get_reports(
        self,
        *,
        model_version_id: str | None = None,
        strategy_version_id: str | None = None,
        report_type: str | None = None,
    ) -> list[ValidationReport]:
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if model_version_id is not None:
            conditions.append(f"model_version_id = ${idx}::uuid")
            params.append(UUID(model_version_id))
            idx += 1
        if strategy_version_id is not None:
            conditions.append(f"strategy_version_id = ${idx}::uuid")
            params.append(UUID(strategy_version_id))
            idx += 1
        if report_type is not None:
            conditions.append(f"report_type = ${idx}")
            params.append(report_type)
            idx += 1

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = f"SELECT * FROM validation_reports {where_clause} ORDER BY created_at DESC"

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        return [self._row_to_report(r) for r in rows]

    @staticmethod
    def _row_to_report(row: Any) -> ValidationReport:
        def _json_col(val: Any) -> dict[str, Any] | None:
            if val is None:
                return None
            if isinstance(val, str):
                parsed: dict[str, Any] | None = json.loads(val)
                return parsed
            if isinstance(val, dict):
                return dict(val)
            return None

        return ValidationReport(
            id=str(row["id"]),
            report_type=row["report_type"],
            pass_fail=row["pass_fail"],
            promotion_eligible=row["promotion_eligible"],
            model_version_id=str(row["model_version_id"]) if row.get("model_version_id") else None,
            report_subtype=row.get("report_subtype"),
            accuracy=row.get("accuracy"),
            f1_score=row.get("f1_score"),
            precision_score=row.get("precision_score"),
            recall_score=row.get("recall_score"),
            auc_roc=row.get("auc_roc"),
            r_squared=row.get("r_squared"),
            mae=row.get("mae"),
            rmse=row.get("rmse"),
            sharpe_ratio=row.get("sharpe_ratio"),
            sortino_ratio=row.get("sortino_ratio"),
            calmar_ratio=row.get("calmar_ratio"),
            max_drawdown=row.get("max_drawdown"),
            win_rate=row.get("win_rate"),
            profit_factor=row.get("profit_factor"),
            total_trades=row.get("total_trades"),
            sqn=row.get("sqn"),
            total_return=row.get("total_return"),
            dataset_version_id=str(row["dataset_version_id"]) if row.get("dataset_version_id") else None,
            feature_set_version_id=str(row["feature_set_version_id"]) if row.get("feature_set_version_id") else None,
            label_set_version_id=str(row["label_set_version_id"]) if row.get("label_set_version_id") else None,
            strategy_version_id=str(row["strategy_version_id"]) if row.get("strategy_version_id") else None,
            backtest_run_id=row.get("backtest_run_id"),
            session_id=str(row["session_id"]) if row.get("session_id") else None,
            duration_seconds=row.get("duration_seconds"),
            gate_details=_json_col(row.get("gate_details")),
            leakage_findings=_json_col(row.get("leakage_findings")),
            drift_findings=_json_col(row.get("drift_findings")),
            metadata=_json_col(row.get("metadata")),
            created_at=str(row["created_at"]),
        )
