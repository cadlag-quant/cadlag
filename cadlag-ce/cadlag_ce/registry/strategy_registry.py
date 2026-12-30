# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Strategy version registry with 6-state FSM lifecycle management."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID

import asyncpg
import structlog

if TYPE_CHECKING:
    import builtins
    from collections.abc import Awaitable, Callable, Mapping

    from cadlag_ce.registry.validation_registry import PromotionStatus

from cadlag_ce.core.artifact_hash import compare_recorded_hashes
from cadlag_ce.core.domain import DataSourceRequirement, VersionBindings
from cadlag_ce.core.exceptions import ConflictError, InvalidRequestError, ResourceNotFoundError
from cadlag_ce.core.parameter_timeline import normalize_parameters

logger = structlog.get_logger(__name__)

# Longest a move into LIVE waits for the promotion status, which it reads while it holds the version's row lock.
# A read takes milliseconds, so one still running after this long is stuck, for instance on a connection that only
# a writer waiting for this row can free. Five seconds is the lock wait a live start's publication allows.
PROMOTION_STATUS_TIMEOUT_SECONDS = 5.0


class InvalidTransitionError(Exception):
    """Raised when a lifecycle transition is not in the canonical FSM."""



class PromotionRefusedError(ValueError):
    """Raised when a version's validation evidence does not allow its move into ``LIVE``.

    ``refusal`` names each gate that does not count for ``LIVE`` and why.
    """

    def __init__(self, refusal: str) -> None:
        super().__init__(f"Cannot transition to LIVE: {refusal}")
        self.refusal = refusal


STRATEGY_STATUSES = (
    "REGISTERED",
    "TESTING",
    "VALIDATED",
    "PAPER_TRADING",
    "LIVE",
    "RETIRED",
)


@dataclass(frozen=True)
class TransitionMeta:
    trigger: str
    transition_type: str


TRANSITIONS: dict[tuple[str, str], TransitionMeta] = {
    ("REGISTERED", "TESTING"): TransitionMeta(trigger="start_validation", transition_type="auto"),
    ("TESTING", "VALIDATED"): TransitionMeta(trigger="validation_passes", transition_type="auto"),
    ("TESTING", "REGISTERED"): TransitionMeta(trigger="validation_fails", transition_type="auto"),
    ("VALIDATED", "PAPER_TRADING"): TransitionMeta(trigger="user_promote", transition_type="manual"),
    ("VALIDATED", "LIVE"): TransitionMeta(trigger="user_promote_skip_paper", transition_type="manual"),
    ("PAPER_TRADING", "LIVE"): TransitionMeta(trigger="user_promote", transition_type="manual"),
    ("PAPER_TRADING", "VALIDATED"): TransitionMeta(trigger="user_revert", transition_type="manual"),
    ("LIVE", "RETIRED"): TransitionMeta(trigger="user_retire", transition_type="manual"),
    ("LIVE", "PAPER_TRADING"): TransitionMeta(trigger="user_demote", transition_type="manual"),
    ("VALIDATED", "RETIRED"): TransitionMeta(trigger="user_retire", transition_type="manual"),
    # A re-baseline moves a version onto a new validated run and keeps its status.
    ("VALIDATED", "VALIDATED"): TransitionMeta(trigger="user_rebaseline", transition_type="manual"),
    ("PAPER_TRADING", "PAPER_TRADING"): TransitionMeta(trigger="user_rebaseline", transition_type="manual"),
    ("LIVE", "LIVE"): TransitionMeta(trigger="user_rebaseline", transition_type="manual"),
}


ParameterStatus = Literal["not_validated", "matches_validated", "differs_from_validated"]



_BASELINE_COLUMN = (
    "(SELECT br.run_settings FROM backtest_results br "
    "WHERE br.run_id = strategy_versions.validated_bindings_id) AS validated_run_settings"
)


def data_symbols(strategy: StrategyVersion) -> frozenset[str]:
    """Return the symbols a strategy version may be tested and deployed on.

    They are its own ``symbol`` and the other symbols of the ``ohlcv`` entry of its data source requirements that
    lists it, which is how a version names an alias for the symbol of its data.
    """
    symbols = {strategy.symbol}
    for entry in strategy.data_source_requirements:
        if entry.get("source_type") == "ohlcv" and strategy.symbol in entry.get("symbols", []):
            symbols.update(entry["symbols"])
    return frozenset(symbols)


def data_symbol_refusal(strategy: StrategyVersion, data_symbol: str) -> str | None:
    """Return the refusal for data of ``data_symbol``, or ``None`` when the version may use it."""
    allowed = data_symbols(strategy)
    if data_symbol in allowed:
        return None
    return (
        f"the data is of symbol '{data_symbol}', but strategy version '{strategy.strategy_name}' "
        f"({strategy.version_tag}) trades '{strategy.symbol}' and lists {sorted(allowed)}. "
        f"Register a version that lists '{data_symbol}' in the symbols of its ohlcv "
        "data_source_requirements entry."
    )


def promotion_refusal(status: PromotionStatus) -> str:
    """Return the refusal for a promotion status that is not eligible for ``LIVE``, naming each gate and why."""
    gates = [_gate_refusal(gate) for gate in status.live_gates or [] if not gate["counts_for_live"]]
    if gates:
        return f"promotion to LIVE is refused: {'; '.join(gates)}"
    # A promotion provider's status lists no live gates.
    missing = ", ".join(status.missing_gates or []) or "none listed"
    return f"promotion to LIVE is refused, missing gates: {missing}. {status.reason}"


def _gate_refusal(gate: Mapping[str, Any]) -> str:
    report = "" if gate["report_id"] is None else f" (report {gate['report_id']})"
    looser = ", ".join(
        f"{row['criterion']}={json.dumps(row['applied'])} (default {json.dumps(row['default'])})"
        for row in gate["looser_criteria"]
    )
    return f"{gate['gate']}: {gate['reason']}{report}{f': {looser}' if looser else ''}"


def same_parameters(left: object, right: object) -> bool:
    """Return whether two parameter values are equal once normalized.

    Null and an empty mapping are equal, and so are schedule keys that name the same
    instants in different accepted forms. Raises ``InvalidRequestError`` for a value that
    breaks the parameter rules.
    """
    return normalize_parameters(left) == normalize_parameters(right)


@dataclass
class StrategyVersion:
    id: str
    strategy_name: str
    version_tag: str
    model_versions: list[str]
    status: str
    symbol: str
    timeframes: list[int]
    data_source_requirements: list[dict[str, Any]]
    adapter_class: str
    initial_cash: float = 5000.0
    risk_profile_id: str | None = None
    selected_params: dict[str, Any] | None = None
    allocation: dict[str, Any] | None = None
    expected_output_schema: dict[str, Any] | None = None
    validated_bindings_id: str | None = None
    metadata: dict[str, Any] | None = None
    created_at: str | None = None
    updated_at: str | None = None
    params_revision: int = 0
    validated_parameters: dict[str, Any] | None = None
    parameter_status: ParameterStatus = "not_validated"


@dataclass
class RegisterStrategyRequest:
    strategy_name: str
    version_tag: str
    model_versions: list[str]
    symbol: str
    timeframes: list[int]
    risk_profile_id: str | None = None
    data_source_requirements: list[dict[str, Any]] | None = None
    selected_params: dict[str, Any] | None = None
    allocation: dict[str, Any] | None = None
    initial_cash: float = 5000.0
    expected_output_schema: dict[str, Any] | None = None
    adapter_class: str = "ThresholdStrategyAdapter"
    metadata: dict[str, Any] | None = None


@dataclass
class StrategyFilters:
    status: str | None = None
    strategy_name: str | None = None
    symbol: str | None = None


def run_strategy_check(payload: dict[str, Any]) -> bool:
    from cadlag_ce.execution.strategy_adapter import run_checked_child

    return run_checked_child("cadlag_ce.execution.strategy_adapter:check_adapter", payload, timeout=60) is True


async def _check_adapter(name: str, params: Mapping[str, Any]) -> None:
    from cadlag_ce.execution.strategy_adapter import (
        check_strategy_parameters,
        is_builtin_adapter,
        resolve_adapter_class,
    )

    if is_builtin_adapter(name):
        check_strategy_parameters(resolve_adapter_class(name), params)
        return
    if not await asyncio.to_thread(run_strategy_check, {"adapter_class": name, "params": params}):
        raise RuntimeError("Invalid strategy check reply")


class StrategyRegistry:
    """Registry for strategy version lifecycle management."""

    def __init__(
        self,
        pool: asyncpg.Pool,
        audit: Any,
        *,
        promotion_status: Callable[[str], Awaitable[PromotionStatus]] | None = None,
    ) -> None:
        """Create the registry.

        ``promotion_status`` reads a version's promotion status. With it, a move into ``LIVE`` from another
        status is refused unless the version is eligible; without it, no promotion guard applies.
        """
        self.pool = pool
        self.audit = audit
        self._promotion_status = promotion_status

    async def register(self, req: RegisterStrategyRequest) -> StrategyVersion:

        selected_params = normalize_parameters(req.selected_params)

        for tag in req.model_versions:
            model = await self._resolve_model_by_tag(tag)
            if model is None:
                raise ResourceNotFoundError(
                    f"model_versions contains unknown version_tag '{tag}'. "
                    f"Register the model first via ModelRegistry.register()."
                )

        await _check_adapter(req.adapter_class, selected_params)

        dsr = self._normalize_data_source_requirements(req)

        risk_profile_uuid: UUID | None = None
        if req.risk_profile_id is not None:
            risk_profile_uuid = UUID(req.risk_profile_id)

        async with self.pool.acquire() as conn:
            try:
                row = await conn.fetchrow(
                    """INSERT INTO strategy_versions
                       (strategy_name, version_tag, model_versions, status,
                        symbol, timeframes, data_source_requirements,
                        selected_params, allocation, initial_cash,
                        expected_output_schema, adapter_class, metadata,
                        risk_profile_id)
                       VALUES ($1, $2, $3, 'REGISTERED', $4, $5, $6::jsonb,
                               $7::jsonb, $8::jsonb, $9,
                               $10::jsonb, $11, $12::jsonb, $13)
                       RETURNING *""",
                    req.strategy_name,
                    req.version_tag,
                    req.model_versions,
                    req.symbol,
                    req.timeframes,
                    json.dumps(dsr),
                    json.dumps(selected_params),
                    json.dumps(req.allocation) if req.allocation else None,
                    req.initial_cash,
                    json.dumps(req.expected_output_schema) if req.expected_output_schema else None,
                    req.adapter_class,
                    json.dumps(req.metadata) if req.metadata else None,
                    risk_profile_uuid,
                )
            except asyncpg.UniqueViolationError as exc:
                if exc.constraint_name != "strategy_versions_strategy_name_version_tag_key":
                    raise
                raise ConflictError(
                    f"Strategy '{req.strategy_name}' already has version_tag '{req.version_tag}'."
                ) from exc
            except asyncpg.ForeignKeyViolationError as exc:
                if exc.constraint_name != "strategy_versions_risk_profile_id_fkey":
                    raise
                raise ResourceNotFoundError(f"risk_profile_id '{req.risk_profile_id}' not found.") from exc

        sv = self._row_to_strategy_version(row)

        await self.audit.log(
            entity_type="strategy_version",
            entity_id=str(sv.id),
            action="register",
            new_value={
                "status": sv.status,
                "strategy_name": sv.strategy_name,
                "version_tag": sv.version_tag,
            },
        )

        return sv

    async def get(self, strategy_version_id: str) -> StrategyVersion:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                f"SELECT *, {_BASELINE_COLUMN} FROM strategy_versions WHERE id = $1::uuid",
                UUID(strategy_version_id),
            )
        if row is None:
            raise ValueError(f"Strategy version '{strategy_version_id}' not found")
        return self._row_to_strategy_version(row)

    async def list(
        self,
        filters: StrategyFilters | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[StrategyVersion]:
        conditions: list[str] = []
        params: list[Any] = []
        idx = 1

        if filters is not None:
            if filters.status is not None:
                conditions.append(f"status = ${idx}")
                params.append(filters.status)
                idx += 1
            if filters.strategy_name is not None:
                conditions.append(f"strategy_name = ${idx}")
                params.append(filters.strategy_name)
                idx += 1
            if filters.symbol is not None:
                conditions.append(f"symbol = ${idx}")
                params.append(filters.symbol)
                idx += 1

        where_clause = ""
        if conditions:
            where_clause = "WHERE " + " AND ".join(conditions)

        query = (
            f"SELECT *, {_BASELINE_COLUMN} FROM strategy_versions {where_clause} "
            f"ORDER BY created_at DESC LIMIT ${idx} OFFSET ${idx + 1}"
        )
        params.extend([limit, offset])

        async with self.pool.acquire() as conn:
            rows = await conn.fetch(query, *params)

        return [self._row_to_strategy_version(r) for r in rows]

    async def update_status(
        self,
        strategy_version_id: str,
        new_status: str,
        reason: str = "",
        validated_bindings_id: str | UUID | None = None,
        *,
        conn: asyncpg.Connection | None = None,
    ) -> StrategyVersion:
        """Move a strategy version to a new status through the canonical transition table.

        A transition to ``VALIDATED`` and a re-baseline (a version in ``VALIDATED``, ``PAPER_TRADING``
        or ``LIVE`` moving to its own status) must name a promotion-grade run in
        ``validated_bindings_id``, and the run has to pass the validated gate. A re-baseline keeps the
        status and moves the version onto the named run; naming the run the version already holds
        changes nothing. ``validated_bindings_id`` is refused on any other transition.

        A move into ``LIVE`` from another status is also refused unless the version's promotion status is
        eligible for ``LIVE``, when the registry was given a promotion-status reader; the refusal, a
        ``PromotionRefusedError``, names each gate with no pass that counts for ``LIVE`` and why. A
        read that does not return within ``PROMOTION_STATUS_TIMEOUT_SECONDS`` fails the move with a
        ``TimeoutError``, which rolls the transaction back and frees the row.
        """
        if conn is None:
            async with self.pool.acquire() as owned, owned.transaction():
                return await self._update_status_on_connection(
                    strategy_version_id, new_status, reason, validated_bindings_id, conn=owned
                )
        return await self._update_status_on_connection(
            strategy_version_id, new_status, reason, validated_bindings_id, conn=conn
        )

    async def _update_status_on_connection(
        self,
        strategy_version_id: str,
        new_status: str,
        reason: str = "",
        validated_bindings_id: str | UUID | None = None,
        *,
        conn: asyncpg.Connection,
    ) -> StrategyVersion:
        if not conn.is_in_transaction():
            raise ValueError("status publication requires an active transaction")
        current_row = await conn.fetchrow(
            "SELECT * FROM strategy_versions WHERE id = $1::uuid FOR UPDATE", UUID(strategy_version_id)
        )
        if current_row is None:
            raise ValueError(f"Strategy version '{strategy_version_id}' not found")
        current = self._row_to_strategy_version(current_row)
        self._validate_transition(current.status, new_status)

        rebaseline = new_status == current.status

        if rebaseline and validated_bindings_id is None:
            raise InvalidTransitionError(
                f"A re-baseline of a version in {current.status} needs validated_bindings_id "
                "naming a promotion-grade run. Pass the BacktestResult.run_id to re-baseline on."
            )
        if new_status == "VALIDATED" and validated_bindings_id is None:
            raise ValueError(
                "validated_bindings_id is required when transitioning to VALIDATED. "
                "Pass the BacktestResult.run_id that earned the promotion gate PASS."
            )



        sets_run = new_status == "VALIDATED" or rebaseline
        if validated_bindings_id is not None and not sets_run:
            raise ValueError(
                "validated_bindings_id is immutable except on a transition to VALIDATED or a re-baseline in place. "
                "It must not be passed for any other transition."
            )
        named_run: UUID | None = None
        if sets_run:
            assert validated_bindings_id is not None
            named_run = self._uuid(validated_bindings_id, field_name="validated_bindings_id")
            await self._check_validated_run(current, named_run, conn=conn, rebaseline=rebaseline)

        if new_status in ("TESTING", "VALIDATED", "PAPER_TRADING", "LIVE"):
            for tag in current.model_versions:
                model = await self._resolve_model_by_tag(tag, conn=conn)
                if model is None:
                    raise ConflictError(f"Cannot transition to {new_status}: model '{tag}' not found.")
                if model["status"] == "RETIRED":
                    raise ValueError(f"Cannot transition to {new_status}: model '{tag}' is RETIRED.")


        if new_status == "LIVE" and current.status != "LIVE" and self._promotion_status is not None:
            try:
                promotion = await asyncio.wait_for(
                    self._promotion_status(strategy_version_id), PROMOTION_STATUS_TIMEOUT_SECONDS
                )
            except TimeoutError:
                raise TimeoutError(
                    f"The promotion status of strategy version '{strategy_version_id}' was not read within "
                    f"{PROMOTION_STATUS_TIMEOUT_SECONDS:g} seconds, so the move to LIVE failed and nothing was written."
                ) from None
            if not promotion.live_eligible:
                raise PromotionRefusedError(promotion_refusal(promotion))

        held_run = current.validated_bindings_id
        if rebaseline and held_run is not None and UUID(held_run) == named_run:
            # Every check has passed and the version already holds this run: change nothing.
            unchanged = await conn.fetchrow(
                f"SELECT *, {_BASELINE_COLUMN} FROM strategy_versions WHERE id = $1::uuid",
                UUID(strategy_version_id),
            )
            return self._row_to_strategy_version(unchanged)

        update_fields: list[str] = ["status = $2", "updated_at = now()"]
        update_params: list[Any] = [UUID(strategy_version_id), new_status]
        idx = 3

        if named_run is not None:
            update_fields.append(f"validated_bindings_id = ${idx}::uuid")
            update_params.append(named_run)
            idx += 1

        set_clause = ", ".join(update_fields)
        query = f"UPDATE strategy_versions SET {set_clause} WHERE id = $1::uuid RETURNING *, {_BASELINE_COLUMN}"

        row = await conn.fetchrow(query, *update_params)

        sv = self._row_to_strategy_version(row)

        old_value: dict[str, Any] = {"status": current.status}
        new_value: dict[str, Any] = {"status": new_status, "reason": reason}
        if named_run is not None:
            # A status change that keeps the status still shows which run the version moved off and onto.
            old_value["validated_bindings_id"] = held_run
            new_value["validated_bindings_id"] = str(named_run)

        await self.audit.log(
            entity_type="strategy_version",
            entity_id=str(sv.id),
            action=f"status_change:{current.status}->{new_status}",
            actor="system",
            old_value=old_value,
            new_value=new_value,
            metadata={"reason": reason} if reason else None,
            conn=conn,
        )

        return sv

    async def update_allocation(self, strategy_version_id: str, allocation: dict[str, Any]) -> StrategyVersion:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""UPDATE strategy_versions
                   SET allocation = $2::jsonb, updated_at = now()
                   WHERE id = $1::uuid
                   RETURNING *, {_BASELINE_COLUMN}""",
                UUID(strategy_version_id),
                json.dumps(allocation),
            )

        if row is None:
            raise ValueError(f"Strategy version '{strategy_version_id}' not found")

        sv = self._row_to_strategy_version(row)

        await self.audit.log(
            entity_type="strategy_version",
            entity_id=str(sv.id),
            action="update_allocation",
            new_value={"allocation": allocation},
        )

        return sv

    async def update_selected_params(
        self, strategy_version_id: str, params: Mapping[str, Any] | None
    ) -> StrategyVersion:
        """Replace the selected parameters in any status.

        The new values are normalized first, and a value that breaks the parameter rules raises ``InvalidRequestError``
        before a connection is taken. The strategy checks them without holding a connection, and a
        refusal raises ``InvalidRequestError`` before anything is written. Under the row lock the normalized values are compared with
        the stored ones. When they differ, one transaction writes them, increments ``params_revision`` and writes the
        audit row with the old and new values and revisions. When they are equal nothing is written and the version is
        returned with its revision unchanged.
        """
        normalized = normalize_parameters(params)
        version_uuid = UUID(strategy_version_id)
        adapter = await self.pool.fetchval(
            "SELECT adapter_class FROM strategy_versions WHERE id = $1::uuid", version_uuid
        )
        if adapter is None:
            raise ValueError(f"Strategy version '{strategy_version_id}' not found")
        await _check_adapter(adapter, normalized)
        async with self.pool.acquire() as conn, conn.transaction():
            current = await conn.fetchrow(
                """SELECT selected_params, params_revision
                   FROM strategy_versions WHERE id = $1::uuid FOR UPDATE""",
                version_uuid,
            )
            if current is None:
                raise ValueError(f"Strategy version '{strategy_version_id}' not found")
            stored = self._json_col(current["selected_params"])
            if same_parameters(stored, normalized):
                unchanged = await conn.fetchrow(
                    f"SELECT *, {_BASELINE_COLUMN} FROM strategy_versions WHERE id = $1::uuid",
                    version_uuid,
                )
                return self._row_to_strategy_version(unchanged)
            row = await conn.fetchrow(
                f"""UPDATE strategy_versions
                   SET selected_params = $2::jsonb, params_revision = params_revision + 1, updated_at = now()
                   WHERE id = $1::uuid
                   RETURNING *, {_BASELINE_COLUMN}""",
                version_uuid,
                json.dumps(normalized),
            )
            sv = self._row_to_strategy_version(row)
            await self.audit.log(
                entity_type="strategy_version",
                entity_id=str(sv.id),
                action="update_selected_params",
                old_value={"selected_params": stored, "params_revision": current["params_revision"]},
                new_value={"selected_params": normalized, "params_revision": sv.params_revision},
                metadata={"status": sv.status, "parameter_status": sv.parameter_status},
                conn=conn,
            )
        return sv

    async def get_validated_bindings(self, strategy_version_id: str) -> Any:
        current = await self.get(strategy_version_id)
        if current.validated_bindings_id is None:
            raise ValueError(
                f"Strategy version '{strategy_version_id}' has no validated_bindings_id (not yet validated)."
            )

        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM backtest_results WHERE run_id = $1::uuid",
                self._uuid(current.validated_bindings_id, field_name="validated_bindings_id"),
            )

        if row is None:
            raise ValueError(
                f"backtest_results row '{current.validated_bindings_id}' referenced by validated_bindings_id not found."
            )

        bindings_json = row["bindings_json"]
        if isinstance(bindings_json, str):
            bindings_json = json.loads(bindings_json)

        return VersionBindings(**bindings_json) if bindings_json else None

    async def get_active_version(self, strategy_name: str) -> StrategyVersion:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""SELECT *, {_BASELINE_COLUMN} FROM strategy_versions
                   WHERE strategy_name = $1
                     AND status IN ('PAPER_TRADING', 'LIVE')
                   ORDER BY updated_at DESC
                   LIMIT 1""",
                strategy_name,
            )

        if row is None:
            raise ValueError(f"No active (PAPER_TRADING or LIVE) version found for strategy '{strategy_name}'.")

        return self._row_to_strategy_version(row)

    async def resolve_selector(
        self,
        strategy_version_id: str | UUID | None,
        strategy_name: str | None,
    ) -> StrategyVersion:
        """Resolve the execution strategy selector.

        Exact ID lookup takes precedence. Name-only requests resolve to the
        active PAPER_TRADING/LIVE version. When both selectors are supplied,
        they must resolve to the same strategy version.
        """
        if strategy_version_id is None and strategy_name is None:
            raise InvalidRequestError("Provide strategy_version_id or strategy_name.")

        try:
            exact = await self.get(str(strategy_version_id)) if strategy_version_id is not None else None
            if strategy_name is None:
                assert exact is not None
                return exact
            active = await self.get_active_version(strategy_name)
        except ValueError as exc:
            raise ResourceNotFoundError(str(exc)) from exc

        if exact is None:
            return active
        if str(exact.id) != str(active.id):
            raise InvalidRequestError("strategy_version_id and strategy_name resolve to different strategy versions.")
        return exact

    async def _check_validated_run(
        self,
        current: StrategyVersion,
        validated_bindings_id: str | UUID,
        *,
        conn: asyncpg.Connection,
        rebaseline: bool = False,
    ) -> None:
        """Refuse a transition to VALIDATED, or a re-baseline, unless the named run earned it for these parameters."""
        run_id = self._uuid(validated_bindings_id, field_name="validated_bindings_id")
        run = await conn.fetchrow(
            "SELECT strategy_version_id, artifact_manifest, run_settings, bindings_json, symbol FROM backtest_results "
            "WHERE run_id = $1::uuid FOR SHARE",
            run_id,
        )
        action = f"re-baseline {current.status}" if rebaseline else "transition to VALIDATED"
        refusal = f"Cannot {action} with run '{run_id}': "
        if run is None:
            raise ValueError(refusal + "the run does not exist.")
        if str(run["strategy_version_id"]) != str(current.id):
            raise ValueError(refusal + "the run belongs to another strategy version.")
        manifest = self._json_col(run["artifact_manifest"])
        result_metadata = manifest.get("result") if isinstance(manifest, dict) else None
        if not isinstance(result_metadata, dict) or result_metadata.get("promotion_grade") is not True:
            raise ValueError(refusal + "the run is not promotion-grade.")
        settings = self._json_col(run["run_settings"])
        if not isinstance(settings, dict):
            raise ValueError(
                refusal + "the run has no recorded settings. Validate a new promotion-grade run, "
                "or reset the database, which removes all data."
            )
        if not same_parameters(settings.get("parameters"), current.selected_params):
            raise ValueError(refusal + "its parameters differ from the strategy's current selected_params.")
        recorded = VersionBindings.model_validate(self._json_col(run["bindings_json"]) or {})
        reason = compare_recorded_hashes(recorded, await self._registered_binding_hashes(recorded, conn=conn))
        if reason is not None:
            raise ValueError(refusal + reason)

        symbol_reason = data_symbol_refusal(current, str(run["symbol"]))
        if symbol_reason is not None:
            raise ValueError(refusal + symbol_reason)

    @staticmethod
    async def _registered_binding_hashes(recorded: VersionBindings, *, conn: asyncpg.Connection) -> dict[str, Any]:
        """Read the registry's current hashes for a run's bound artifacts; a missing value reads as ``None``."""

        feature = None
        if recorded.feature_set_version_id is not None:
            feature = await conn.fetchrow(
                "SELECT content_hash, dataset_version_id FROM feature_set_versions WHERE id = $1::uuid FOR SHARE",
                recorded.feature_set_version_id,
            )
        dataset_id = recorded.dataset_version_id
        if dataset_id is None and feature is not None:
            dataset_id = feature["dataset_version_id"]
        dataset_hash = None
        if dataset_id is not None:
            dataset_hash = await conn.fetchval(
                "SELECT content_hash FROM dataset_versions WHERE id = $1::uuid FOR SHARE", dataset_id
            )
        model_hashes: dict[str, str | None] = {}
        for model_id in recorded.model_version_ids:
            model_hashes[str(model_id)] = await conn.fetchval(
                "SELECT model_hash FROM model_artifacts WHERE id = $1::uuid FOR SHARE", model_id
            )
        return {
            "dataset_hash": dataset_hash or None,
            "feature_hash": feature["content_hash"] if feature is not None else None,
            "model_hashes": model_hashes,
        }

    def _validate_transition(self, from_status: str, to_status: str) -> None:
        if (from_status, to_status) not in TRANSITIONS:
            raise InvalidTransitionError(
                f"Transition '{from_status}' -> '{to_status}' is not allowed. "
                f"Canonical FSM permits: {sorted(TRANSITIONS.keys())}."
            )

    @staticmethod
    def _uuid(value: str | UUID, *, field_name: str) -> UUID:
        try:
            return value if isinstance(value, UUID) else UUID(value)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a UUID") from exc

    async def _resolve_model_by_tag(
        self, version_tag: str, *, conn: asyncpg.Connection | None = None
    ) -> dict[str, Any] | None:
        if conn is None:
            async with self.pool.acquire() as owned:
                return await self._resolve_model_by_tag(version_tag, conn=owned)
        row = await conn.fetchrow(
            "SELECT id, version_tag, status FROM model_artifacts WHERE version_tag = $1 FOR SHARE",
            version_tag,
        )
        return dict(row) if row else None

    @staticmethod
    def _normalize_data_source_requirements(
        req: RegisterStrategyRequest,
    ) -> builtins.list[dict[str, Any]]:
        if req.data_source_requirements is None:
            return [
                {
                    "source_type": "ohlcv",
                    "symbols": [req.symbol],
                    "timeframes": list(req.timeframes),
                }
            ]

        has_primary_symbol = False
        normalized: list[dict[str, Any]] = []

        for entry in req.data_source_requirements:
            validated = DataSourceRequirement(**entry)
            norm_entry: dict[str, Any] = {
                "source_type": validated.source_type,
                "symbols": list(validated.symbols),
                "timeframes": list(validated.timeframes),
            }
            if validated.source_type == "ohlcv" and req.symbol in validated.symbols:
                has_primary_symbol = True
            normalized.append(norm_entry)

        if not has_primary_symbol:
            raise ValueError(
                f"data_source_requirements must include the primary symbol "
                f"'{req.symbol}' in an ohlcv entry's symbols list"
            )

        return normalized

    @staticmethod
    def _json_col(val: Any) -> Any:
        if isinstance(val, str):
            return json.loads(val)
        return val

    @staticmethod
    def _row_to_strategy_version(
        row: Any,
    ) -> StrategyVersion:
        dsr = row["data_source_requirements"]
        if isinstance(dsr, str):
            dsr = json.loads(dsr)
        if dsr is None:
            dsr = []

        selected_params = StrategyRegistry._json_col(row["selected_params"])
        validated_parameters: Any = None
        parameter_status: ParameterStatus = "not_validated"
        try:
            settings = StrategyRegistry._json_col(row["validated_run_settings"])
        except KeyError:  # a row read without the baseline subquery
            settings = None
        if row["validated_bindings_id"] is not None and isinstance(settings, dict):
            validated_parameters = settings.get("parameters")
            parameter_status = (
                "matches_validated"
                if same_parameters(selected_params, validated_parameters)
                else "differs_from_validated"
            )

        return StrategyVersion(
            id=str(row["id"]),
            strategy_name=row["strategy_name"],
            version_tag=row["version_tag"],
            model_versions=list(row["model_versions"]),
            status=row["status"],
            symbol=row["symbol"],
            timeframes=list(row["timeframes"]),
            data_source_requirements=dsr,
            adapter_class=row["adapter_class"],
            initial_cash=row["initial_cash"],
            risk_profile_id=(str(row["risk_profile_id"]) if row["risk_profile_id"] is not None else None),
            selected_params=selected_params,
            allocation=StrategyRegistry._json_col(row["allocation"]),
            expected_output_schema=StrategyRegistry._json_col(row["expected_output_schema"]),
            validated_bindings_id=(
                str(row["validated_bindings_id"]) if row["validated_bindings_id"] is not None else None
            ),
            metadata=StrategyRegistry._json_col(row["metadata"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
            params_revision=int(row["params_revision"]),
            validated_parameters=validated_parameters,
            parameter_status=parameter_status,
        )
