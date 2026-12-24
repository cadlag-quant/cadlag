# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Risk profile manager with versioned-update and advisory-lock concurrency."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import ValidationError

from cadlag_ce.core.domain import FillSimConfig
from cadlag_ce.core.exceptions import InvalidRequestError
from cadlag_ce.registry.strategy_registry import InvalidTransitionError

if TYPE_CHECKING:
    from datetime import datetime
    from uuid import UUID

    import asyncpg

    from cadlag_ce.registry.audit import AuditLog

logger = structlog.get_logger(__name__)


class _Unset:
    pass


_UNSET = _Unset()


@dataclass
class RiskProfile:
    name: str
    version: int = 1
    max_drawdown: float = 0.15
    max_position_count: int = 10
    max_exposure_symbol: float = 0.25
    sizing_method: str = "fixed_fractional"
    risk_per_trade: float = 0.02
    max_daily_loss: float | None = 0.05
    max_consec_losses: int | None = 5
    fill_sim_config: dict[str, Any] | None = None
    custom_rules: dict[str, Any] | None = None
    is_active: bool = True
    id: UUID | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None


@dataclass
class CreateRiskProfileRequest:
    name: str
    max_drawdown: float = 0.15
    max_position_count: int = 10
    max_exposure_symbol: float = 0.25
    sizing_method: str = "fixed_fractional"
    risk_per_trade: float = 0.02
    max_daily_loss: float | None = 0.05
    max_consec_losses: int | None = 5
    fill_sim_config: dict[str, Any] | None = None
    custom_rules: dict[str, Any] | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class UpdateRiskProfileRequest:
    max_drawdown: Any = field(default_factory=lambda: _UNSET)
    max_position_count: Any = field(default_factory=lambda: _UNSET)
    max_exposure_symbol: Any = field(default_factory=lambda: _UNSET)
    sizing_method: Any = field(default_factory=lambda: _UNSET)
    risk_per_trade: Any = field(default_factory=lambda: _UNSET)
    max_daily_loss: Any = field(default_factory=lambda: _UNSET)
    max_consec_losses: Any = field(default_factory=lambda: _UNSET)
    fill_sim_config: Any = field(default_factory=lambda: _UNSET)
    custom_rules: Any = field(default_factory=lambda: _UNSET)
    metadata: Any = field(default_factory=lambda: _UNSET)


class RiskPolicyManager:
    """Registry for risk profile CRUD with versioned-update concurrency."""

    def __init__(self, pool: asyncpg.Pool, audit: AuditLog) -> None:
        self.pool = pool
        self._audit = audit

    async def create(self, req: CreateRiskProfileRequest) -> RiskProfile:
        fill_sim_config = self._validate_fill_sim_config(req.fill_sim_config)

        async with self.pool.acquire() as conn, conn.transaction():
            await self._lock_profile_family(conn, req.name)

            existing = await conn.fetchrow(
                "SELECT 1 FROM risk_profiles WHERE name = $1 AND is_active = true LIMIT 1",
                req.name,
            )
            if existing is not None:
                raise ValueError(f"An active risk profile with name '{req.name}' already exists.")

            row = await conn.fetchrow(
                """INSERT INTO risk_profiles
                   (name, version, max_drawdown, max_position_count,
                    max_exposure_symbol, sizing_method, risk_per_trade,
                    max_daily_loss, max_consec_losses,
                    fill_sim_config, custom_rules, is_active)
                   VALUES ($1, 1, $2, $3, $4, $5, $6, $7, $8,
                           $9::jsonb, $10::jsonb, true)
                   RETURNING *""",
                req.name,
                req.max_drawdown,
                req.max_position_count,
                req.max_exposure_symbol,
                req.sizing_method,
                req.risk_per_trade,
                req.max_daily_loss,
                req.max_consec_losses,
                json.dumps(fill_sim_config) if fill_sim_config is not None else None,
                json.dumps(req.custom_rules) if req.custom_rules is not None else None,
            )

            profile = self._row_to_profile(row)

            await self._audit._insert_event(
                conn,
                entity_type="risk_profile",
                entity_id=str(profile.id),
                action="create",
                actor="system",
                old_value=None,
                new_value={
                    "name": profile.name,
                    "version": profile.version,
                    "is_active": True,
                },
                metadata=req.metadata,
            )

        return profile

    async def get(self, profile_id: str) -> RiskProfile:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM risk_profiles WHERE id = $1::uuid",
                profile_id,
            )
        if row is None:
            raise ValueError(f"Risk profile '{profile_id}' not found")
        return self._row_to_profile(row)

    async def get_active(self, name: str) -> RiskProfile:
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM risk_profiles WHERE name = $1 AND is_active = true",
                name,
            )
        if row is None:
            raise ValueError(f"No active risk profile found for family '{name}'.")
        return self._row_to_profile(row)

    async def list(self, active_only: bool = True) -> list[RiskProfile]:
        if active_only:
            query = "SELECT * FROM risk_profiles WHERE is_active = true ORDER BY created_at DESC"
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(query)
        else:
            query = "SELECT * FROM risk_profiles ORDER BY created_at DESC"
            async with self.pool.acquire() as conn:
                rows = await conn.fetch(query)
        return [self._row_to_profile(r) for r in rows]

    async def update(self, profile_id: str, req: UpdateRiskProfileRequest) -> RiskProfile:
        async with self.pool.acquire() as conn, conn.transaction():
            old = await conn.fetchrow(
                "SELECT * FROM risk_profiles WHERE id = $1::uuid FOR UPDATE",
                profile_id,
            )
            if old is None:
                raise ValueError(f"Risk profile '{profile_id}' not found")
            if not old["is_active"]:
                raise InvalidTransitionError(
                    f"Cannot update risk profile '{profile_id}': it is already inactive (superseded)."
                )

            await self._lock_profile_family(conn, old["name"])

            merged_fields = self._merge_update_fields(old, req)
            try:
                fill_sim_config = self._validate_fill_sim_config(merged_fields.get("fill_sim_config"))
            except ValidationError as exc:
                if req.fill_sim_config is not _UNSET:
                    raise
                raise InvalidRequestError(
                    f"risk profile '{profile_id}' holds an invalid fill_sim_config; name a valid one in the update: {exc}"
                ) from exc

            new_version = old["version"] + 1

            new_row = await conn.fetchrow(
                """INSERT INTO risk_profiles
                   (name, version, max_drawdown, max_position_count,
                    max_exposure_symbol, sizing_method, risk_per_trade,
                    max_daily_loss, max_consec_losses,
                    fill_sim_config, custom_rules, is_active)
                   VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9,
                           $10::jsonb, $11::jsonb, true)
                   RETURNING *""",
                old["name"],
                new_version,
                merged_fields["max_drawdown"],
                merged_fields["max_position_count"],
                merged_fields["max_exposure_symbol"],
                merged_fields["sizing_method"],
                merged_fields["risk_per_trade"],
                merged_fields["max_daily_loss"],
                merged_fields["max_consec_losses"],
                json.dumps(fill_sim_config) if fill_sim_config is not None else None,
                json.dumps(merged_fields.get("custom_rules"))
                if merged_fields.get("custom_rules") is not None
                else None,
            )

            await conn.execute(
                "UPDATE risk_profiles SET is_active = false, updated_at = now() WHERE id = $1::uuid",
                profile_id,
            )

            new_profile = self._row_to_profile(new_row)

            system_metadata: dict[str, Any] = {
                "superseded_id": str(profile_id),
                "from_version": old["version"],
                "to_version": new_version,
            }
            request_metadata = req.metadata if req.metadata is not _UNSET and req.metadata is not None else None
            merged_meta = self._audit_metadata(request_metadata, system_metadata)

            await self._audit._insert_event(
                conn,
                entity_type="risk_profile",
                entity_id=str(new_profile.id),
                action="version_update",
                actor="system",
                old_value={"version": old["version"], "is_active": True},
                new_value={"version": new_version, "is_active": True},
                metadata=merged_meta,
            )

        return new_profile

    @staticmethod
    def _row_to_profile(row: Any) -> RiskProfile:
        fill_sim_config = row["fill_sim_config"]
        if isinstance(fill_sim_config, str):
            fill_sim_config = json.loads(fill_sim_config)

        custom_rules = row["custom_rules"]
        if isinstance(custom_rules, str):
            custom_rules = json.loads(custom_rules)

        return RiskProfile(
            name=row["name"],
            version=row["version"],
            max_drawdown=row["max_drawdown"],
            max_position_count=row["max_position_count"],
            max_exposure_symbol=row["max_exposure_symbol"],
            sizing_method=row["sizing_method"],
            risk_per_trade=row["risk_per_trade"],
            max_daily_loss=row["max_daily_loss"],
            max_consec_losses=row["max_consec_losses"],
            fill_sim_config=fill_sim_config,
            custom_rules=custom_rules,
            is_active=row["is_active"],
            id=row["id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _validate_fill_sim_config(value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is None:
            return None
        model = FillSimConfig.model_validate(value)
        return model.model_dump(mode="json")

    @staticmethod
    def _audit_metadata(
        request_metadata: dict[str, Any] | None,
        system_metadata: dict[str, Any],
    ) -> dict[str, Any] | None:
        if request_metadata is None:
            return system_metadata if system_metadata else None
        merged = {**request_metadata, **system_metadata}
        return merged

    @staticmethod
    async def _lock_profile_family(conn: asyncpg.Connection, name: str) -> None:
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", name)

    @staticmethod
    def _merge_update_fields(
        old: Any,
        req: UpdateRiskProfileRequest,
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {
            "max_drawdown": old["max_drawdown"],
            "max_position_count": old["max_position_count"],
            "max_exposure_symbol": old["max_exposure_symbol"],
            "sizing_method": old["sizing_method"],
            "risk_per_trade": old["risk_per_trade"],
            "max_daily_loss": old["max_daily_loss"],
            "max_consec_losses": old["max_consec_losses"],
            "fill_sim_config": (
                json.loads(old["fill_sim_config"])
                if isinstance(old["fill_sim_config"], str)
                else old["fill_sim_config"]
            ),
            "custom_rules": (
                json.loads(old["custom_rules"]) if isinstance(old["custom_rules"], str) else old["custom_rules"]
            ),
        }

        field_map: list[tuple[str, Any]] = [
            ("max_drawdown", req.max_drawdown),
            ("max_position_count", req.max_position_count),
            ("max_exposure_symbol", req.max_exposure_symbol),
            ("sizing_method", req.sizing_method),
            ("risk_per_trade", req.risk_per_trade),
            ("max_daily_loss", req.max_daily_loss),
            ("max_consec_losses", req.max_consec_losses),
            ("fill_sim_config", req.fill_sim_config),
            ("custom_rules", req.custom_rules),
        ]
        for field_name, value in field_map:
            if value is not _UNSET:
                fields[field_name] = value

        return fields
