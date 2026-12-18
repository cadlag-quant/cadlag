# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Registry facade — central access point for all registry modules."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import asyncpg
import structlog

from cadlag_ce.registry.audit import AuditLog
from cadlag_ce.registry.config_service import ConfigService
from cadlag_ce.registry.experiment_tracker import ExperimentTracker
from cadlag_ce.registry.feature_registry import FeatureRegistry
from cadlag_ce.registry.label_registry import LabelRegistry
from cadlag_ce.registry.model_registry import ModelRegistry
from cadlag_ce.registry.risk_policy import RiskPolicyManager
from cadlag_ce.registry.strategy_registry import StrategyRegistry
from cadlag_ce.registry.validation_registry import ValidationRegistry

if TYPE_CHECKING:
    from cadlag_ce.registry.dataset_registry import DatasetRegistry

logger = structlog.get_logger(__name__)


@dataclass
class Registry:
    """Central access point for all registry modules.

    Created once during FastAPI lifespan, injected via dependency.
    """

    pool: asyncpg.Pool
    strategy: StrategyRegistry
    audit: AuditLog
    model: ModelRegistry | None = field(default=None, repr=False)
    dataset: DatasetRegistry | None = field(default=None, repr=False)
    feature: FeatureRegistry | None = field(default=None, repr=False)
    validation: ValidationRegistry | None = field(default=None, repr=False)
    experiment: ExperimentTracker | None = field(default=None, repr=False)
    config: ConfigService | None = field(default=None, repr=False)
    risk: RiskPolicyManager | None = field(default=None, repr=False)
    label: LabelRegistry | None = field(default=None, repr=False)
    owns_pool: bool = field(default=True, repr=False)

    @classmethod
    async def create(
        cls,
        database_url: str,
        *,
        data_service: Any | None = None,
        extension_registry: Any | None = None,
    ) -> Registry:
        pool = await asyncpg.create_pool(database_url, min_size=5, max_size=20)
        return cls.create_from_pool(
            pool,
            data_service=data_service,
            extension_registry=extension_registry,
            owns_pool=True,
        )

    @classmethod
    def create_from_pool(
        cls,
        pool: asyncpg.Pool,
        *,
        data_service: Any | None = None,
        extension_registry: Any | None = None,
        owns_pool: bool = False,
    ) -> Registry:
        audit = AuditLog(pool)
        validation = ValidationRegistry(pool, audit, extension_registry=extension_registry)
        strategy = StrategyRegistry(pool, audit, promotion_status=validation.get_promotion_status)
        model = ModelRegistry(pool, audit)
        feature = FeatureRegistry(pool, audit)
        experiment = ExperimentTracker(pool, audit)
        risk = RiskPolicyManager(pool, audit)
        config = ConfigService(pool)
        label = LabelRegistry(pool, audit, label_store=getattr(data_service, "label_store", None))
        dataset: DatasetRegistry | None = None
        if data_service is not None:
            from cadlag_ce.registry.dataset_registry import (
                DatasetRegistry as DatasetRegistryImpl,
            )

            dataset = DatasetRegistryImpl(pool, audit, data_service=data_service)
        return cls(
            pool=pool,
            strategy=strategy,
            audit=audit,
            model=model,
            dataset=dataset,
            feature=feature,
            validation=validation,
            experiment=experiment,
            risk=risk,
            config=config,
            label=label,
            owns_pool=owns_pool,
        )

    def attach_data_service(self, data_service: Any) -> None:
        """Attach DataService-backed dataset and label access after shared-pool construction."""
        from cadlag_ce.registry.dataset_registry import DatasetRegistry as DatasetRegistryImpl

        self.dataset = DatasetRegistryImpl(self.pool, self.audit, data_service=data_service)
        self.label = LabelRegistry(self.pool, self.audit, label_store=data_service.label_store)

    async def close(self) -> None:
        if self.owns_pool:
            await self.pool.close()
