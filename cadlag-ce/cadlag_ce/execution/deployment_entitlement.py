# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Deployment entitlement and global active-chain limit enforcement."""



from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import structlog

from cadlag_ce.core.exceptions import ChainLimitExceededError, LicenseValidationError

if TYPE_CHECKING:
    import asyncpg

    from cadlag_ce.core.license_guards import LicenseEntitlementGuard, LicenseEntitlementSnapshot

logger = structlog.get_logger(__name__)

_MAX_CHAINS_LOCK_KEY = "cadlag:license:max_chains"


class ActiveChainCountRepository(Protocol):
    """Repository behavior needed for global active-chain counting."""

    async def active_chain_count(self, *, conn: asyncpg.Connection | None = None) -> int:
        """Return the active live-session count using the provided connection."""


class DeploymentEntitlementService:
    """Revalidate deployment entitlements and reserve global chain capacity."""

    def __init__(
        self,
        repository: ActiveChainCountRepository,
        license_guard: LicenseEntitlementGuard,
    ) -> None:
        self._repository = repository
        self._license_guard = license_guard

    def require_capabilities(
        self,
        capability_keys: frozenset[str],
    ) -> LicenseEntitlementSnapshot:
        """Validate the current license for the requested capabilities."""

        return self._license_guard.require_capabilities(capability_keys)

    async def reserve_chain_capacity(
        self,
        conn: asyncpg.Connection,
        requested_delta: int,
        capability_keys: frozenset[str],
    ) -> LicenseEntitlementSnapshot | None:
        """Reserve active-chain capacity inside the caller's transaction."""

        if requested_delta < 0:
            raise ValueError("requested_delta must be non-negative")

        try:
            snapshot = self.require_capabilities(capability_keys)
        except LicenseValidationError:
            if capability_keys:
                raise
            # Single-chain CE remains available without a valid Pro licence.
            snapshot = None
        await conn.execute("SELECT pg_advisory_xact_lock(hashtext($1))", _MAX_CHAINS_LOCK_KEY)
        active_count = await self._repository.active_chain_count(conn=conn)
        requested = active_count + requested_delta
        if snapshot is not None and snapshot.max_chains is not None and requested > snapshot.max_chains:
            raise ChainLimitExceededError(max_chains=snapshot.max_chains, requested=requested)
        return snapshot

    async def warn_if_currently_over_limit(
        self,
        conn: asyncpg.Connection,
        capability_keys: frozenset[str],
    ) -> None:
        """Log when active chains already exceed the refreshed license limit."""

        snapshot = self.require_capabilities(capability_keys)
        if snapshot.max_chains is None:
            return
        active_count = await self._repository.active_chain_count(conn=conn)
        if active_count > snapshot.max_chains:
            logger.warning(
                "deployment_chain_limit_currently_exceeded",
                active_count=active_count,
                max_chains=snapshot.max_chains,
            )


__all__ = ["DeploymentEntitlementService"]
