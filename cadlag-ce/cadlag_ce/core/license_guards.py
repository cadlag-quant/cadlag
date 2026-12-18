# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""CE-owned license entitlement guard contracts."""



from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from datetime import datetime

from cadlag_ce.core.exceptions import LicenseEntitlementError


@dataclass(frozen=True)
class LicenseEntitlementSnapshot:
    """Current license entitlement state exposed to CE."""

    license_id: str
    licensed_capabilities: frozenset[str]
    max_chains: int | None
    expires_at: datetime
    is_dev_license: bool


@runtime_checkable
class LicenseEntitlementGuard(Protocol):
    """Validate current license entitlement for protected operations."""

    def require_capabilities(
        self,
        capability_keys: frozenset[str],
    ) -> LicenseEntitlementSnapshot:
        """Return an entitlement snapshot or raise on missing capabilities."""
        ...


class UnavailableLicenseEntitlementGuard:
    """Fallback guard used when no Pro license guard provider is registered."""

    def require_capabilities(
        self,
        capability_keys: frozenset[str],
    ) -> LicenseEntitlementSnapshot:
        capability = sorted(capability_keys)[0] if capability_keys else "cadlag_pro"
        raise LicenseEntitlementError(
            "Cadlag Pro license entitlement is unavailable.",
            capability=capability,
        )


__all__ = [
    "LicenseEntitlementGuard",
    "LicenseEntitlementSnapshot",
    "UnavailableLicenseEntitlementGuard",
]
