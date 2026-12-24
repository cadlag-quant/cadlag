# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Application-level exceptions for Cadlag CE."""




from __future__ import annotations

import os

_PRO_DOCS_URL = os.environ.get("CADLAG_PRO_DOCS_URL", "/docs").rstrip("/")
_PRO_LICENSE_DOCS_URL = os.environ.get("CADLAG_PRO_LICENSE_DOCS_URL", _PRO_DOCS_URL)


class CadlagError(Exception):
    """Base exception for Cadlag CE application errors."""

    error_code = "CadlagError"


class ResourceNotFoundError(CadlagError):
    """Raised when a requested resource cannot be found."""

    error_code = "ResourceNotFound"


class ConflictError(CadlagError):
    """Raised when a request conflicts with existing state."""

    error_code = "Conflict"


class InvalidStateError(ConflictError):
    """Raised when an operation cannot run in the current state."""

    error_code = "InvalidState"


class InvalidRequestError(CadlagError):
    """Raised when a request is well-formed but cannot be served as sent; the handler returns HTTP 422."""

    error_code = "InvalidRequest"


class ProFeatureRequiredError(CadlagError):
    """Raised when a Pro capability is requested but not available.

    The application exception handler converts this to HTTP 402 Payment
    Required with a structured JSON body.
    """

    def __init__(
        self,
        capability: str,
        docs_url: str = _PRO_DOCS_URL,
    ) -> None:
        self.capability = capability
        self.docs_url = docs_url
        super().__init__(f"This feature requires Cadlag Pro (capability={capability!r}). See {docs_url}")





class BrokerError(Exception):
    """Base exception for all broker gateway failures."""


class BrokerCircuitOpenError(BrokerError):
    """Raised when circuit breaker is tripped and broker calls are rejected."""


class BrokerConnectionError(BrokerError):
    """Raised when broker connection or reconnection fails."""


class BrokerNotSupportedError(BrokerError):
    """Raised when calling an unsupported capability on a broker implementation."""

    def __init__(self, capability: str, broker_id: str) -> None:
        self.capability = capability
        self.broker_id = broker_id
        super().__init__(f"Broker {broker_id!r} does not support {capability!r}")


class FrameworkMismatchError(Exception):
    """Raised when a model runtime is asked to load an artifact for a different framework."""


class AdapterLoadError(Exception):
    """Raised when an adapter class cannot be resolved or loaded."""


class FeatureSourceRequiredError(Exception):
    """Raised when a rule-based sweep has no feature source available."""


class InvalidBindingError(Exception):
    """Raised when execution binding resolution fails."""


class SchemaIncompatibleError(InvalidBindingError):
    """Raised when resolved model, feature, or strategy schemas are incompatible."""


class BindingMismatchError(InvalidBindingError):
    """Raised when required execution binding IDs are missing or inconsistent."""

    def __init__(self, message: str, missing_ids: list[str] | None = None) -> None:
        self.missing_ids = missing_ids or []
        super().__init__(message)


class MissingFeatureConfigError(InvalidBindingError):
    """Raised when execution requires a feature configuration that cannot be resolved."""


class BacktestCapacityError(CadlagError):
    """Raised when the backtest capacity guard is exhausted."""

    def __init__(self, message: str, retry_after_seconds: int = 30) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)


class TrainingCapacityError(CadlagError):
    """Raised when no training capacity is available."""

    def __init__(self, message: str, retry_after_seconds: int) -> None:
        self.retry_after_seconds = retry_after_seconds
        super().__init__(message)


class SweepParentIdentityCollisionError(Exception):
    """Raised when a unique sweep parent identity cannot be allocated."""


class LicenseValidationError(CadlagError):
    """Raised when the current Pro license cannot be validated."""

    error_code = "LicenseValidation"

    def __init__(
        self,
        message: str,
        *,
        capability: str | None = None,
        docs_url: str = _PRO_LICENSE_DOCS_URL,
    ) -> None:
        self.capability = capability
        self.docs_url = docs_url
        super().__init__(message)


class LicenseEntitlementError(LicenseValidationError):
    """Raised when a valid Pro license lacks a required capability."""

    error_code = "LicenseEntitlement"

    def __init__(
        self,
        message: str,
        *,
        capability: str,
        docs_url: str = _PRO_LICENSE_DOCS_URL,
    ) -> None:
        super().__init__(message, capability=capability, docs_url=docs_url)
        self.capability = capability


class ChainLimitExceededError(CadlagError, ValueError):
    """Raised when requested active chains exceed the licensed global limit."""

    error_code = "ChainLimitExceeded"

    def __init__(self, *, max_chains: int, requested: int) -> None:
        self.max_chains = max_chains
        self.requested = requested
        super().__init__(
            f"Requested {requested} active chains exceeds licensed max_chains={max_chains}.",
        )
