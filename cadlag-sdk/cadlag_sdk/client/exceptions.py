# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Cadlag SDK exception hierarchy.

All SDK-level errors inherit from :class:`CadlagError`, which carries the
HTTP ``status_code`` and raw ``response`` body for programmatic inspection.
:class:`ServerVersionWarning` is a warning, not an error, and never stops a call.
"""

from __future__ import annotations

from typing import Any


class CadlagError(Exception):
    """Base exception for all Cadlag SDK errors."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response: Any = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.response = response


class ConnectionError(CadlagError):
    """Raised when the SDK cannot connect to the platform."""


class TimeoutError(CadlagError):
    """Raised when a platform request exceeds the configured timeout."""


class ValidationError(CadlagError):
    """Raised when the platform returns HTTP 422 (unprocessable entity)."""


class ChainLimitExceededError(ValidationError):
    """Raised when the platform rejects a deployment chain-limit reservation."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response: Any = None,
        max_chains: int | None = None,
        requested: int | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, response=response)
        self.max_chains = max_chains
        self.requested = requested


class NotFoundError(CadlagError):
    """Raised when the platform returns HTTP 404."""


class ConflictError(CadlagError):
    """Raised when the platform returns HTTP 409 (conflict)."""


class BacktestFailedError(CadlagError):
    """Raised when a backtest job terminates with a non-success status."""


class PipelineFailedError(CadlagError):
    """Raised when a pipeline stage terminates with a non-success status."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response: Any = None,
        failed_stage: str | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, response=response)
        self.failed_stage = failed_stage


class ProFeatureRequiredError(CadlagError):
    """Raised when the platform returns HTTP 402 (Pro capability required)."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        response: Any = None,
        capability: str = "unknown",
        docs_url: str = "",
    ) -> None:
        super().__init__(message, status_code=status_code, response=response)
        self.capability = capability
        self.docs_url = docs_url


class ServerVersionWarning(UserWarning):
    """Given once per client when the server and the SDK have different major or minor versions."""
