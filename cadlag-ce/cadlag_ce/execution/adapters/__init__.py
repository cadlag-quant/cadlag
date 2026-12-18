# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Cadlag CE execution adapters package."""

from cadlag_ce.execution.adapters.base import OrderAdapter, OrderResult

try:
    from cadlag_ce.execution.adapters.backtrader_adapter import PlatformBacktraderStrategy
except ImportError:  # pragma: no cover - backtrader optional
    PlatformBacktraderStrategy = None  # type: ignore[assignment,misc]

__all__ = [
    "OrderAdapter",
    "OrderResult",
    "PlatformBacktraderStrategy",
]
