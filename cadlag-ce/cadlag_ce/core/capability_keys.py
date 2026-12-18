# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Public capability-key registry for Cadlag CE and Pro contracts."""



from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

_CAPABILITY_KEYS: Final[dict[str, str]] = {
    "simulation": "Simulation backtest",
    "research": "Research backtest",
    "sweep": "Sequential parameter sweep",
    "backtrader": "Backtrader reference backtest",
    "live_single": "Single-chain live deployment",
    "paper_trading": "Single-chain paper trading",
    "live_multi_chain": "Multi-chain live deployment",
    "paper_trading_multi": "Multi-chain paper trading",
    "composite_runtime": "Composite model runtime",
    "ensemble_strategy": "Ensemble strategy aggregation",
    "advanced_risk": "Advanced risk controls",
    "realtime_market_data": "Real-time market data",
    "pub_sub_market_data": "Pub/sub market data fan-out",
    "multi_source_subscription": "Multi-source market data fan-in",
    "tick_source": "Tick-level market data source",
    "quote_source": "Quote-depth market data source",
    "event_source": "Event/news market data source",
    "live_real_time_metrics": "Real-time live metrics stream",
    "parameter_sweep": "Pro parameter sweep streaming",
    "audit_streaming": "Audit event streaming",
    "pro_models": "Pro model provider content",
    "pro_strategies": "Pro strategy provider content",
    "three_tier_gate": "Three-tier promotion gate",
}

CAPABILITY_KEYS: Final[Mapping[str, str]] = MappingProxyType(_CAPABILITY_KEYS)


def is_known_capability(key: str) -> bool:
    """Return true when *key* is a published Cadlag capability contract."""

    return key in CAPABILITY_KEYS


__all__ = ["CAPABILITY_KEYS", "is_known_capability"]
