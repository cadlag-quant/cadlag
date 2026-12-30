# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""CE sequential parameter sweep optimizer."""

from __future__ import annotations

import hashlib
import itertools
import json
from dataclasses import dataclass
from datetime import datetime  # noqa: TC003
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from cadlag_ce.core.domain import require_intents_fit_bar, stamp_execution_lineage
from cadlag_ce.core.exceptions import InvalidRequestError
from cadlag_ce.core.protocols import AdapterContext
from cadlag_ce.execution.fill_simulator import resolve_fill_simulator
from cadlag_ce.execution.order_router import OrderRouter
from cadlag_ce.execution.portfolio_book import PortfolioBook
from cadlag_ce.execution.risk_engine import RiskEngine
from cadlag_ce.execution.simplified_portfolio import SimplifiedPortfolio
from cadlag_ce.execution.strategy_adapter import check_strategy_parameters
from cadlag_ce.execution.strategy_config import adapter_strategy_config, resolve_strategy_config

if TYPE_CHECKING:
    from collections.abc import Iterator

    from cadlag_ce.core.domain import (
        EquityCurvePoint,
        FillRecord,
        OHLCVBar,
        OrderRecord,
        PredictionOutput,
        ResolvedBindings,
    )
    from cadlag_ce.core.protocols import StrategyAdapter

__all__ = [
    "BasicSequentialOptimizer",
    "SweepComboResult",
]


@dataclass
class SweepComboResult:
    """Raw optimizer output for one parameter combination."""

    combo_id: str
    params: dict[str, Any]
    metrics: dict[str, Any]
    optimizer_target: str
    audit: dict[str, Any] | None = None
    orders: list[OrderRecord] | None = None
    fills: list[FillRecord] | None = None
    equity_curve: list[EquityCurvePoint] | None = None


def _build_sweep_audit(portfolio: PortfolioBook | SimplifiedPortfolio) -> dict[str, Any]:
    """Build optimizer-local audit metadata from existing portfolio outputs.

    PortfolioBook does NOT have get_positions(), get_aggregate_exposure(),
    get_pnl_by_bucket().  We build audit from available public API.
    """
    snap = portfolio.snapshot(consume_intent_buffer=False)
    metrics = portfolio.compute_metrics()
    return {
        "positions": [
            {"symbol": p.symbol, "quantity": p.quantity, "unrealized_pnl": p.unrealized_pnl} for p in snap.positions
        ],
        "equity": snap.equity,
        "total_pnl": metrics.get("total_pnl", 0.0),
    }


def _sweep_result_artifacts(
    portfolio: PortfolioBook | SimplifiedPortfolio,
    result_start: datetime,
    result_end: datetime,
) -> tuple[list[OrderRecord] | None, list[FillRecord] | None, list[EquityCurvePoint] | None]:
    """Extract raw result artifacts from the selected portfolio stack."""
    orders = getattr(portfolio, "audit_orders", None)
    fills = getattr(portfolio, "audit_fills", None)
    equity_curve = portfolio.result_equity_curve(result_start, result_end)
    return (
        list(orders) if orders is not None else None,
        list(fills) if fills is not None else None,
        equity_curve if equity_curve else None,
    )


def _stable_combo_id(params: dict[str, Any]) -> str:
    """Deterministic combo_id stable across key-order permutations.

    Uses SHA-256 of sorted param JSON for collision resistance and
    deterministic ordering.
    """
    canonical = json.dumps(params, sort_keys=True, default=str)
    digest = hashlib.sha256(canonical.encode()).hexdigest()[:16]
    return f"combo-{digest}"


def _prepare_search_grid(search_space: dict[str, list[Any]]) -> tuple[list[str], Iterator[tuple[Any, ...]]]:
    """Validate a resolved search space and build its Cartesian product grid."""
    if not search_space:
        raise ValueError("Sweep preparation requires a non-empty search_space")

    for key, values in search_space.items():
        if not values:
            raise ValueError(f"Parameter '{key}' has an empty value list; each parameter must have at least one value")

    param_names = list(search_space.keys())
    grid = itertools.product(*search_space.values())
    return param_names, grid


def check_sweep_parameters(adapter_class: type, search_space: dict[str, list[Any]]) -> None:
    """Reject a refused combination before the engine reads bars for the sweep."""
    names, grid = _prepare_search_grid(search_space)
    for combination in grid:
        params = dict(zip(names, combination, strict=True))
        try:
            check_strategy_parameters(adapter_class, params)
        except InvalidRequestError as exc:
            raise InvalidRequestError(f"Sweep {_stable_combo_id(params)} {params!r}: {exc}") from exc


class BasicSequentialOptimizer:
    """CE sequential parameter sweep optimizer.

    Predictions are FIXED (resolved once by SimulationEngine._run_sweep());
    this optimizer sweeps strategy params only.  Each combo runs a per-bar
    loop with the portfolio stack selected by use_platform_portfolio.
    """

    def __init__(self, adapter_class: type[Any], **kwargs: Any) -> None:
        self._adapter_class = adapter_class

        self._predictions: dict[datetime, PredictionOutput] | None = None
        self._bars: list[OHLCVBar] = []
        self._grid: list[tuple[Any, ...]] = []
        self._param_names: list[str] = []
        self._bindings: ResolvedBindings | None = None
        self._use_platform_portfolio: bool = False
        self._initial_cash: float = 100_000.0
        self._result_start: datetime | None = None
        self._result_end: datetime | None = None
        self._feature_store: Any = None
        self._feature_config: dict[str, Any] | None = None
        self._precomputed_features: dict[Any, Any] = {}

    def prepare_sweep(
        self,
        predictions: dict[datetime, PredictionOutput] | None,
        ohlcv_bars: Any,
        search_space: dict[str, list[Any]],
        bindings: ResolvedBindings,
        use_platform_portfolio: bool = False,
        initial_cash: float = 100_000.0,
        result_start: datetime | None = None,
        result_end: datetime | None = None,
        feature_store: Any = None,
        feature_config: dict[str, Any] | None = None,
        precomputed_features: dict[Any, Any] | None = None,
    ) -> None:
        """Validate inputs and build the Cartesian product grid."""
        # Validate result window
        if result_start is None or result_end is None:
            raise ValueError("Sweep preparation requires result_start/result_end for artifact export")

        param_names, grid = _prepare_search_grid(search_space)

        # Rule-based sweep requires a feature source
        if predictions is None and not (
            (precomputed_features and len(precomputed_features) > 0)
            or (feature_store is not None and feature_config is not None)
        ):
            from cadlag_ce.core.exceptions import FeatureSourceRequiredError

            raise FeatureSourceRequiredError(
                "Rule-based sweep requires FeatureStore + feature_config or precomputed_features"
            )

        self._predictions = predictions  # None for rule-based
        self._bars = list(ohlcv_bars)
        self._param_names = param_names
        self._grid = list(grid)
        self._bindings = bindings
        self._use_platform_portfolio = use_platform_portfolio
        self._initial_cash = initial_cash
        self._result_start = result_start
        self._result_end = result_end
        self._feature_store = feature_store
        self._feature_config = feature_config
        self._precomputed_features = precomputed_features if precomputed_features is not None else {}

    def run(self, sort_by: str = "sharpe_ratio") -> list[SweepComboResult]:
        """Execute all parameter combinations sequentially and return sorted results."""
        if self._bindings is None or self._result_start is None or self._result_end is None:
            raise ValueError("prepare_sweep() must be called before run()")

        results: list[SweepComboResult] = []

        for combo in self._grid:
            params = dict(zip(self._param_names, combo, strict=True))
            result = self._run_single_combo(params, sort_by)
            results.append(result)

        return sorted(results, key=lambda r: float(r.metrics.get(sort_by, 0.0)), reverse=True)

    def _run_single_combo(self, params: dict[str, Any], sort_by: str) -> SweepComboResult:
        """Run one parameter combination."""
        from cadlag_ce.core.parameter_timeline import create_parameter_timeline
        from cadlag_ce.execution.rule_engine import create_rule_engine
        from cadlag_ce.execution.simulation_engine import SimulationEngine

        assert self._bindings is not None
        assert self._result_start is not None
        assert self._result_end is not None
        bindings = self._bindings

        # ── Portfolio stack per combo ──
        if self._use_platform_portfolio:
            portfolio: PortfolioBook | SimplifiedPortfolio = PortfolioBook(
                session_id=f"sweep-{uuid4()}",
                initial_cash=self._initial_cash,
            )
            risk_engine = RiskEngine(bindings.risk_profile, initial_equity=self._initial_cash)
            fill_sim = resolve_fill_simulator(bindings.fill_sim_config)
        else:
            portfolio = SimplifiedPortfolio(initial_cash=self._initial_cash)
            risk_engine = None
            fill_sim = None

        order_router = OrderRouter(portfolio=portfolio, risk_engine=risk_engine, fill_simulator=fill_sim)

        # ── Adapter setup ──
        adapter: StrategyAdapter = self._adapter_class()

        timeline = create_parameter_timeline(params)
        adapter.on_init(
            AdapterContext(
                symbol=bindings.strategy_version.symbol,
                timeframes=SimulationEngine._timeframes_to_intervals(bindings.strategy_version.timeframes),
                parameter_timeline=timeline,
                strategy_config=adapter_strategy_config(bindings.strategy_version, bindings.feature_config),
            )
        )

        # ── Rule-based setup if no ML predictions ──
        rule_engine = None
        history_buffer: list[OHLCVBar] = []
        if self._predictions is None:
            rule_engine = create_rule_engine()
            rule_engine.load(resolve_strategy_config(bindings.strategy_version, bindings.feature_config))

        # ── Per-bar loop ──
        for bar in self._bars:
            order_router.fill_pending(bar)
            portfolio.update_price(bar.symbol, bar.close)
            snap = portfolio.snapshot()
            intents: list[Any] = []

            if self._predictions is not None:
                pred = self._predictions.get(bar.timestamp)
                if pred is not None:
                    intents = adapter.on_prediction(pred, bar, snap.positions, snap)
                else:
                    intents = adapter.on_bar_without_prediction(bar, snap.positions, snap)
            else:
                features = self._precomputed_features.get(bar.timestamp)
                if features is None and self._feature_store is not None and self._feature_config is not None:
                    # compute_for_bar takes the bars before the current one;
                    # appending bar first would duplicate its timestamp.
                    features = self._feature_store.compute_for_bar(bar, history_buffer, self._feature_config)
                history_buffer.append(bar)
                if not features:
                    # Warmup window not yet satisfied (history_buffer shorter than
                    # the longest feature lookback); skip signal generation for
                    # this bar and let the strategy emit a "no signal" intent.
                    intents = adapter.on_bar_without_prediction(bar, snap.positions, snap)
                else:
                    assert rule_engine is not None
                    signal = rule_engine.evaluate(features, bar)
                    intents = adapter.on_rule_signal(signal, bar, snap.positions, snap)


            intents = require_intents_fit_bar(intents, bar)


            in_window = bar.timestamp >= self._result_start
            if not in_window:
                intents = []
            stamped = [
                stamp_execution_lineage(intent, strategy_version=str(bindings.strategy_version.id))
                for intent in intents
            ]
            order_router.process_intents(stamped, bar, snap)
            if in_window:
                portfolio.record_bar(bar)

        order_router.expire_pending()
        metrics = portfolio.compute_metrics()
        audit = _build_sweep_audit(portfolio) if self._use_platform_portfolio else None
        orders, fills, equity_curve = _sweep_result_artifacts(portfolio, self._result_start, self._result_end)

        return SweepComboResult(
            combo_id=_stable_combo_id(params),
            params=params,
            metrics=metrics,
            optimizer_target=sort_by,
            audit=audit,
            orders=orders,
            fills=fills,
            equity_curve=equity_curve,
        )
