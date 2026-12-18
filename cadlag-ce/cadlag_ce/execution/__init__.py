# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Cadlag CE execution components."""

from cadlag_ce.execution.backtest_result_repository import BacktestResultRepository
from cadlag_ce.execution.fill_simulator import FillSimulator, resolve_fill_simulator
from cadlag_ce.execution.model_runtime import (
    PyTorchModelRuntime,
    TensorFlowModelRuntime,
    create_model_runtime,
)
from cadlag_ce.execution.optimizer import (
    BasicSequentialOptimizer,
    SweepComboResult,
)
from cadlag_ce.execution.order_router import OrderRouter
from cadlag_ce.execution.portfolio_book import PortfolioBook
from cadlag_ce.execution.prediction_cache import (
    MissingFeatureConfigError,
    PredictionCacheService,
)
from cadlag_ce.execution.risk_engine import (
    MaxDrawdownRule,
    MaxPositionCountRule,
    MaxSymbolExposureRule,
    RiskEngine,
    RiskPerTradeRule,
    resolve_custom_rule,
)
from cadlag_ce.execution.router import ExecutionRouter
from cadlag_ce.execution.rule_engine import (
    SUPPORTED_INDICATORS,
    IndicatorRuleEngine,
    create_rule_engine,
)
from cadlag_ce.execution.simplified_portfolio import SimplifiedPortfolio
from cadlag_ce.execution.simulation_engine import SimulationEngine
from cadlag_ce.execution.strategy_adapter import (
    RuleBasedAdapter,
    ThresholdStrategyAdapter,
    resolve_adapter_class,
)

__all__ = [
    "SUPPORTED_INDICATORS",
    "BacktestResultRepository",
    "BasicSequentialOptimizer",
    "ExecutionRouter",
    "FillSimulator",
    "IndicatorRuleEngine",
    "MaxDrawdownRule",
    "MaxPositionCountRule",
    "MaxSymbolExposureRule",
    "MissingFeatureConfigError",
    "OrderRouter",
    "PortfolioBook",
    "PredictionCacheService",
    "PyTorchModelRuntime",
    "RiskEngine",
    "RiskPerTradeRule",
    "RuleBasedAdapter",
    "SimplifiedPortfolio",
    "SimulationEngine",
    "SweepComboResult",
    "TensorFlowModelRuntime",
    "ThresholdStrategyAdapter",
    "create_model_runtime",
    "create_rule_engine",
    "resolve_adapter_class",
    "resolve_custom_rule",
    "resolve_fill_simulator",
]
