# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Centralized backtest engine for core execution modes."""

from __future__ import annotations

import contextlib
import sys
import time
import traceback
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from uuid import UUID, uuid4

import structlog

from cadlag_ce.core import user_code
from cadlag_ce.core.domain import (
    BacktestResult,
    EquityCurvePoint,
    ExecutionConfig,
    FillRecord,
    OHLCVBar,
    OrderIntent,
    OrderRecord,
    PredictionOutput,
    ResolvedBindings,
    Trade,
    require_intents_fit_bar,
    stamp_execution_lineage,
)
from cadlag_ce.core.exceptions import InvalidBindingError, ProFeatureRequiredError
from cadlag_ce.core.protocols import AdapterContext
from cadlag_ce.core.snapshot_validation import validate_snapshot_bars, validate_snapshot_coverage
from cadlag_ce.execution.dataset_bars import to_utc_datetime, warmup_bar_count
from cadlag_ce.execution.fill_simulator import FillSimulator, resolve_fill_simulator
from cadlag_ce.execution.model_runtime import create_model_runtime
from cadlag_ce.execution.optimizer import check_sweep_parameters
from cadlag_ce.execution.order_router import OrderRouter
from cadlag_ce.execution.portfolio_book import PortfolioBook
from cadlag_ce.execution.prediction_cache import MissingFeatureConfigError, PredictionCacheService
from cadlag_ce.execution.risk_engine import RiskEngine
from cadlag_ce.execution.rule_engine import create_rule_engine
from cadlag_ce.execution.simplified_portfolio import SimplifiedPortfolio
from cadlag_ce.execution.strategy_adapter import check_strategy_parameters, resolve_adapter_class
from cadlag_ce.execution.strategy_config import adapter_strategy_config, resolve_strategy_config
from cadlag_ce.execution.trading_statistics import compute_trading_statistics
from cadlag_ce.pipeline.input_shaper import SlidingWindowShaper
from cadlag_ce.pipeline.types import PipelineError

try:
    from cadlag_ce.execution.adapters.backtrader_adapter import PlatformBacktraderStrategy
except ImportError:  # pragma: no cover - backtrader optional
    PlatformBacktraderStrategy = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Mapping

    from cadlag_ce.core.protocols import InputShaper, ModelRuntime, RuleEngine, StrategyAdapter
    from cadlag_ce.registry.model_registry import ModelArtifact

__all__ = ["SimulationEngine"]

log = structlog.get_logger("execution")


_MAX_LOOKBACK_ROUNDS = 64

_PortfolioStack = tuple[PortfolioBook | SimplifiedPortfolio, RiskEngine | None, FillSimulator | None]


@contextlib.contextmanager
def model_environment(model: ModelArtifact | None, spec: dict[str, str] | None) -> Iterator[InputShaper]:
    """Rebuild a shaper and expose the bound trainer module only if a model load imports it."""
    from cadlag_ce.pipeline.stages.trainer_execution import _build_shaper

    if model is None:
        yield SlidingWindowShaper()
        return
    config = model.config_json
    extras = config.get("extras") or {}
    training = extras.get("training_config")
    recorded = training.get("model_config") if isinstance(training, dict) else None
    try:
        shaper = _build_shaper(spec, config if recorded is None else recorded)
    except PipelineError as exc:
        message, separator, detail = str(exc).partition(": ")
        neutral = message.removesuffix(" in the training process")
        if neutral == message:
            raise
        raise PipelineError(neutral + separator + detail) from exc.__cause__
    mapping = extras.get("trainer_file")
    module = mapping.get("module") if isinstance(mapping, dict) else None
    path = mapping.get("path") if isinstance(mapping, dict) else None
    prefix = "cadlag_dynamic_trainer_"
    with contextlib.ExitStack() as stack:
        if (
            isinstance(module, str)
            and module.startswith(prefix)
            and module.isidentifier()
            and isinstance(path, str)
            and Path(path).is_absolute()
        ):
            stack.enter_context(user_code.file_module_importable(module, path))
        else:
            module = None
        try:
            yield shaper
        except Exception as exc:
            # A failure inside a successfully loaded network keeps its original error.
            if isinstance(exc, ModuleNotFoundError) and exc.name and exc.name.startswith(prefix):
                module = exc.name
            elif not module or not (
                (isinstance(exc, AttributeError) and module in str(exc))
                or (
                    module not in sys.modules
                    and (
                        getattr(exc, "filename", None) == path
                        or any(frame.filename == path for frame in traceback.extract_tb(exc.__traceback__))
                    )
                )
            ):
                raise
            raise InvalidBindingError(f"Model {model.id} cannot load module {module}: {exc}") from exc


class SimulationEngine:
    """Centralized backtest engine for simulation, research, and sweep modes."""

    def __init__(
        self,
        registry: Any,
        data_service: Any,
        optimizer_class: type[Any] | None = None,
        input_shaper: InputShaper | None = None,
    ) -> None:
        self.registry = registry
        self.data_service = data_service
        self._optimizer_class = optimizer_class
        self._input_shaper: InputShaper = SlidingWindowShaper() if input_shaper is None else input_shaper
        self.sweep_grid: dict[str, list[Any]] | None = None
        self._prediction_cache = PredictionCacheService(data_service, self._input_shaper)

    def run(
        self,
        request: ExecutionConfig,
        bindings: ResolvedBindings,
    ) -> BacktestResult | list[BacktestResult]:
        """Dispatch an execution request to the selected core mode.

        Every result records the wall-clock seconds of the whole dispatch (data fetch and
        model load included; binding resolution and persistence excluded). Each combo of a
        sweep carries the whole sweep's time, as the optimizer does not time combos.
        """
        request = self._check_parameters(request, bindings)
        started = time.perf_counter()
        outcome = self._dispatch(request, bindings)
        elapsed = time.perf_counter() - started
        for result in outcome if isinstance(outcome, list) else [outcome]:
            result.duration_seconds = elapsed
        return outcome

    @staticmethod
    def _check_parameters(request: ExecutionConfig, bindings: ResolvedBindings) -> ExecutionConfig:
        """Check stored values and any sweep overrides before the timer starts."""
        strategy = bindings.strategy_version
        adapter_class = resolve_adapter_class(strategy.adapter_class)
        check_strategy_parameters(adapter_class, strategy.selected_params)
        if request.mode != "sweep":
            return request
        if not request.parameter_search_space:
            fallback = cast("StrategyAdapter", adapter_class()).get_optimizable_params()
            if not fallback:
                raise ValueError(
                    "Sweep mode requires parameter_search_space or a non-empty StrategyAdapter.get_optimizable_params() fallback"
                )
            request = request.model_copy(update={"parameter_search_space": fallback})
        assert request.parameter_search_space is not None
        check_sweep_parameters(adapter_class, request.parameter_search_space)
        return request

    @staticmethod
    def _drop_before_window(intents: list[OrderIntent], bar: OHLCVBar, window_start: datetime) -> list[OrderIntent]:
        """Return no intents for a bar before the window: its hooks ran, but its orders are not routed."""
        return [] if to_utc_datetime(bar.timestamp) < window_start else intents

    def _dispatch(
        self,
        request: ExecutionConfig,
        bindings: ResolvedBindings,
    ) -> BacktestResult | list[BacktestResult]:
        """Select the core mode for an execution request."""
        if request.mode == "simulation":
            return self._run_simulation(request, bindings)
        if request.mode == "research":
            return self._run_research(request, bindings)
        if request.mode == "sweep":
            return self._run_sweep(request, bindings)
        if request.mode == "backtrader":
            return self._run_backtrader(request, bindings)
        raise ValueError(
            f"Unknown execution mode '{request.mode}'. Valid modes: ['backtrader', 'research', 'simulation', 'sweep']"
        )

    def _run_simulation(self, request: ExecutionConfig, bindings: ResolvedBindings) -> BacktestResult:
        """Run the per-bar inference or rule-evaluation path."""
        snapshot_bars, snapshot_features = self._snapshot_inputs(bindings)
        if snapshot_bars is None:
            bars = self._acquire_bars(request, bindings, with_warmup=True)
        else:
            if snapshot_features is None:
                # Bars-only replay of the bound dataset file: features are computed per bar below.
                validate_snapshot_bars(snapshot_bars, bindings.feature_lookback)
            else:
                validate_snapshot_coverage(snapshot_bars, snapshot_features, bindings.feature_lookback)
            bars = snapshot_bars

        single_model: ModelArtifact | None = self._select_single_model(bindings) if request.use_ml else None
        runtime: ModelRuntime | None = None
        model_config: dict[str, Any] | None = None
        if single_model is not None:
            runtime = create_model_runtime(single_model.framework)
            runtime.load(single_model)
            feature_schema = self._feature_schema(bindings)
            if feature_schema is not None:
                validation = runtime.validate_schema(feature_schema)
                if not validation.compatible:
                    raise ValueError(f"Feature schema incompatible: missing={validation.missing_features}")
            model_config = self._model_config(single_model)

        portfolio, risk_engine, fill_sim = self._build_portfolio_stack(request, bindings)
        order_router = self._build_order_router(portfolio, risk_engine, fill_sim)
        adapter = self._create_adapter(bindings)
        adapter.on_init(self._adapter_context(request, bindings))

        rule_engine: RuleEngine | None = None
        rule_feature_config: dict[str, Any] | None = None
        if not request.use_ml:
            rule_feature_config = bindings.feature_config
            if rule_feature_config is None:
                raise MissingFeatureConfigError(
                    "Rule-based execution requires ResolvedBindings.feature_config resolved from feature_set_version_id"
                )
            rule_engine = create_rule_engine()
            rule_engine.load(resolve_strategy_config(bindings.strategy_version, bindings.feature_config))

        history_buffer: list[OHLCVBar] = []
        feature_buffer: list[dict[str, Any]] = []
        window_start = to_utc_datetime(self._request_dates(request)[0])

        for bar in bars:
            order_router.fill_pending(bar)
            portfolio.update_price(bar.symbol, bar.close)
            snap = portfolio.snapshot()

            if request.use_ml:
                assert single_model is not None
                assert runtime is not None
                assert model_config is not None
                if snapshot_features is None:
                    # compute_for_bar takes the bars before the current one;
                    # appending bar first would duplicate its timestamp.
                    bar_features = self.data_service.feature_store.compute_for_bar(
                        bar, history_buffer, bindings.feature_config
                    )
                else:
                    bar_features = snapshot_features.get(bar.timestamp)
                if bar_features:
                    feature_buffer.append(dict(bar_features))
                history_buffer.append(bar)
                window_size = max(int(model_config.get("window_size", 1)), 1)
                if not bar_features or len(feature_buffer) < window_size:
                    intents = adapter.on_bar_without_prediction(bar, snap.positions, snap)
                else:
                    shaped_features = self._input_shaper.shape_inference_input(feature_buffer, model_config)
                    prediction = self._stamp_prediction_lineage(
                        runtime.predict(shaped_features), single_model, bar.timestamp
                    )
                    intents = adapter.on_prediction(prediction, bar, snap.positions, snap)
            else:
                assert rule_engine is not None
                assert rule_feature_config is not None
                if snapshot_features is None:
                    rule_features = self.data_service.feature_store.compute_for_bar(
                        bar, history_buffer, rule_feature_config
                    )
                else:
                    rule_features = snapshot_features.get(bar.timestamp)

                history_buffer.append(bar)
                if not rule_features:
                    # Warmup window not yet satisfied (history_buffer is shorter
                    # than the longest feature lookback); skip signal evaluation
                    # for this bar.
                    intents = adapter.on_bar_without_prediction(bar, snap.positions, snap)
                else:
                    signal = rule_engine.evaluate(cast("Mapping[str, float]", rule_features), bar)
                    intents = adapter.on_rule_signal(signal, bar, snap.positions, snap)


            intents = require_intents_fit_bar(intents, bar)

            intents = self._drop_before_window(intents, bar, window_start)
            stamped = [self._stamp_intent_lineage(intent, bindings) for intent in intents]
            order_router.process_intents(stamped, bar, snap)
            portfolio.record_bar(bar)

        order_router.expire_pending()
        return self._compute_result(portfolio, request, bindings)

    def _run_research(self, request: ExecutionConfig, bindings: ResolvedBindings) -> BacktestResult:
        """Run the batch-cached prediction or rule-evaluation research path."""
        assert bindings.snapshot_bars is None and bindings.snapshot_features is None, (
            "snapshot replay is only supported for simulation mode"
        )
        start, end = self._request_dates(request)

        bars = self._acquire_bars(request, bindings, with_warmup=not request.use_ml)

        predictions: dict[datetime, PredictionOutput] | None = None
        if request.use_ml:
            predictions = self._prediction_cache.resolve_predictions(
                model_version=self._select_single_model(bindings),
                start=start,
                end=end,
                dataset_version_id=self._optional_uuid_str(bindings.ids.dataset_version_id),
                feature_set_version_id=self._optional_uuid_str(bindings.ids.feature_set_version_id),
                feature_config=bindings.feature_config,
                feature_lookback=bindings.feature_lookback,
                symbol=request.symbol,
                interval=request.interval,
                feature_storage_uri=self._feature_storage_uri(bindings),
            )

        portfolio, risk_engine, fill_sim = self._build_portfolio_stack(request, bindings)
        order_router = self._build_order_router(portfolio, risk_engine, fill_sim)
        adapter = self._create_adapter(bindings)
        adapter.on_init(self._adapter_context(request, bindings))

        rule_engine: RuleEngine | None = None
        rule_feature_config: dict[str, Any] | None = None
        history_buffer: list[OHLCVBar] = []
        if not request.use_ml:
            rule_feature_config = bindings.feature_config
            if rule_feature_config is None:
                raise MissingFeatureConfigError(
                    "Rule-based execution requires ResolvedBindings.feature_config resolved from feature_set_version_id"
                )
            rule_engine = create_rule_engine()
            rule_engine.load(resolve_strategy_config(bindings.strategy_version, bindings.feature_config))

        window_start = to_utc_datetime(start)

        for bar in bars:
            order_router.fill_pending(bar)
            portfolio.update_price(bar.symbol, bar.close)
            snap = portfolio.snapshot()

            if request.use_ml:
                pred = predictions.get(bar.timestamp) if predictions is not None else None
                if pred is None:
                    intents = adapter.on_bar_without_prediction(bar, snap.positions, snap)
                else:
                    intents = adapter.on_prediction(pred, bar, snap.positions, snap)
            else:
                assert rule_engine is not None
                assert rule_feature_config is not None
                # compute_for_bar takes the bars before the current one, so
                # ``bar`` is appended only after its features are computed.
                features = self.data_service.feature_store.compute_for_bar(bar, history_buffer, rule_feature_config)
                history_buffer.append(bar)
                if not features:
                    # Warmup window not yet satisfied (history_buffer is shorter
                    # than the longest feature lookback); skip rule evaluation
                    # for this bar.
                    intents = adapter.on_bar_without_prediction(bar, snap.positions, snap)
                else:
                    signal = rule_engine.evaluate(cast("Mapping[str, float]", features), bar)
                    intents = adapter.on_rule_signal(signal, bar, snap.positions, snap)


            intents = require_intents_fit_bar(intents, bar)
            intents = self._drop_before_window(intents, bar, window_start)
            stamped = [self._stamp_intent_lineage(intent, bindings) for intent in intents]
            order_router.process_intents(stamped, bar, snap)
            portfolio.record_bar(bar)

        order_router.expire_pending()
        return self._compute_result(portfolio, request, bindings)

    def _run_sweep(self, request: ExecutionConfig, bindings: ResolvedBindings) -> list[BacktestResult]:
        """Run optimizer-backed parameter sweep delegation."""
        assert bindings.snapshot_bars is None and bindings.snapshot_features is None, (
            "snapshot replay is only supported for simulation mode"
        )
        start, end = self._request_dates(request)
        bars = list(self._acquire_bars(request, bindings, with_warmup=not request.use_ml))

        predictions: dict[datetime, PredictionOutput] | None = None
        if request.use_ml:
            predictions = self._prediction_cache.resolve_predictions(
                model_version=self._select_single_model(bindings),
                start=start,
                end=end,
                dataset_version_id=self._optional_uuid_str(bindings.ids.dataset_version_id),
                feature_set_version_id=self._optional_uuid_str(bindings.ids.feature_set_version_id),
                feature_config=bindings.feature_config,
                feature_lookback=bindings.feature_lookback,
                symbol=request.symbol,
                interval=request.interval,
                feature_storage_uri=self._feature_storage_uri(bindings),
            )

        rule_feature_config: dict[str, Any] | None = None
        if not request.use_ml:
            rule_feature_config = bindings.feature_config
            if rule_feature_config is None:
                raise MissingFeatureConfigError(
                    "Rule-based sweep requires ResolvedBindings.feature_config resolved from feature_set_version_id"
                )

        adapter_class = resolve_adapter_class(bindings.strategy_version.adapter_class)
        search_space = request.parameter_search_space
        assert search_space is not None
        if self._optimizer_class is None:
            raise ValueError("Sweep mode requires an optimizer_class provider")

        self.sweep_grid = search_space
        optimizer = self._optimizer_class(adapter_class=adapter_class)
        optimizer.prepare_sweep(
            predictions=predictions,
            ohlcv_bars=bars,
            search_space=search_space,
            bindings=bindings,
            use_platform_portfolio=request.use_platform_portfolio,
            initial_cash=bindings.initial_cash,
            result_start=start,
            result_end=end,
            feature_store=self.data_service.feature_store if not request.use_ml else None,
            feature_config=rule_feature_config,
            precomputed_features=None,
        )
        raw_results = optimizer.run()
        return self._normalize_sweep_results(raw_results, request, bindings)

    def _normalize_sweep_results(
        self,
        raw_results: Iterable[Any],
        request: ExecutionConfig,
        bindings: ResolvedBindings,
    ) -> list[BacktestResult]:
        """Normalize raw optimizer combo records into canonical results."""
        start, end = self._request_dates(request)
        parent_run_id = request.sweep_parent_run_id
        if parent_run_id is None:
            raise ValueError("Sweep mode requires ExecutionConfig.sweep_parent_run_id assigned before dispatch")
        normalized: list[BacktestResult] = []
        for rank, raw in enumerate(raw_results, start=1):
            combo_id = str(self._raw_field(raw, "combo_id"))
            params = cast("dict[str, Any]", self._raw_field(raw, "params"))
            metrics = cast("Mapping[str, Any]", self._raw_field(raw, "metrics"))
            profit_factor_value = metrics.get("profit_factor")
            audit = cast("dict[str, Any] | None", self._raw_optional(raw, "audit"))
            normalized.append(
                BacktestResult(
                    mode="sweep",
                    promotion_grade=request.promotion_grade,
                    total_pnl=self._metric_float(metrics, "total_pnl"),
                    sharpe_ratio=self._metric_float(metrics, "sharpe_ratio"),
                    max_drawdown=self._metric_float(metrics, "max_drawdown"),
                    profit_factor=None if profit_factor_value is None else float(profit_factor_value),
                    win_rate=self._metric_float(metrics, "win_rate"),
                    total_trades=int(metrics["total_trades"]),
                    initial_cash=bindings.initial_cash,
                    symbol=request.symbol,
                    interval=request.interval,
                    start_date=start,
                    end_date=end,
                    use_platform_portfolio=request.use_platform_portfolio,
                    bindings=bindings.ids,
                    orders=cast("list[OrderRecord] | None", self._raw_optional(raw, "orders")),
                    fills=cast("list[FillRecord] | None", self._raw_optional(raw, "fills")),
                    equity_curve=cast("list[EquityCurvePoint] | None", self._raw_optional(raw, "equity_curve")),
                    sweep_metadata={
                        "parent_run_id": str(parent_run_id),
                        "combo_id": combo_id,
                        "rank": rank,
                        "optimizer_target": str(self._raw_field(raw, "optimizer_target")),
                        "parameters": params,
                        "audit": audit,
                    },
                )
            )
        return normalized

    def _run_backtrader(self, request: ExecutionConfig, bindings: ResolvedBindings) -> BacktestResult:
        """Self-enclosed backtrader reference backtest.

        Loads models or rule-engine dependencies, runs bt.Cerebro +
        PlatformBacktraderStrategy.  Result is for reference/regression
        comparison only.
        """
        import backtrader as bt

        if PlatformBacktraderStrategy is None:  # pragma: no cover - import guard
            raise ImportError("backtrader package is required for backtrader mode but is not installed")


        # reference execution.
        runtimes: dict[str, ModelRuntime] = {}
        single_model: ModelArtifact | None = None
        if request.use_ml:
            single_model = self._select_single_model(bindings)
            if len(bindings.model_versions) != 1:
                raise ProFeatureRequiredError(capability="composite_runtime")
            runtime = create_model_runtime(single_model.framework)
            runtime.load(single_model)
            runtimes[single_model.version_tag] = runtime

            feature_schema = self._feature_schema(bindings)
            if feature_schema is not None:
                validation = runtime.validate_schema(feature_schema)
                if not validation.compatible:
                    raise ValueError(f"Feature schema incompatible: missing={validation.missing_features}")
        else:
            if bindings.feature_config is None:
                raise MissingFeatureConfigError(
                    "Rule-based Backtrader requires ResolvedBindings.feature_config "
                    "resolved from feature_set_version_id"
                )

        rule_engine: RuleEngine | None = None
        if not request.use_ml:
            rule_engine = create_rule_engine()
            rule_engine.load(resolve_strategy_config(bindings.strategy_version, bindings.feature_config))


        adapter = self._create_adapter(bindings)
        adapter.on_init(self._adapter_context(request, bindings))


        cerebro = bt.Cerebro()
        data_feed = self._load_backtrader_feed(request, bindings)
        data_frame = getattr(getattr(data_feed, "p", None), "dataname", None)
        if bool(getattr(data_frame, "empty", False)):
            return self._empty_backtrader_result(request, bindings)
        cerebro.adddata(data_feed, name=request.symbol)

        cerebro.broker.set_cash(bindings.initial_cash)

        cerebro.addstrategy(
            PlatformBacktraderStrategy,
            model_runtimes=runtimes,
            strategy_adapter=adapter,
            feature_provider=self.data_service.feature_store,
            bindings=bindings,
            input_shaper=self._input_shaper,
            primary_model_version=single_model if request.use_ml else None,
            feature_config=bindings.feature_config,
            rule_engine=rule_engine,


            warmup_bars=bindings.feature_lookback,
        )

        results = cerebro.run()
        return self._extract_backtrader_result(results, request, bindings)

    def _load_backtrader_feed(self, request: ExecutionConfig, bindings: ResolvedBindings) -> Any:
        """Load OHLCV data and convert to backtrader PandasData feed."""
        import backtrader as bt
        import pandas as pd

        columns = ["timestamp", "open", "high", "low", "close", "volume"]
        start_iso, end_iso = self._request_date_range(request)
        bars_iter = self.data_service.iter_ohlcv_bars(
            symbol=request.symbol,
            interval=request.interval,
            start_date=start_iso,
            end_date=end_iso,
        )
        bars_list = list(bars_iter)

        records = [
            {
                "timestamp": bar.timestamp,
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "volume": bar.volume,
            }
            for bar in bars_list
        ]
        df = pd.DataFrame.from_records(records, columns=columns)
        df = df.set_index("timestamp")

        return bt.feeds.PandasData(
            dataname=df,
            datetime=None,
            open="open",
            high="high",
            low="low",
            close="close",
            volume="volume",
        )

    def _empty_backtrader_result(self, request: ExecutionConfig, bindings: ResolvedBindings) -> BacktestResult:
        """Return the defined no-data result for an empty backtrader range."""
        start, end = self._request_dates(request)
        trading_statistics = compute_trading_statistics(
            equity_points=[],
            trades=[],
            initial_cash=bindings.initial_cash,
        )
        return BacktestResult(
            mode="backtrader",
            promotion_grade=False,
            total_pnl=trading_statistics.total_pnl or 0.0,
            sharpe_ratio=trading_statistics.sharpe_ratio or 0.0,
            max_drawdown=trading_statistics.max_drawdown or 0.0,
            profit_factor=trading_statistics.profit_factor,
            win_rate=trading_statistics.win_rate or 0.0,
            total_trades=trading_statistics.total_trades or 0,
            initial_cash=bindings.initial_cash,
            symbol=request.symbol,
            interval=request.interval,
            start_date=start,
            end_date=end,
            use_platform_portfolio=False,
            bindings=bindings.ids,
            trading_statistics=trading_statistics,
            orders=None,
            fills=None,
            equity_curve=[],
        )

    def _extract_backtrader_result(
        self,
        cerebro_results: Any,
        request: ExecutionConfig,
        bindings: ResolvedBindings,
    ) -> BacktestResult:
        """Extract a ``BacktestResult`` from cerebro run results."""
        start, end = self._request_dates(request)

        initial_cash = bindings.initial_cash
        strategy = cerebro_results[0]
        equity_curve = self._result_window_equity_points(getattr(strategy, "equity_curve", []), start, end)
        closed_trades = self._result_window_trades(getattr(strategy, "closed_trades", []), start, end)
        trading_statistics = compute_trading_statistics(
            equity_points=equity_curve,
            trades=closed_trades,
            initial_cash=initial_cash,
        )

        return BacktestResult(
            mode="backtrader",
            promotion_grade=False,
            total_pnl=trading_statistics.total_pnl or 0.0,
            sharpe_ratio=trading_statistics.sharpe_ratio or 0.0,
            max_drawdown=trading_statistics.max_drawdown or 0.0,
            profit_factor=trading_statistics.profit_factor,
            win_rate=trading_statistics.win_rate or 0.0,
            total_trades=trading_statistics.total_trades or 0,
            initial_cash=initial_cash,
            symbol=request.symbol,
            interval=request.interval,
            start_date=start,
            end_date=end,
            use_platform_portfolio=False,
            bindings=bindings.ids,
            trading_statistics=trading_statistics,
            orders=None,
            fills=None,
            equity_curve=equity_curve,
        )

    def _result_window_equity_points(
        self,
        equity_points: Any,
        start: datetime,
        end: datetime,
    ) -> list[EquityCurvePoint]:
        if not isinstance(equity_points, list):
            return []
        return [
            point
            for point in equity_points
            if isinstance(point, EquityCurvePoint) and self._in_window(point.timestamp, start, end)
        ]

    def _result_window_trades(self, trades: Any, start: datetime, end: datetime) -> list[Trade]:
        if not isinstance(trades, list):
            return []
        return [trade for trade in trades if isinstance(trade, Trade) and self._in_window(trade.closed_at, start, end)]

    @staticmethod
    def _in_window(timestamp: datetime, start: datetime, end: datetime) -> bool:
        comparable = timestamp
        if comparable.tzinfo is None and start.tzinfo is not None:
            comparable = comparable.replace(tzinfo=start.tzinfo)
        return start <= comparable <= end

    def _build_portfolio_stack(self, request: ExecutionConfig, bindings: ResolvedBindings) -> _PortfolioStack:
        """Build the selected portfolio, risk, and fill stack."""
        if request.use_platform_portfolio:
            if not request.use_fill_simulator:
                raise ValueError("use_platform_portfolio=True requires use_fill_simulator=True")
            base_run_id = uuid4()
            platform_portfolio = PortfolioBook(session_id=f"sim-{base_run_id}", initial_cash=bindings.initial_cash)
            risk_engine = RiskEngine(bindings.risk_profile, initial_equity=bindings.initial_cash)
            fill_sim = resolve_fill_simulator(bindings.fill_sim_config)
            return platform_portfolio, risk_engine, fill_sim
        simplified_portfolio = SimplifiedPortfolio(initial_cash=bindings.initial_cash, session_id="")
        return simplified_portfolio, None, None

    def _build_order_router(
        self,
        portfolio: PortfolioBook | SimplifiedPortfolio,
        risk_engine: RiskEngine | None,
        fill_sim: FillSimulator | None,
    ) -> OrderRouter:
        """Build the canonical non-live intent processor."""
        return OrderRouter(portfolio=portfolio, risk_engine=risk_engine, fill_simulator=fill_sim)

    def _compute_result(
        self,
        portfolio: PortfolioBook | SimplifiedPortfolio,
        request: ExecutionConfig,
        bindings: ResolvedBindings,
    ) -> BacktestResult:
        """Delegate result assembly to the selected portfolio implementation."""
        return portfolio.compute_result(request, bindings)

    @staticmethod
    def _snapshot_inputs(
        bindings: ResolvedBindings,
    ) -> tuple[list[OHLCVBar] | None, dict[datetime, dict[str, Any]] | None]:
        if bindings.snapshot_features is not None and bindings.snapshot_bars is None:
            raise ValueError("ResolvedBindings snapshot_features require snapshot_bars")
        return bindings.snapshot_bars, bindings.snapshot_features

    def _create_adapter(self, bindings: ResolvedBindings) -> StrategyAdapter:
        """Instantiate the strategy adapter configured by the resolved strategy."""
        adapter_class = resolve_adapter_class(bindings.strategy_version.adapter_class)
        return cast("StrategyAdapter", adapter_class())

    def _request_date_range(self, request: ExecutionConfig) -> tuple[str, str]:
        """Return ISO string request boundaries for data-service calls."""
        start, end = self._request_dates(request)
        return start.isoformat(), end.isoformat()

    def _acquire_bars(
        self,
        request: ExecutionConfig,
        bindings: ResolvedBindings,
        *,
        with_warmup: bool,
    ) -> Iterable[OHLCVBar]:
        """Return the window's bars, preceded by exactly the run's warmup count of earlier bars.

        Warmup is a count of bars, not a time span: when fewer than
        ``warmup`` bars precede the window (a weekend, a holiday), the lookback doubles, as
        research's does, up to ``_MAX_LOOKBACK_ROUNDS`` rounds or the ``datetime.min`` floor.
        Only the last ``warmup`` preceding bars are kept, so no bar before the window can
        reach the adapter with a prediction. A history that stays short runs on the bars
        that exist and logs a warning.
        """
        start, end = self._request_dates(request)
        warmup = self._compute_warmup_bars(bindings) if with_warmup else 0
        if warmup <= 0:
            return cast(
                "Iterable[OHLCVBar]",
                self.data_service.iter_ohlcv_bars(
                    symbol=request.symbol,
                    interval=request.interval,
                    start_date=start.isoformat(),
                    end_date=end.isoformat(),
                ),
            )
        window_start = to_utc_datetime(start)
        floor = datetime.min.replace(tzinfo=UTC)
        maximum = window_start - floor
        lookback = min(maximum, warmup * self._interval_timedelta(request.interval))
        for _ in range(_MAX_LOOKBACK_ROUNDS):
            data_start = window_start - lookback
            bars = list(
                self.data_service.iter_ohlcv_bars(
                    symbol=request.symbol,
                    interval=request.interval,
                    start_date=data_start.isoformat(),
                    end_date=end.isoformat(),
                )
            )
            first_in_window = next(
                (index for index, bar in enumerate(bars) if to_utc_datetime(bar.timestamp) >= window_start),
                len(bars),
            )
            if first_in_window >= warmup or data_start <= floor:
                break
            lookback = min(maximum, lookback + lookback)
        if first_in_window < warmup:
            log.warning(
                "simulation.insufficient_warmup",
                symbol=request.symbol,
                interval=request.interval,
                required_bars=warmup,
                available_bars=first_in_window,
            )
        return bars[max(first_in_window - warmup, 0) :]

    def _stamp_intent_lineage(self, intent: OrderIntent, bindings: ResolvedBindings) -> OrderIntent:
        """Stamp execution-owned strategy lineage onto an adapter intent."""
        return stamp_execution_lineage(intent, strategy_version=str(bindings.strategy_version.id))

    @staticmethod
    def _interval_timedelta(interval: str) -> timedelta:
        """Convert a platform interval string into a timedelta."""
        mapping = {
            "M1": timedelta(minutes=1),
            "M5": timedelta(minutes=5),
            "M15": timedelta(minutes=15),
            "M30": timedelta(minutes=30),
            "H1": timedelta(hours=1),
            "H4": timedelta(hours=4),
            "D1": timedelta(days=1),
            "W1": timedelta(weeks=1),
            "MN1": timedelta(days=30),
        }
        return mapping.get(interval, timedelta(days=1))

    @staticmethod
    def _timeframes_to_intervals(timeframes: list[int]) -> list[str]:
        """Convert registry timeframe minutes to platform interval strings."""
        from cadlag_ce.core.domain import timeframes_to_intervals

        return timeframes_to_intervals(timeframes)

    def _compute_warmup_bars(self, bindings: ResolvedBindings) -> int:
        """Compute feature and model-window warmup bars."""
        return warmup_bar_count(
            bindings.feature_lookback, [self._model_config(model) for model in bindings.model_versions]
        )

    @staticmethod
    def _select_single_model(bindings: ResolvedBindings) -> ModelArtifact:
        """Return the single CE model or raise when composite execution is required."""
        if len(bindings.model_versions) != 1:
            raise ProFeatureRequiredError(capability="composite_runtime")
        return bindings.model_versions[0]

    @staticmethod
    def _stamp_prediction_lineage(
        prediction: PredictionOutput,
        model_version: ModelArtifact,
        timestamp: datetime,
    ) -> PredictionOutput:
        """Stamp model lineage and bar timestamp onto a prediction."""
        return prediction.with_execution_lineage(
            model_version.id,
            model_version=model_version.version_tag,
            timestamp=timestamp,
        )

    @staticmethod
    def _request_dates(request: ExecutionConfig) -> tuple[datetime, datetime]:
        if request.start_date is None or request.end_date is None:
            raise ValueError("start_date and end_date are required for simulation execution")
        return request.start_date, request.end_date

    @staticmethod
    def _model_config(model_version: ModelArtifact) -> dict[str, Any]:
        config = cast("Any", model_version.config_json)
        if isinstance(config, dict):
            return dict(config)
        if hasattr(config, "model_dump"):
            dumped = config.model_dump()
            if isinstance(dumped, dict):
                return dict(dumped)
        if hasattr(config, "__dict__"):
            values = vars(config)
            return dict(values)
        raise TypeError("model_version.config_json must be dict-like")

    @staticmethod
    def _feature_schema(bindings: ResolvedBindings) -> dict[str, Any] | None:
        feature_set_version = bindings.feature_set_version
        if feature_set_version is None:
            return None
        schema = getattr(feature_set_version, "feature_schema", None)
        return schema if isinstance(schema, dict) else None

    @staticmethod
    def _feature_storage_uri(bindings: ResolvedBindings) -> str | None:
        feature_set_version = bindings.feature_set_version
        if feature_set_version is None:
            return None
        storage_uri = getattr(feature_set_version, "storage_uri", None)
        return str(storage_uri) if storage_uri else None

    def _adapter_context(self, request: ExecutionConfig, bindings: ResolvedBindings) -> AdapterContext:
        return AdapterContext(
            symbol=request.symbol,
            timeframes=self._timeframes_to_intervals(bindings.strategy_version.timeframes),
            parameter_timeline=bindings.parameter_timeline,
            initial_cash=bindings.initial_cash,
            session_id=f"sim-{uuid4()}",
            strategy_config=adapter_strategy_config(bindings.strategy_version, bindings.feature_config),
        )

    @staticmethod
    def _optional_uuid_str(value: UUID | None) -> str | None:
        return str(value) if value is not None else None

    @staticmethod
    def _raw_field(raw: Any, name: str) -> Any:
        if isinstance(raw, dict):
            return raw[name]
        return getattr(raw, name)

    @staticmethod
    def _raw_optional(raw: Any, name: str) -> Any | None:
        if isinstance(raw, dict):
            return raw.get(name)
        return getattr(raw, name, None)

    @staticmethod
    def _metric_float(metrics: Mapping[str, Any], key: str) -> float:
        return float(metrics[key])
