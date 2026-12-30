# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Backtrader reference path — PlatformBacktraderStrategy.

Self-enclosed backtrader reference backtest strategy. Wraps ``bt.Cerebro`` +
``PlatformBacktraderStrategy`` for reference/regression backtesting only.
This is NOT a promotion-grade execution path.

Import-guarded: ``backtrader`` is an optional dependency. Attempting to use
the class without the package installed raises ``ImportError`` at class-
definition time.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.domain import (
    EquityCurvePoint,
    OHLCVBar,
    OrderIntent,
    PortfolioState,
    PositionSnapshot,
    Trade,
    require_intents_fit_bar,
)
from cadlag_ce.core.exceptions import ProFeatureRequiredError

if TYPE_CHECKING:
    import numpy as np

try:
    import backtrader as bt
except ImportError:  # pragma: no cover - import guard

    class _BtFallback:
        """Fallback placeholder so module-level references resolve when backtrader is absent."""

        class Strategy:
            """Stub Strategy base class replaced by real bt.Strategy when available."""

            params: tuple[tuple[str, Any], ...] = ()

            def __init__(self, *args: Any, **kwargs: Any) -> None: ...
            def next(self) -> None: ...

    bt = _BtFallback()


__all__ = ["PlatformBacktraderStrategy"]


@dataclass(frozen=True)
class _ExecutionBitRecord:
    trade_id: int
    symbol: str
    opened_size: float
    closed_size: float
    price: float
    executed_at: datetime


class PlatformBacktraderStrategy(bt.Strategy):  # type: ignore[misc]
    """Backtrader strategy that delegates to ModelRuntime + StrategyAdapter.

    Reference-only compatibility path. Production backtests use
    ``SimulationEngine`` simulation/research modes; live/paper sessions use
    the ``StrategyAdapter``/``BarSource`` paths. Do not use this class as a
    promotion-grade adapter template.
    """

    params: tuple[tuple[str, Any], ...] = (
        ("model_runtimes", {}),
        ("strategy_adapter", None),
        ("feature_provider", None),
        ("bindings", None),
        ("input_shaper", None),
        ("primary_model_version", None),
        ("feature_config", None),
        ("rule_engine", None),
        ("warmup_bars", 0),
    )

    def __init__(self) -> None:

        self._history_buffer: list[OHLCVBar] = []
        self._feature_buffer: list[dict[str, Any]] = []
        self._equity_curve: list[EquityCurvePoint] = []
        self._closed_trades: list[Trade] = []
        self._execution_bits: list[_ExecutionBitRecord] = []
        self._closed_trade_count = 0
        self._closed_trade_refs: set[int] = set()

    @property
    def closed_trade_count(self) -> int:
        """Return the number of unique closed backtrader trades."""
        return self._closed_trade_count

    @property
    def equity_curve(self) -> list[EquityCurvePoint]:
        """Return reference equity points collected during the Cerebro run."""
        return list(self._equity_curve)

    @property
    def closed_trades(self) -> list[Trade]:
        """Return canonical closed trade records collected during the run."""
        return list(self._closed_trades)

    # ------------------------------------------------------------------
    # Per-bar dispatch
    # ------------------------------------------------------------------

    def next(self) -> None:
        """Per-bar dispatch — ML inference or rule evaluation via StrategyAdapter."""
        bar = self._current_bar()

        bar_features = self._get_bar_features(bar)
        self._history_buffer.append(bar)

        if not bar_features:
            intents = self.p.strategy_adapter.on_bar_without_prediction(
                bar, self._get_positions(), self._get_portfolio()
            )
        elif (
            self.p.rule_engine is not None
            and not self.p.model_runtimes
            and getattr(self.p, "composite_runtime", None) is None
        ):

            signal = self.p.rule_engine.evaluate(bar_features, bar)
            intents = self.p.strategy_adapter.on_rule_signal(signal, bar, self._get_positions(), self._get_portfolio())
        else:

            features = self._shape_model_features(bar_features)
            if features is None:
                intents = self.p.strategy_adapter.on_bar_without_prediction(
                    bar, self._get_positions(), self._get_portfolio()
                )
            elif len(self.p.model_runtimes) == 1:
                (runtime,) = list(self.p.model_runtimes.values())
                primary_prediction = runtime.predict(features).with_execution_lineage(
                    self.p.primary_model_version.id,
                    model_version=self.p.primary_model_version.version_tag,
                    timestamp=bar.timestamp,
                )
                intents = self.p.strategy_adapter.on_prediction(
                    primary_prediction, bar, self._get_positions(), self._get_portfolio()
                )
            else:
                raise ProFeatureRequiredError(capability="composite_runtime")


        for intent in require_intents_fit_bar(intents, bar):
            self._execute_intent(intent)

        self._record_equity_point(bar)

    # ------------------------------------------------------------------
    # Bar & feature helpers
    # ------------------------------------------------------------------

    def _current_bar(self) -> OHLCVBar:
        """Construct an ``OHLCVBar`` from the current backtrader data bar."""
        return OHLCVBar(
            timestamp=self.data.datetime.datetime(0),
            open=float(self.data.open[0]),
            high=float(self.data.high[0]),
            low=float(self.data.low[0]),
            close=float(self.data.close[0]),
            volume=float(self.data.volume[0]),
            symbol=str(self.data._name),
        )

    def _get_bar_features(self, bar: OHLCVBar) -> dict[str, Any] | None:
        """Compute named per-bar features from the bars before *bar*; empty or ``None`` during warmup."""
        if self.p.feature_provider is None or self.p.feature_config is None:
            return None
        if len(self.data) < self.p.warmup_bars:
            return None
        bar_features: dict[str, Any] | None = self.p.feature_provider.compute_for_bar(
            bar, self._history_buffer, self.p.feature_config
        )
        return bar_features

    def _shape_model_features(self, bar_features: dict[str, Any]) -> np.ndarray[Any, Any] | None:
        """Assemble model input via ``InputShaper`` for ML reference runs."""
        if self.p.primary_model_version is None or self.p.input_shaper is None:
            return None
        self._feature_buffer.append(bar_features)

        model_config = self.p.primary_model_version.config_json
        if isinstance(model_config, dict):
            window_size = max(int(model_config.get("window_size", 1)), 1)
        else:
            window_size = max(int(getattr(model_config, "window_size", 1)), 1)

        if len(self._feature_buffer) < window_size:
            return None

        shaped: np.ndarray[Any, Any] | None = self.p.input_shaper.shape_inference_input(
            self._feature_buffer, model_config
        )
        return shaped

    # ------------------------------------------------------------------
    # Portfolio state helpers
    # ------------------------------------------------------------------

    def _get_positions(self) -> list[PositionSnapshot]:
        """Map backtrader positions to Cadlag ``PositionSnapshot`` list."""
        positions: list[PositionSnapshot] = []
        for data_name in self.getdatanames():
            data_feed = self.getdatabyname(data_name)
            position = self.getposition(data=data_feed)
            pos_size = position.size
            if pos_size != 0:
                positions.append(
                    PositionSnapshot(
                        symbol=data_name,
                        quantity=float(pos_size),
                        avg_entry_price=float(position.price),
                        unrealized_pnl=float(getattr(position, "profit", 0.0)),
                        realized_pnl=0.0,
                        strategy_version="backtrader",
                        tag="rule",
                    )
                )

        # (backtrader's self.getposition() covers datas[0] by default)
        if self.position.size != 0:

            default_name = str(self.data._name)
            if default_name not in {p.symbol for p in positions}:
                positions.append(
                    PositionSnapshot(
                        symbol=default_name,
                        quantity=float(self.position.size),
                        avg_entry_price=float(self.position.price),
                        unrealized_pnl=float(getattr(self.position, "profit", 0.0)),
                        realized_pnl=0.0,
                        strategy_version="backtrader",
                        tag="rule",
                    )
                )
        return positions

    def _get_portfolio(self) -> PortfolioState:
        """Construct a ``PortfolioState`` snapshot from backtrader broker state."""
        positions = self._get_positions()
        cash = float(self.broker.getcash())
        equity = float(self.broker.getvalue())
        return PortfolioState(
            cash=cash,
            equity=equity,
            positions=positions,
            timestamp=self.data.datetime.datetime(0),
            working_orders=[],
            last_intents_outcome=[],
            recent_fills=[],
        )

    def _record_equity_point(self, bar: OHLCVBar) -> None:
        """Capture one reference equity mark for result assembly."""
        cash = float(self.broker.getcash())
        equity = float(self.broker.getvalue())
        self._equity_curve.append(
            EquityCurvePoint(
                timestamp=bar.timestamp,
                equity=equity,
                cash=cash,
                position_value=equity - cash,
            )
        )

    # ------------------------------------------------------------------
    # Intent execution
    # ------------------------------------------------------------------

    def _execute_intent(self, intent: OrderIntent) -> None:
        """Translate an ``OrderIntent`` into a backtrader order."""
        if intent.direction == "BUY":
            self.buy(size=intent.quantity)
        elif intent.direction == "SELL":
            self.sell(size=intent.quantity)

    def notify_order(self, order: Any) -> None:
        """Capture completed execution bits for canonical closed-trade records."""
        status_name = getattr(order, "getstatusname", lambda: "")()
        if status_name != "Completed":
            return

        executed = getattr(order, "executed", None)
        if executed is None:
            return

        data = getattr(order, "data", self.data)
        symbol = str(getattr(data, "_name", None) or self._current_bar().symbol)
        trade_id = int(getattr(order, "tradeid", 0))

        exbits = list(getattr(executed, "exbits", []) or [])
        if not exbits:
            exbits = [executed]

        for bit in exbits:
            signed_size = self._trade_float(getattr(bit, "size", None), 0.0)
            opened_size = abs(self._trade_float(getattr(bit, "opened", None), 0.0))
            closed_size = abs(self._trade_float(getattr(bit, "closed", None), 0.0))
            if signed_size == 0.0 and opened_size == 0.0 and closed_size == 0.0:
                continue
            self._execution_bits.append(
                _ExecutionBitRecord(
                    trade_id=trade_id,
                    symbol=symbol,
                    opened_size=opened_size,
                    closed_size=closed_size,
                    price=self._trade_float(getattr(bit, "price", None), 0.0),
                    executed_at=self._trade_datetime(getattr(bit, "dt", None), self._current_bar().timestamp),
                )
            )

    def notify_trade(self, trade: Any) -> None:
        """Record closed backtrader trades for reference-path result metrics."""
        if bool(getattr(trade, "isclosed", False)):
            trade_ref = int(getattr(trade, "ref", id(trade)))
            if trade_ref in self._closed_trade_refs:
                return
            self._closed_trade_refs.add(trade_ref)
            self._closed_trade_count += 1
            self._closed_trades.append(self._canonical_trade_record(trade, trade_ref))

    def _canonical_trade_record(self, trade: Any, trade_ref: int) -> Trade:
        current_bar = self._current_bar()
        closed_at = self._trade_datetime(getattr(trade, "dtclose", None), current_bar.timestamp)
        opened_at = self._trade_datetime(getattr(trade, "dtopen", None), closed_at)
        data = getattr(trade, "data", self.data)
        symbol = str(getattr(data, "_name", current_bar.symbol) or current_bar.symbol)
        trade_id = int(getattr(trade, "tradeid", 0))
        opened_bits = self._matching_execution_bits(
            symbol=symbol,
            trade_id=trade_id,
            opened_at=opened_at,
            closed_at=closed_at,
            require_closed=False,
        )
        closed_bits = self._matching_execution_bits(
            symbol=symbol,
            trade_id=trade_id,
            opened_at=opened_at,
            closed_at=closed_at,
            require_closed=True,
        )
        entry_price = self._trade_float(getattr(trade, "price", None), 0.0) or self._weighted_average_price(
            opened_bits, use_closed_size=False
        )
        exit_price = self._trade_float(getattr(trade, "closeprice", None), 0.0) or self._weighted_average_price(
            closed_bits, use_closed_size=True
        )
        raw_size = self._trade_float(getattr(trade, "size", None), 0.0)
        execution_size = sum(record.closed_size for record in closed_bits)
        opened_size = sum(record.opened_size for record in opened_bits)
        size = abs(raw_size) if raw_size != 0.0 else execution_size or opened_size
        is_long = bool(getattr(trade, "long", raw_size >= 0.0))
        pnl = self._trade_float(getattr(trade, "pnlcomm", None), self._trade_float(getattr(trade, "pnl", None), 0.0))
        commission = self._trade_float(getattr(trade, "commission", None), 0.0)
        if exit_price == 0.0 and entry_price != 0.0 and size > 0.0:
            direction_sign = 1.0 if is_long else -1.0
            exit_price = entry_price + ((pnl + commission) / (size * direction_sign))
        return Trade(
            trade_id=str(trade_ref),
            symbol=symbol,
            direction="LONG" if is_long else "SHORT",
            size=size,
            entry_price=entry_price,
            exit_price=exit_price,
            pnl=pnl,
            commission=commission,
            opened_at=opened_at,
            closed_at=closed_at,
            strategy_version="backtrader",
            tag="rule",
        )

    def _matching_execution_bits(
        self,
        *,
        symbol: str,
        trade_id: int,
        opened_at: datetime,
        closed_at: datetime,
        require_closed: bool,
    ) -> list[_ExecutionBitRecord]:
        return [
            record
            for record in self._execution_bits
            if record.symbol == symbol
            and record.trade_id == trade_id
            and opened_at <= record.executed_at <= closed_at
            and ((record.closed_size > 0.0) if require_closed else (record.opened_size > 0.0))
        ]

    @staticmethod
    def _weighted_average_price(records: list[_ExecutionBitRecord], *, use_closed_size: bool) -> float:
        total_size = 0.0
        weighted_price = 0.0
        for record in records:
            size = record.closed_size if use_closed_size else record.opened_size
            total_size += size
            weighted_price += record.price * size
        return weighted_price / total_size if total_size > 0.0 else 0.0

    @staticmethod
    def _trade_float(value: Any, fallback: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return fallback

    @staticmethod
    def _trade_datetime(value: Any, fallback: datetime) -> datetime:
        if isinstance(value, datetime):
            return value
        if value is None:
            return fallback
        try:
            converted = bt.num2date(value)
        except (TypeError, ValueError, OverflowError):
            return fallback
        return converted if isinstance(converted, datetime) else fallback
