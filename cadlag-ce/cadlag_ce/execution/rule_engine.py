# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Rule-based signal engine implementing indicator strategies."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from cadlag_ce.core.domain import RuleSignal
from cadlag_ce.core.protocols import RuleEngine

if TYPE_CHECKING:
    from collections.abc import Mapping

    from cadlag_ce.core.domain import OHLCVBar

SUPPORTED_INDICATORS: frozenset[str] = frozenset(
    {
        "fisher_crossover",
        "rsi_threshold",
        "macd_crossover",
        "bbands_breakout",
    }
)


def create_rule_engine() -> RuleEngine:
    """Return a new unloaded IndicatorRuleEngine.

    Callers must invoke ``load(config)`` before ``evaluate()``.
    """
    return IndicatorRuleEngine()


class IndicatorRuleEngine(RuleEngine):
    """Indicator-based RuleEngine with per-instance crossover state."""

    CAPABILITY_KEY: str = "rule_engine"

    def __init__(self) -> None:
        self._config: dict[str, Any] | None = None
        self._prev_values: dict[str, float] = {}
        self._indicator: str = ""

    def load(self, config: dict[str, Any]) -> None:
        """Initialise the engine with the rule configuration dict."""
        indicator = config.get("indicator", "")
        if indicator not in SUPPORTED_INDICATORS:
            raise ValueError(f"Unsupported indicator: {indicator!r}. Supported: {sorted(SUPPORTED_INDICATORS)}")
        self._config = config
        self._indicator = indicator
        self._prev_values = {}

    def evaluate(
        self,
        features: Mapping[str, float],
        bar: OHLCVBar,
    ) -> RuleSignal:
        """Evaluate rules for the current bar and named feature values."""
        if self._indicator == "fisher_crossover":
            return self._fisher_crossover(features, bar)
        if self._indicator == "rsi_threshold":
            return self._rsi_threshold(features, bar)
        if self._indicator == "macd_crossover":
            return self._macd_crossover(features, bar)
        if self._indicator == "bbands_breakout":
            return self._bbands_breakout(features, bar)
        raise ValueError(f"Indicator not loaded: {self._indicator!r}")

    def reset(self) -> None:
        """Clear internal state for reset between optimization runs."""
        self._prev_values = {}

    def _fisher_crossover(
        self,
        features: Mapping[str, float],
        bar: OHLCVBar,
    ) -> RuleSignal:
        """Fisher transform crossover signal.

        First bar after load/reset returns HOLD.
        Crossover up (fisher > signal and prev_fisher <= prev_signal) → BUY.
        Crossover down → SELL.
        """
        fisher = float(features["fisher_transform"])
        signal = float(features["fisher_signal"])

        prev_fisher = self._prev_values.get("fisher_transform")
        prev_signal = self._prev_values.get("fisher_signal")

        self._prev_values["fisher_transform"] = fisher
        self._prev_values["fisher_signal"] = signal

        if prev_fisher is None or prev_signal is None:
            return RuleSignal(direction="HOLD", strength=0.0, rule_name="fisher_crossover")

        if fisher > signal and prev_fisher <= prev_signal:
            direction = "BUY"
        elif fisher < signal and prev_fisher >= prev_signal:
            direction = "SELL"
        else:
            direction = "HOLD"

        strength = min(1.0, max(0.0, abs(fisher - signal)))
        return RuleSignal(direction=direction, strength=strength, rule_name="fisher_crossover")

    def _rsi_threshold(
        self,
        features: Mapping[str, float],
        bar: OHLCVBar,
    ) -> RuleSignal:
        """RSI threshold signal.

        RSI < oversold → BUY, RSI > overbought → SELL, else HOLD.
        """
        rsi = float(features["rsi"])
        oversold = float(self._config.get("oversold", 30.0)) if self._config else 30.0
        overbought = float(self._config.get("overbought", 70.0)) if self._config else 70.0

        if rsi < oversold:
            direction = "BUY"
        elif rsi > overbought:
            direction = "SELL"
        else:
            direction = "HOLD"

        strength = min(1.0, max(0.0, abs(rsi - 50.0) / 50.0))
        return RuleSignal(direction=direction, strength=strength, rule_name="rsi_threshold")

    def _macd_crossover(
        self,
        features: Mapping[str, float],
        bar: OHLCVBar,
    ) -> RuleSignal:
        """MACD crossover signal.

        First bar after load/reset returns HOLD.
        Crossover up (macd > signal_line and prev_macd <= prev_signal) → BUY.
        Crossover down → SELL.
        """
        macd = float(features["macd_line"])
        signal_line = float(features["signal_line"])

        prev_macd = self._prev_values.get("macd_line")
        prev_signal = self._prev_values.get("signal_line")

        self._prev_values["macd_line"] = macd
        self._prev_values["signal_line"] = signal_line

        if prev_macd is None or prev_signal is None:
            return RuleSignal(direction="HOLD", strength=0.0, rule_name="macd_crossover")

        histogram = macd - signal_line

        if macd > signal_line and prev_macd <= prev_signal:
            direction = "BUY"
        elif macd < signal_line and prev_macd >= prev_signal:
            direction = "SELL"
        else:
            direction = "HOLD"

        strength = min(1.0, max(0.0, abs(histogram)))
        return RuleSignal(direction=direction, strength=strength, rule_name="macd_crossover")

    def _bbands_breakout(
        self,
        features: Mapping[str, float],
        bar: OHLCVBar,
    ) -> RuleSignal:
        """Bollinger Bands breakout (mean-reversion) signal.

        close < bb_lower → BUY (oversold).
        close > bb_upper → SELL (overbought).
        else HOLD.
        """
        bb_upper = float(features["bb_upper"])
        bb_lower = float(features["bb_lower"])
        float(features["bb_middle"])  # validate key exists
        close = float(bar.close)

        bandwidth = bb_upper - bb_lower
        if bandwidth == 0:
            return RuleSignal(direction="HOLD", strength=0.0, rule_name="bbands_breakout")

        if close < bb_lower:
            direction = "BUY"
            distance = bb_lower - close
        elif close > bb_upper:
            direction = "SELL"
            distance = close - bb_upper
        else:
            direction = "HOLD"
            distance = 0.0

        strength = min(1.0, max(0.0, distance / bandwidth))
        return RuleSignal(direction=direction, strength=strength, rule_name="bbands_breakout")
