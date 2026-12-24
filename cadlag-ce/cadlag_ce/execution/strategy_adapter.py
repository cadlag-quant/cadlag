# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Strategy adapters and resolver for translating predictions/signals into orders."""

from __future__ import annotations

import dataclasses
import importlib
import logging
import math
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, ClassVar

from cadlag_ce.core import user_code
from cadlag_ce.core.artifact_hash import hash_file
from cadlag_ce.core.domain import (
    OHLCVBar,
    OrderIntent,
    PortfolioState,
    PositionSnapshot,
    PredictionOutput,
    RuleSignal,
    make_ml_tag,
)
from cadlag_ce.core.exceptions import (
    AdapterLoadError,
    InvalidBindingError,
    InvalidRequestError,
    MissingFeatureConfigError,
    ProFeatureRequiredError,
)
from cadlag_ce.core.parameter_timeline import create_parameter_timeline
from cadlag_ce.core.protocols import AdapterContext, StrategyAdapter
from cadlag_sdk.strategies.base import BaseStrategy
from cadlag_sdk.strategies.base import OrderIntent as SdkOrderIntent

_BUILT_IN_ADAPTERS: dict[str, type] = {}
_SDK_ADAPTER_CLASSES: dict[type, type] = {}
_PLAIN_VALUES_AT = datetime.min.replace(tzinfo=UTC)


def resolve_adapter_class(adapter_class_name: str) -> type:
    """Resolve an adapter class by built-in name or fully-qualified import.

    Validates that the resolved class implements the StrategyAdapter Protocol
    via runtime ``isinstance`` check (``issubclass`` is avoided because
    StrategyAdapter has non-method members).

    Raises AdapterLoadError on resolution or validation failure.
    """
    # 1. Built-in lookup
    cls = _BUILT_IN_ADAPTERS.get(adapter_class_name)
    if cls is not None:
        return cls

    # 2. Fully-qualified import fallback
    try:
        module_name, class_name = adapter_class_name.rsplit(".", 1)
    except ValueError:
        raise AdapterLoadError(
            f"Adapter class '{adapter_class_name}' must be a fully-qualified "
            f"class name or a built-in short name "
            f"({sorted(_BUILT_IN_ADAPTERS)})"
        ) from None

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise AdapterLoadError(
            f"Cannot import module '{module_name}' for adapter class '{adapter_class_name}': {exc}"
        ) from exc

    try:
        imported_cls: type = getattr(module, class_name)
    except AttributeError:
        raise AdapterLoadError(f"Module '{module_name}' has no class '{class_name}'") from None

    # 2b. An SDK strategy is wrapped so the engine sees one StrategyAdapter contract
    if isinstance(imported_cls, type) and issubclass(imported_cls, BaseStrategy):
        imported_cls = sdk_adapter_class(imported_cls)

    # 3. No-arg constructibility check
    try:
        instance = imported_cls()
    except TypeError as exc:
        raise AdapterLoadError(f"Class '{adapter_class_name}' cannot be instantiated with no arguments: {exc}") from exc

    # 4. Runtime Protocol validation via isinstance (not issubclass)
    if not isinstance(instance, StrategyAdapter):
        raise AdapterLoadError(f"Class '{adapter_class_name}' does not implement StrategyAdapter Protocol")

    return imported_cls


def to_order_intent(intent: Any) -> OrderIntent:
    """Return *intent* as the engine's ``OrderIntent``.

    Engine intents pass through; an SDK ``OrderIntent`` is converted field by
    field. Anything else raises ``TypeError``.
    """
    if isinstance(intent, OrderIntent):
        return intent
    if isinstance(intent, SdkOrderIntent):
        return OrderIntent(**{field.name: getattr(intent, field.name) for field in dataclasses.fields(intent)})
    raise TypeError(f"A strategy must return OrderIntent objects, got {type(intent).__name__}")


class SdkStrategyAdapter(StrategyAdapter):
    """Engine-side adapter around an SDK ``BaseStrategy``.

    Subclasses set ``strategy_class``. Every hook is forwarded to a strategy
    instance, and the returned SDK intents are converted to ``OrderIntent``.
    """

    CAPABILITY_KEY: str = "strategy_adapter"
    strategy_class: ClassVar[type[BaseStrategy]]

    def __init__(self) -> None:
        self._strategy = self.strategy_class()

    def on_init(self, context: AdapterContext) -> None:
        """Forward the context to the strategy."""
        self._strategy.on_init(context)

    def on_prediction(
        self,
        prediction: PredictionOutput,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Forward a prediction and convert the strategy's intents."""
        return [
            to_order_intent(intent) for intent in self._strategy.on_prediction(prediction, bar, positions, portfolio)
        ]

    def on_rule_signal(
        self,
        signal: RuleSignal,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Forward a rule signal and convert the strategy's intents."""
        return [to_order_intent(intent) for intent in self._strategy.on_rule_signal(signal, bar, positions, portfolio)]

    def on_bar_without_prediction(
        self,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Forward a no-prediction bar and convert the strategy's intents."""
        return [
            to_order_intent(intent) for intent in self._strategy.on_bar_without_prediction(bar, positions, portfolio)
        ]

    def get_optimizable_params(self) -> dict[str, list[Any]]:
        """Return the strategy's sweep parameters."""
        return self._strategy.get_optimizable_params()


def is_builtin_adapter(name: str) -> bool:
    return name in _BUILT_IN_ADAPTERS


def _module_py_file(module_name: str) -> str | None:
    module = sys.modules.get(module_name)
    file_path = getattr(module, "__file__", None)
    if isinstance(file_path, str) and file_path.endswith(".py"):
        return file_path
    return None


def strategy_source_hash(adapter_class_name: str) -> str | None:
    """Return the SHA-256 of the defining ``.py`` module for *adapter_class_name*, or ``None`` for platform adapters.

    Prefers the bytes recorded by the child process's recording loader when present, falling back to
    whole-file hashing of the module's ``.py`` file. Built-in and platform package modules return ``None``.
    """
    adapter_cls = resolve_adapter_class(adapter_class_name)
    module_name = adapter_cls.__module__
    if user_code.is_platform_module(module_name):
        return None
    loaded = user_code.loaded_source(module_name)
    if loaded is not None:
        return loaded.sha256
    file_path = _module_py_file(module_name)
    if file_path is None:
        return None
    return hash_file(file_path)


def current_strategy_source(adapter_cls: type) -> tuple[str, str | None, str | None]:
    """Return ``(module_name, sha256, source_path)`` for *adapter_cls*'s defining module in this process.

    Uses the server's recorded source digest when available; otherwise hashes the module's ``.py`` file
    on disk. Propagates ``OSError`` when a ``.py`` file cannot be read.
    """
    module_name = adapter_cls.__module__
    server_loaded = user_code.server_loaded_source(module_name)
    if server_loaded is not None:
        return module_name, server_loaded.sha256, server_loaded.path
    file_path = _module_py_file(module_name)
    if file_path is None:
        return module_name, None, None
    return module_name, hash_file(file_path), file_path


def check_adapter(payload: dict[str, Any]) -> bool:
    check_strategy_parameters(resolve_adapter_class(payload["adapter_class"]), payload["params"])
    return True


def run_checked_child(entry: str, payload: dict[str, Any], *, timeout: float | None) -> Any:
    """Preserve the public request errors of strategy checks and execution."""
    try:
        return user_code.run(entry, payload, timeout=timeout)
    except user_code.UserCodeError as exc:
        if exc.kind != "raised":
            raise
        for error in (AdapterLoadError, InvalidRequestError, InvalidBindingError, MissingFeatureConfigError):
            if exc.error_type == error.__name__:
                raise error(str(exc)) from exc
        if exc.error_type == "ProFeatureRequiredError":
            if isinstance(exc.capability, str) and isinstance(exc.docs_url, str):
                raise ProFeatureRequiredError(exc.capability, exc.docs_url) from exc
            raise
        if exc.is_value_error or exc.error_type == "ValueError":
            raise ValueError(str(exc)) from exc
        raise


def _check_builtin_values(name: str, keys: set[str], values: Mapping[str, Any], where: str, *, recovery: bool) -> None:
    for key, value in values.items():
        if key not in keys:
            error = f"{name} does not accept parameter {key!r}{where}"
            if recovery:
                logging.getLogger(__name__).warning("Recovering with stored parameters: %s", error)
                continue
            raise InvalidRequestError(error)
        try:
            valid = type(value) in (float, int) and math.isfinite(value)
        except OverflowError:
            valid = False
        if not valid:
            raise InvalidRequestError(f"{name} requires a finite number for {key!r}{where}")


def check_strategy_parameters(adapter_class: type, params: Mapping[str, Any] | None, *, recovery: bool = False) -> None:
    """Check each plain or dated parameter set against its built-in adapter or SDK strategy."""
    if not isinstance(adapter_class, type):
        return
    keys = _BUILT_IN_KEYS.get(adapter_class)
    strategy_class = (
        getattr(adapter_class, "strategy_class", None) if issubclass(adapter_class, SdkStrategyAdapter) else None
    )
    if strategy_class is None and keys is None:
        return
    timeline = create_parameter_timeline(params)
    defaults = strategy_class.get_default_params() if strategy_class is not None else {}
    sets: list[tuple[str, dict[str, Any]]] = [
        (instant.isoformat(), timeline.resolve(instant)) for instant in timeline.get_change_points()
    ] or [("", timeline.resolve(_PLAIN_VALUES_AT))]
    for instant_text, values in sets:
        where = f" for the schedule entry at {instant_text}" if instant_text else ""
        if keys is not None:
            _check_builtin_values(adapter_class.__name__, keys, values, where, recovery=recovery)
            continue
        assert strategy_class is not None
        try:
            accepted = bool(strategy_class.validate_params({**defaults, **values}))
        except Exception as exc:
            raise InvalidRequestError(
                f"{strategy_class.__name__}.validate_params raised {type(exc).__name__}: {exc}{where}"
            ) from exc
        if not accepted:
            raise InvalidRequestError(f"{strategy_class.__name__}.validate_params refused the parameters{where}")


def sdk_adapter_class(strategy_class: type[BaseStrategy]) -> type:
    """Return the engine-side adapter class for an SDK strategy class (one per strategy class)."""
    cached = _SDK_ADAPTER_CLASSES.get(strategy_class)
    if cached is None:
        cached = type(
            f"{strategy_class.__name__}Adapter",
            (SdkStrategyAdapter,),
            {"strategy_class": strategy_class, "__module__": strategy_class.__module__},
        )
        _SDK_ADAPTER_CLASSES[strategy_class] = cached
    return cached


class ThresholdStrategyAdapter(StrategyAdapter):
    """ML-only strategy adapter with threshold-based position opening.

    Supports classification and regression output types.
    Multi-output raises NotImplementedError.
    """

    CAPABILITY_KEY: str = "strategy_adapter"

    def __init__(self) -> None:
        self._context: AdapterContext | None = None
        self._parameter_timeline: Any = None

    def on_init(self, context: AdapterContext) -> None:
        """Store context and parameter timeline."""
        self._context = context
        self._parameter_timeline = context.parameter_timeline

    def on_prediction(
        self,
        prediction: PredictionOutput,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Translate a model prediction into OrderIntents."""
        if self._parameter_timeline is None:
            raise ValueError("ThresholdStrategyAdapter.on_init() must be called before on_prediction()")

        params = self._parameter_timeline.resolve(bar.timestamp)
        model_version_id = self._resolve_model_version_id(prediction)
        tag = make_ml_tag(model_version_id)
        metadata: dict[str, Any] = {
            "model_version": prediction.model_version,
            "model_version_id": model_version_id,
            "prediction_timestamp": prediction.timestamp.isoformat(),
            "prediction_output_type": prediction.output_type,
            "confidence": prediction.confidence,
        }

        if prediction.output_type == "classification":
            return self._handle_classification(prediction, bar, positions, params, tag, metadata)
        if prediction.output_type == "regression":
            return self._handle_regression(prediction, bar, positions, params, tag, metadata)
        if prediction.output_type == "multi_output":
            raise NotImplementedError("ThresholdStrategyAdapter does not support multi_output predictions")

        return []

    def on_rule_signal(
        self,
        signal: RuleSignal,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """ML-only adapter: rule signals produce no orders."""
        return []

    def on_bar_without_prediction(
        self,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """No warmup orders."""
        return []

    def get_optimizable_params(self) -> dict[str, list[Any]]:
        """Empty by default."""
        return {}

    def _resolve_model_version_id(self, prediction: PredictionOutput) -> str:
        """Resolve model lineage from prediction, falling back through raw_output, metadata, model_version."""
        raw = prediction.raw_output
        if isinstance(raw, dict):
            model_id = raw.get("model_version_id")
            if model_id is not None:
                return str(model_id)
        meta = prediction.metadata or {}
        model_id = meta.get("model_version_id")
        if model_id is not None:
            return str(model_id)
        return prediction.model_version

    def _handle_classification(
        self,
        prediction: PredictionOutput,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        params: dict[str, Any],
        tag: str,
        metadata: dict[str, Any],
    ) -> list[OrderIntent]:
        """Classification: open positions when class probability exceeds threshold."""
        assert prediction.probabilities is not None
        buy_threshold = float(params.get("buy_threshold", 0.6))
        sell_threshold = float(params.get("sell_threshold", 0.6))
        prob_buy, prob_sell = self._directional_class_probabilities(prediction)

        intents: list[OrderIntent] = []

        if prob_buy >= buy_threshold:
            # Close shorts, then open long
            intents.extend(self._close_opposing("BUY", positions, bar, tag, metadata))
            if not self._has_position_in_direction("BUY", positions):
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="BUY",
                        quantity=1.0,
                        reason=f"classification buy prob={prob_buy:.2f} >= {buy_threshold}",
                        tag=tag,
                        metadata=metadata,
                    )
                )
        elif prob_sell >= sell_threshold:
            intents.extend(self._close_opposing("SELL", positions, bar, tag, metadata))
            if not self._has_position_in_direction("SELL", positions):
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="SELL",
                        quantity=1.0,
                        reason=f"classification sell prob={prob_sell:.2f} >= {sell_threshold}",
                        tag=tag,
                        metadata=metadata,
                    )
                )

        return intents

    def _directional_class_probabilities(self, prediction: PredictionOutput) -> tuple[float, float]:
        """Return BUY and SELL probabilities using the prediction class mapping."""
        assert prediction.probabilities is not None
        class_mapping = self._resolve_class_mapping(prediction)
        buy_index = self._class_index_for_label(class_mapping, "BUY")
        sell_index = self._class_index_for_label(class_mapping, "SELL")
        return (
            float(prediction.probabilities.get(buy_index, 0.0)),
            float(prediction.probabilities.get(sell_index, 0.0)),
        )

    @staticmethod
    def _resolve_class_mapping(prediction: PredictionOutput) -> dict[int, str]:
        """Resolve classifier class-index semantics from prediction metadata."""
        raw_mapping: Any = None
        metadata = prediction.metadata or {}
        if isinstance(metadata.get("class_mapping"), Mapping):
            raw_mapping = metadata["class_mapping"]
        elif isinstance(prediction.raw_output, dict) and isinstance(
            prediction.raw_output.get("class_mapping"), Mapping
        ):
            raw_mapping = prediction.raw_output["class_mapping"]

        if raw_mapping is None:
            raise ValueError("classification predictions require class_mapping metadata")

        class_mapping: dict[int, str] = {}
        for raw_index, raw_label in raw_mapping.items():
            try:
                class_index = int(raw_index)
            except (TypeError, ValueError):
                raise ValueError("class_mapping keys must be integer class indexes") from None

            class_label = str(raw_label).strip().upper()
            if not class_label:
                raise ValueError("class_mapping labels must not be empty")
            class_mapping[class_index] = class_label

        if not class_mapping:
            raise ValueError("class_mapping must not be empty")
        return class_mapping

    @staticmethod
    def _class_index_for_label(class_mapping: Mapping[int, str], label: str) -> int:
        """Return the unique class index for the requested label."""
        matches = [index for index, class_label in class_mapping.items() if class_label == label]
        if len(matches) != 1:
            raise ValueError(f"class_mapping must contain exactly one {label} label")
        return matches[0]

    def _handle_regression(
        self,
        prediction: PredictionOutput,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        params: dict[str, Any],
        tag: str,
        metadata: dict[str, Any],
    ) -> list[OrderIntent]:
        """Regression: open positions when predicted value crosses signal thresholds."""
        assert prediction.predicted_value is not None
        signal_buy_threshold = float(params.get("signal_buy_threshold", 0.5))
        signal_sell_threshold = float(params.get("signal_sell_threshold", -0.5))
        value = prediction.predicted_value

        intents: list[OrderIntent] = []

        if value > signal_buy_threshold:
            intents.extend(self._close_opposing("BUY", positions, bar, tag, metadata))
            if not self._has_position_in_direction("BUY", positions):
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="BUY",
                        quantity=1.0,
                        reason=f"regression value={value:.4f} > {signal_buy_threshold}",
                        tag=tag,
                        metadata=metadata,
                    )
                )
        elif value < signal_sell_threshold:
            intents.extend(self._close_opposing("SELL", positions, bar, tag, metadata))
            if not self._has_position_in_direction("SELL", positions):
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="SELL",
                        quantity=1.0,
                        reason=f"regression value={value:.4f} < {signal_sell_threshold}",
                        tag=tag,
                        metadata=metadata,
                    )
                )

        return intents

    @staticmethod
    def _has_position_in_direction(direction: str, positions: list[PositionSnapshot]) -> bool:
        """Return True if a position exists in the given direction."""
        if direction == "BUY":
            return any(pos.quantity > 0 for pos in positions)
        return any(pos.quantity < 0 for pos in positions)

    @staticmethod
    def _close_opposing(
        new_direction: str,
        positions: list[PositionSnapshot],
        bar: OHLCVBar,
        tag: str,
        metadata: dict[str, Any],
    ) -> list[OrderIntent]:
        """Generate close orders for positions opposing the new direction."""
        intents: list[OrderIntent] = []
        for pos in positions:
            if new_direction == "BUY" and pos.quantity < 0:
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="BUY",
                        quantity=abs(pos.quantity),
                        reason="close short position",
                        tag=tag,
                        metadata=metadata,
                    )
                )
            elif new_direction == "SELL" and pos.quantity > 0:
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="SELL",
                        quantity=pos.quantity,
                        reason="close long position",
                        tag=tag,
                        metadata=metadata,
                    )
                )
        return intents


class RuleBasedAdapter(StrategyAdapter):
    """Rule-only strategy adapter converting pre-evaluated RuleSignals to OrderIntents."""

    CAPABILITY_KEY: str = "strategy_adapter"

    def __init__(self) -> None:
        self._context: AdapterContext | None = None
        self._parameter_timeline: Any = None

    def on_init(self, context: AdapterContext) -> None:
        """Store context and parameter timeline."""
        self._context = context
        self._parameter_timeline = context.parameter_timeline

    def on_prediction(
        self,
        prediction: PredictionOutput,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Rule-only adapter: predictions produce no orders."""
        return []

    def on_rule_signal(
        self,
        signal: RuleSignal,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """Translate a pre-evaluated RuleSignal into OrderIntents."""
        if self._parameter_timeline is None:
            raise ValueError("RuleBasedAdapter.on_init() must be called before on_rule_signal()")

        if signal.direction == "HOLD":
            return []

        params = self._parameter_timeline.resolve(bar.timestamp)
        min_strength = float(params.get("min_strength", 0.0))
        if signal.strength < min_strength:
            return []

        tag = "rule"
        metadata: dict[str, Any] = {
            "rule_name": signal.rule_name,
            "signal_strength": signal.strength,
        }

        intents: list[OrderIntent] = []

        # Close opposing positions first
        if signal.direction == "BUY":
            for pos in positions:
                if pos.quantity < 0:
                    intents.append(
                        OrderIntent(
                            timestamp=bar.timestamp,
                            symbol=bar.symbol,
                            direction="BUY",
                            quantity=abs(pos.quantity),
                            reason="close short position",
                            tag=tag,
                            metadata=metadata,
                        )
                    )
            if not any(pos.quantity > 0 for pos in positions):
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="BUY",
                        quantity=1.0,
                        reason=f"rule signal: {signal.rule_name} strength={signal.strength:.2f}",
                        tag=tag,
                        metadata=metadata,
                    )
                )
        elif signal.direction == "SELL":
            for pos in positions:
                if pos.quantity > 0:
                    intents.append(
                        OrderIntent(
                            timestamp=bar.timestamp,
                            symbol=bar.symbol,
                            direction="SELL",
                            quantity=pos.quantity,
                            reason="close long position",
                            tag=tag,
                            metadata=metadata,
                        )
                    )
            if not any(pos.quantity < 0 for pos in positions):
                intents.append(
                    OrderIntent(
                        timestamp=bar.timestamp,
                        symbol=bar.symbol,
                        direction="SELL",
                        quantity=1.0,
                        reason=f"rule signal: {signal.rule_name} strength={signal.strength:.2f}",
                        tag=tag,
                        metadata=metadata,
                    )
                )

        return intents

    def on_bar_without_prediction(
        self,
        bar: OHLCVBar,
        positions: list[PositionSnapshot],
        portfolio: PortfolioState,
    ) -> list[OrderIntent]:
        """No orders without a rule signal."""
        return []

    def get_optimizable_params(self) -> dict[str, list[Any]]:
        """Empty by default."""
        return {}


# Register built-in adapters
_BUILT_IN_ADAPTERS["ThresholdStrategyAdapter"] = ThresholdStrategyAdapter
_BUILT_IN_ADAPTERS["RuleBasedAdapter"] = RuleBasedAdapter
_BUILT_IN_KEYS: dict[type, set[str]] = {
    ThresholdStrategyAdapter: {"buy_threshold", "sell_threshold", "signal_buy_threshold", "signal_sell_threshold"},
    RuleBasedAdapter: {"min_strength"},
}
