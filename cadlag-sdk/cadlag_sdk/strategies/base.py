# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Base class for Cadlag trading strategies.

Strategies are prediction-centric: they receive a prediction (or a rule
signal) from the execution engine and return :class:`OrderIntent` objects.

:class:`BaseStrategy` implements the engine's strategy-adapter hooks using only
SDK types, so a strategy written against it needs no platform import. The
platform converts the returned :class:`OrderIntent` objects when it loads the
class. Concrete strategies implement :meth:`BaseStrategy.on_prediction` and the
metadata class methods; every other hook has a no-op default.
"""





from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime  # noqa: TC003  # kept at runtime so the dataclass hints resolve
from typing import Any


@dataclass(frozen=True)
class OrderIntent:
    """An order a strategy asks the execution engine to place.

    The platform converts it to its own order intent when it loads the
    strategy. The platform sets the intent identifier, the strategy version
    and the chain identifier, so none of them is a field here.

    An intent places one order and nothing more: it carries no take-profit or
    other exit level, and a field it does not list is refused when the intent
    is built. To close a position, return an intent that does.

    A ``"LIMIT"`` order whose price the bar's range does not reach lasts one
    bar in a backtest and on paper, then lapses. Live, the order is sent to
    the broker, where it rests until it fills or is cancelled.

    Attributes:
        timestamp: Timestamp of the bar the decision belongs to.
        symbol: Instrument symbol; must match the bar's symbol.
        direction: ``"BUY"`` or ``"SELL"``.
        quantity: Order size in units of the instrument, never lots or
            contracts; must be greater than zero.
        tag: Source tag: ``"rule"`` or ``"ml:<model_set_key>"``.
        order_type: ``"MARKET"`` (default) or ``"LIMIT"``.
        limit_price: Limit price for a ``"LIMIT"`` order.
        reason: Short audit text explaining the order.
        stop_loss: A price that sizes the order, not an order: the per-trade
            risk rule reduces the quantity so that a move from the price the
            order is valued at (its limit price, or for a ``"MARKET"`` order
            the close of the bar it was decided on) to this price would lose
            at most the risk profile's ``risk_per_trade`` fraction of equity.
            It places no order, closes no position and is sent to no broker.
            When set, it must be a finite price above zero; leave it ``None``
            for no sizing price.
        metadata: Opaque trace data.
    """

    timestamp: datetime
    symbol: str
    direction: str
    quantity: float
    tag: str
    order_type: str = "MARKET"
    limit_price: float | None = None
    reason: str = ""
    stop_loss: float | None = None
    metadata: dict[str, Any] | None = None


class BaseStrategy(ABC):
    """Abstract base class for Cadlag trading strategies.

    Concrete strategies must implement :meth:`on_prediction`,
    :meth:`get_default_params`, :meth:`get_strategy_info`, and
    :meth:`validate_params`.

    The other hooks (:meth:`on_init`, :meth:`on_rule_signal`,
    :meth:`on_bar_without_prediction` and :meth:`get_optimizable_params`) have
    sensible defaults and may be overridden as needed. ``on_init`` stores the
    platform context on ``self.context``; ``self.context.get_params(timestamp)``
    returns the strategy parameters in force at a bar.
    """

    CAPABILITY_KEY: str = "strategy_adapter"

    #: Platform context stored by :meth:`on_init`; ``None`` before the run starts.
    context: Any = None

    # ------------------------------------------------------------------
    # Abstract — must implement
    # ------------------------------------------------------------------

    @abstractmethod
    def on_prediction(
        self,
        prediction: Any,
        bar: Any,
        positions: list[Any],
        portfolio: Any,
    ) -> list[OrderIntent]:
        """React to a model prediction and generate order intents.

        Args:
            prediction: Prediction from the execution engine.
            bar: Current OHLCV bar.
            positions: Open position snapshots.
            portfolio: Read-only portfolio state.

        Returns:
            List of :class:`OrderIntent` objects (may be empty).
        """

    @classmethod
    @abstractmethod
    def get_default_params(cls) -> dict[str, Any]:
        """Return the default parameter set for this strategy.

        Returns:
            Dict mapping parameter names to their default values.
        """

    @classmethod
    @abstractmethod
    def get_strategy_info(cls) -> dict[str, Any]:
        """Return metadata describing this strategy.

        Returns:
            Dict with at least ``"name"``, ``"version"``, and
            ``"description"`` keys.
        """

    @classmethod
    @abstractmethod
    def validate_params(cls, params: dict[str, Any]) -> bool:
        """Verify that *params* are valid for this strategy.

        Args:
            params: Parameter dict to validate.

        Returns:
            ``True`` if the parameters are valid; ``False`` otherwise.
        """

    # ------------------------------------------------------------------
    # Optional hooks — sensible defaults
    # ------------------------------------------------------------------

    def on_init(self, context: Any) -> None:
        """Receive the platform context once, before the first bar.

        The default stores it on ``self.context``. Override to prepare state,
        and call ``super().on_init(context)`` to keep the stored context.

        Args:
            context: Platform context with ``symbol``, ``timeframes``,
                ``initial_cash`` and ``get_params(timestamp)``.
        """
        self.context = context

    def on_rule_signal(
        self,
        signal: Any,
        bar: Any,
        positions: list[Any],
        portfolio: Any,
    ) -> list[OrderIntent]:
        """React to an already-evaluated rule signal (no model prediction).

        Override to generate order intents from rule-based conditions.

        Args:
            signal: Rule signal with ``direction``, ``strength`` and
                ``rule_name``.
            bar: Current OHLCV bar.
            positions: Open position snapshots.
            portfolio: Read-only portfolio state.

        Returns:
            List of :class:`OrderIntent` objects.  Default: empty list.
        """
        return []

    def on_bar_without_prediction(
        self,
        bar: Any,
        positions: list[Any],
        portfolio: Any,
    ) -> list[OrderIntent]:
        """Called when a bar arrives but no prediction is available.

        Override to implement fallback logic (for example, closing a position).
        Orders returned here must not open new positions.

        Args:
            bar: Current OHLCV bar.
            positions: Open position snapshots.
            portfolio: Read-only portfolio state.

        Returns:
            List of :class:`OrderIntent` objects.  Default: empty list.
        """
        return []

    @classmethod
    def get_optimizable_params(cls) -> dict[str, list[Any]]:
        """Return parameter ranges eligible for optimisation.

        Override to declare which parameters the sweep engine may vary and
        their search ranges.

        Returns:
            Dict mapping parameter names to lists of candidate values.
            Default: empty dict (no optimisable parameters).
        """
        return {}
