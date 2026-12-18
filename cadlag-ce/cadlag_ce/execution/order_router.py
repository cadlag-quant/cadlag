# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Cadlag CE — Non-live order router for backtest, research, and sweep paths.

``OrderRouter`` is the canonical synchronous intent processor. It supports
exactly two stack shapes:

- **Platform stack**: PortfolioBook-compatible portfolio + RiskEngine + FillSimulator
- **Simplified stack**: SimplifiedPortfolio-compatible portfolio (no risk, no fill sim)

Mixed stacks (one of risk_engine/fill_simulator present but not both, or wrong
portfolio type) raise ``ValueError`` / ``TypeError`` at construction time.

Live/paper execution uses async ``OrderAdapter`` implementations; ``OrderRouter``
is never used in those paths.
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Protocol, runtime_checkable
from uuid import UUID

from cadlag_ce.core.domain import (
    CheckOrderResponse,
    FillResult,
    IntentOutcome,
    OHLCVBar,
    OrderIntent,
    OrderRecord,
    PortfolioState,
    RiskDecision,
)
from cadlag_ce.execution.risk_engine import with_reference_price

if TYPE_CHECKING:
    from datetime import datetime

__all__ = [
    "OrderRouter",
]


# ---------------------------------------------------------------------------
# Structural type declarations for duck-typed stack components
# ---------------------------------------------------------------------------


@runtime_checkable
class _PlatformPortfolioProtocol(Protocol):
    """Minimum interface OrderRouter expects from a PortfolioBook-compatible portfolio."""

    def update_price(self, symbol: str, price: float) -> None: ...

    def process_fill(self, fill: FillResult, order_intent: OrderIntent) -> None: ...

    def record_intent_outcome(self, outcome: IntentOutcome) -> None: ...

    def record_order_audit(self, record: OrderRecord) -> None: ...

    def snapshot(self, *, consume_intent_buffer: bool = True) -> PortfolioState: ...


@runtime_checkable
class _SimplifiedPortfolioProtocol(Protocol):
    """Minimum interface OrderRouter expects from a SimplifiedPortfolio-compatible portfolio."""

    def process_intent(
        self, intent: OrderIntent, bar: OHLCVBar, *, decision_time: datetime | None = None
    ) -> IntentOutcome: ...

    def record_intent_outcome(self, outcome: IntentOutcome) -> None: ...

    def record_order_audit(self, record: OrderRecord) -> None: ...


@runtime_checkable
class _RiskEngineProtocol(Protocol):
    """Minimum interface OrderRouter expects from a RiskEngine."""

    def check_order(self, intent: OrderIntent, portfolio: PortfolioState) -> CheckOrderResponse: ...


@runtime_checkable
class _FillSimulatorProtocol(Protocol):
    """Minimum interface OrderRouter expects from a FillSimulator."""

    def simulate_fill(
        self,
        intent: OrderIntent,
        current_bar: OHLCVBar,
        quantity: float | None = None,
    ) -> FillResult | None: ...


class OrderRouter:
    """Process non-live OrderIntents against the selected portfolio stack.

    Platform stack: RiskEngine → FillSimulator → PortfolioBook.
    Simplified stack: SimplifiedPortfolio.process_intent() without costs.
    Exactly two stack shapes are valid:
    - simplified: SimplifiedPortfolio-compatible portfolio, no RiskEngine, no FillSimulator
    - platform: PortfolioBook-compatible portfolio, RiskEngine, and FillSimulator together
    """

    def __init__(
        self,
        portfolio: _PlatformPortfolioProtocol | _SimplifiedPortfolioProtocol,
        risk_engine: _RiskEngineProtocol | None = None,
        fill_simulator: _FillSimulatorProtocol | None = None,
    ) -> None:
        platform_stack = risk_engine is not None or fill_simulator is not None
        if platform_stack and (risk_engine is None or fill_simulator is None):
            raise ValueError("OrderRouter platform stack requires both RiskEngine and FillSimulator")
        if platform_stack and not isinstance(portfolio, _PlatformPortfolioProtocol):
            raise TypeError("OrderRouter platform stack requires a PortfolioBook-compatible portfolio")
        if not platform_stack and not isinstance(portfolio, _SimplifiedPortfolioProtocol):
            raise TypeError("OrderRouter simplified stack requires a SimplifiedPortfolio-compatible portfolio")
        self._portfolio: _PlatformPortfolioProtocol | _SimplifiedPortfolioProtocol = portfolio
        self._risk_engine: _RiskEngineProtocol | None = risk_engine
        self._fill_simulator: _FillSimulatorProtocol | None = fill_simulator
        self._pending: deque[tuple[OrderIntent, datetime, UUID]] = deque()

    def submit(self, intent: OrderIntent, bar: OHLCVBar, snap: PortfolioState) -> IntentOutcome | None:
        """Queue a stamped market intent or resolve a limit on its decision bar."""
        version = self._strategy_version_id(intent)
        if intent.order_type == "MARKET":
            self._pending.append((intent, bar.timestamp, version))
            return None
        if self._risk_engine is None:
            assert isinstance(self._portfolio, _SimplifiedPortfolioProtocol)
            price = intent.limit_price
            if price is not None and (bar.low > price if intent.direction == "BUY" else bar.high < price):
                return self._no_fill(intent, bar.timestamp, version, "LIMIT price not crossed by current bar")
            return self._portfolio.process_intent(intent, bar)
        return self._execute_platform(intent, bar, bar.timestamp, version, snap)

    def fill_pending(self, bar: OHLCVBar) -> list[IntentOutcome]:
        """Resolve earlier decisions in sequence against the current open."""
        outcomes: list[IntentOutcome] = []
        while self._pending and self._pending[0][1] < bar.timestamp:
            intent, decision_time, version = self._pending.popleft()
            if self._risk_engine is None:
                assert isinstance(self._portfolio, _SimplifiedPortfolioProtocol)
                outcome = self._portfolio.process_intent(intent, bar, decision_time=decision_time)
            else:
                assert isinstance(self._portfolio, _PlatformPortfolioProtocol)
                self._portfolio.update_price(bar.symbol, bar.open)
                snap = self._portfolio.snapshot(consume_intent_buffer=False)
                outcome = self._execute_platform(intent, bar, decision_time, version, snap)
            outcomes.append(outcome)
        return outcomes

    def expire_pending(self) -> list[IntentOutcome]:
        """Finish the run without executing or risk-checking its final decisions."""
        outcomes: list[IntentOutcome] = []
        while self._pending:
            intent, decision_time, version = self._pending.popleft()
            outcomes.append(self._no_fill(intent, decision_time, version, "No later bar"))
        return outcomes

    def _no_fill(
        self, intent: OrderIntent, decision_time: datetime, version: UUID, reason: str, quantity: float | None = None
    ) -> IntentOutcome:
        outcome = IntentOutcome(
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            direction=intent.direction,
            quantity=intent.quantity if quantity is None else quantity,
            disposition="NO_FILL",
            reason=reason,
        )
        self._portfolio.record_intent_outcome(outcome)
        self._portfolio.record_order_audit(
            self._order_record(intent, decision_time, "EXPIRED", strategy_version_id=version, quantity=quantity)
        )
        return outcome

    def _execute_platform(
        self,
        intent: OrderIntent,
        bar: OHLCVBar,
        decision_time: datetime,
        strategy_version_id: UUID,
        snap: PortfolioState,
    ) -> IntentOutcome:
        platform_portfolio = self._portfolio
        assert isinstance(platform_portfolio, _PlatformPortfolioProtocol)
        assert self._risk_engine is not None
        reference = bar.open if intent.order_type == "MARKET" else bar.close
        check = self._risk_engine.check_order(with_reference_price(intent, reference), snap)

        if check.decision == RiskDecision.REJECTED:
            outcome = IntentOutcome(
                intent_id=intent.intent_id,
                symbol=intent.symbol,
                direction=intent.direction,
                quantity=intent.quantity,
                disposition="RISK_REJECTED",
                reason=check.reason,
            )
            platform_portfolio.record_intent_outcome(outcome)
            platform_portfolio.record_order_audit(
                self._order_record(intent, decision_time, "REJECTED", strategy_version_id=strategy_version_id)
            )
            return outcome

        assert self._fill_simulator is not None  # guaranteed by constructor validation
        fill = self._fill_simulator.simulate_fill(intent, bar, quantity=check.adjusted_quantity)

        if fill is None:
            if intent.order_type == "MARKET":
                raise RuntimeError("Market simulation returned no fill")
            return self._no_fill(
                intent,
                decision_time,
                strategy_version_id,
                "LIMIT price not crossed by current bar",
                check.adjusted_quantity,
            )

        platform_portfolio.process_fill(fill, intent)
        executable_quantity = check.adjusted_quantity
        outcome = IntentOutcome(
            intent_id=intent.intent_id,
            symbol=intent.symbol,
            direction=intent.direction,
            quantity=executable_quantity,
            disposition="RISK_REDUCED" if check.decision == RiskDecision.REDUCED else "FILLED",
            adjusted_quantity=executable_quantity if check.decision == RiskDecision.REDUCED else None,
            reason=check.reason if check.decision == RiskDecision.REDUCED else "",
            fill_price=fill.fill_price,
            order_id=fill.order_id,
        )
        platform_portfolio.record_intent_outcome(outcome)
        platform_portfolio.record_order_audit(
            self._order_record(
                intent,
                decision_time,
                "FILLED",
                strategy_version_id=strategy_version_id,
                quantity=executable_quantity,
                price=fill.fill_price,
            )
        )
        return outcome

    def _order_record(
        self,
        intent: OrderIntent,
        decision_time: datetime,
        status: str,
        *,
        strategy_version_id: UUID,
        quantity: float | None = None,
        price: float | None = None,
    ) -> OrderRecord:
        """Materialize the durable order audit DTO for a non-live intent outcome."""
        return OrderRecord(
            order_id=intent.intent_id,
            timestamp=decision_time,
            symbol=intent.symbol,
            direction=intent.direction,
            quantity=quantity if quantity is not None else intent.quantity,
            order_type=intent.order_type,
            limit_price=intent.limit_price,
            status=status,
            session_id=None,
            strategy_version_id=strategy_version_id,
            chain_id=intent.chain_id,
            tag=intent.tag,
            price=price,
            stop_loss=intent.stop_loss,
        )

    @staticmethod
    def _strategy_version_id(intent: OrderIntent) -> UUID:
        """Return the stamped strategy-version UUID required by order audit rows."""
        if intent.strategy_version is None:
            raise ValueError("OrderIntent.strategy_version is required before OrderRouter audit materialization")
        try:
            return UUID(intent.strategy_version)
        except ValueError as exc:
            raise ValueError(
                "OrderIntent.strategy_version must be a UUID string before OrderRouter audit materialization"
            ) from exc

    def process_intents(
        self,
        intents: list[OrderIntent],
        bar: OHLCVBar,
        snap: PortfolioState,
    ) -> list[IntentOutcome]:
        """Return only immediate outcomes in adapter order."""
        outcomes: list[IntentOutcome] = []
        current_snap = snap
        for intent in intents:
            outcome = self.submit(intent, bar, current_snap)
            if outcome is None:
                continue
            outcomes.append(outcome)
            if self._risk_engine is not None:
                platform_portfolio = self._portfolio
                assert isinstance(platform_portfolio, _PlatformPortfolioProtocol)
                current_snap = platform_portfolio.snapshot(consume_intent_buffer=False)
        return outcomes
