# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Cadlag CE — Deterministic risk checks for non-live order intents."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.domain import (
    CheckOrderResponse,
    OrderIntent,
    PortfolioState,
    PositionSnapshot,
    RiskDecision,
)

if TYPE_CHECKING:
    from cadlag_ce.registry.risk_policy import RiskProfile

__all__ = [
    "MaxDrawdownRule",
    "MaxPositionCountRule",
    "MaxSymbolExposureRule",
    "RiskEngine",
    "RiskPerTradeRule",
    "resolve_custom_rule",
    "with_reference_price",
]

_REFERENCE_PRICE_KEY = "risk_reference_price"


def with_reference_price(intent: OrderIntent, price: float) -> OrderIntent:
    """Return a copy of ``intent`` that carries ``price`` as the reference price the risk rules value it at.

    The copy is for the risk check alone. A price the intent's own metadata already holds under that key is replaced.
    """
    return intent.model_copy(update={"metadata": {**(intent.metadata or {}), _REFERENCE_PRICE_KEY: price}})


def _reference_price(intent: OrderIntent) -> float | None:
    """Return the price an order is valued at: a LIMIT order's limit price, else the reference price its caller supplied.

    A MARKET order has no limit price to value it at, so one it happens to carry is not read. A price that is not a
    finite number above zero is no price.
    """
    price: Any = None
    if intent.order_type == "LIMIT":
        price = intent.limit_price
    elif intent.metadata is not None:
        price = intent.metadata.get(_REFERENCE_PRICE_KEY)
    if isinstance(price, int | float) and math.isfinite(price) and price > 0.0:
        return float(price)
    return None


@dataclass
class _RuleResult:
    decision: RiskDecision
    adjusted_quantity: float
    reason: str
    violated_rule: str


def _same_bucket(intent: OrderIntent, position: PositionSnapshot) -> bool:
    return (
        position.symbol == intent.symbol
        and position.strategy_version == intent.strategy_version
        and position.chain_id == intent.chain_id
        and position.tag == intent.tag
    )


def _signed_order_quantity(intent: OrderIntent) -> float:
    return intent.quantity if intent.direction == "BUY" else -intent.quantity


def _opposes_position(held: float, order_delta: float) -> bool:
    return held < 0.0 < order_delta or order_delta < 0.0 < held


def _is_pure_reduction(held: float, order_delta: float) -> bool:
    return _opposes_position(held, order_delta) and abs(order_delta) <= abs(held)


class MaxPositionCountRule:
    """Reject new opening intents when open position count is at or above the limit."""

    def check(self, intent: OrderIntent, portfolio: PortfolioState, risk_profile: RiskProfile) -> _RuleResult:
        open_positions = [p for p in portfolio.positions if p.quantity != 0]
        if len(open_positions) >= risk_profile.max_position_count and not any(
            _same_bucket(intent, position) for position in open_positions
        ):
            return _RuleResult(
                decision=RiskDecision.REJECTED,
                adjusted_quantity=0.0,
                reason=f"Max position count ({risk_profile.max_position_count}) reached",
                violated_rule="MaxPositionCountRule",
            )
        return _RuleResult(
            decision=RiskDecision.APPROVED,
            adjusted_quantity=intent.quantity,
            reason="",
            violated_rule="",
        )


class MaxDrawdownRule:
    """Above the drawdown limit, allow only the part that closes or reduces the intent's own position."""

    def check(
        self,
        intent: OrderIntent,
        portfolio: PortfolioState,
        risk_profile: RiskProfile,
        initial_equity: float,
    ) -> _RuleResult:
        drawdown = max(0.0, (initial_equity - portfolio.equity) / initial_equity)
        if drawdown > risk_profile.max_drawdown:
            held = sum(position.quantity for position in portfolio.positions if _same_bucket(intent, position))
            order_delta = _signed_order_quantity(intent)
            if not _is_pure_reduction(held, order_delta):
                reason = f"Drawdown {drawdown:.4f} exceeds limit {risk_profile.max_drawdown}"
                if _opposes_position(held, order_delta):
                    return _RuleResult(
                        decision=RiskDecision.REDUCED,
                        adjusted_quantity=abs(held),
                        reason=f"{reason}. Capped quantity at {abs(held)} to prevent a reversal",
                        violated_rule="MaxDrawdownRule",
                    )
                return _RuleResult(
                    decision=RiskDecision.REJECTED,
                    adjusted_quantity=0.0,
                    reason=reason,
                    violated_rule="MaxDrawdownRule",
                )
        return _RuleResult(
            decision=RiskDecision.APPROVED,
            adjusted_quantity=intent.quantity,
            reason="",
            violated_rule="",
        )


class MaxSymbolExposureRule:
    """Reduce or reject when projected symbol exposure exceeds the limit."""

    def check(self, intent: OrderIntent, portfolio: PortfolioState, risk_profile: RiskProfile) -> _RuleResult:
        reference_price = _reference_price(intent)
        if reference_price is None:
            return _RuleResult(
                decision=RiskDecision.REJECTED,
                adjusted_quantity=0.0,
                reason="No reference price to project the symbol exposure",
                violated_rule="MaxSymbolExposureRule",
            )

        unchanged_notional = 0.0
        matching_signed_quantity = 0.0
        matching_notional = 0.0
        for position in portfolio.positions:
            if position.symbol != intent.symbol:
                continue
            position_notional = abs(position.quantity) * position.avg_entry_price
            if _same_bucket(intent, position):
                matching_signed_quantity += position.quantity
                matching_notional += position_notional
            else:
                unchanged_notional += position_notional

        order_delta = _signed_order_quantity(intent)
        current_symbol_notional = unchanged_notional + matching_notional
        projected_matching_notional = self._project_bucket_notional(
            existing_signed_quantity=matching_signed_quantity,
            existing_notional=matching_notional,
            order_delta=order_delta,
            reference_price=reference_price,
        )
        projected_notional = unchanged_notional + projected_matching_notional
        max_notional = risk_profile.max_exposure_symbol * portfolio.equity

        if projected_notional <= max_notional:
            return _RuleResult(
                decision=RiskDecision.APPROVED,
                adjusted_quantity=intent.quantity,
                reason="",
                violated_rule="",
            )

        if _is_pure_reduction(matching_signed_quantity, order_delta) and projected_notional < current_symbol_notional:
            return _RuleResult(
                decision=RiskDecision.APPROVED,
                adjusted_quantity=intent.quantity,
                reason="",
                violated_rule="",
            )

        allowed_quantity = self._max_allowed_quantity(
            intent=intent,
            matching_signed_quantity=matching_signed_quantity,
            matching_notional=matching_notional,
            unchanged_notional=unchanged_notional,
            max_notional=max_notional,
            reference_price=reference_price,
        )
        if allowed_quantity <= 0.0:
            return _RuleResult(
                decision=RiskDecision.REJECTED,
                adjusted_quantity=0.0,
                reason=f"Symbol exposure would exceed {risk_profile.max_exposure_symbol * 100:.1f}% of equity",
                violated_rule="MaxSymbolExposureRule",
            )
        return _RuleResult(
            decision=RiskDecision.REDUCED,
            adjusted_quantity=allowed_quantity,
            reason=f"Reduced by MaxSymbolExposureRule to {allowed_quantity:.6f}",
            violated_rule="MaxSymbolExposureRule",
        )

    @classmethod
    def _project_bucket_notional(
        cls,
        *,
        existing_signed_quantity: float,
        existing_notional: float,
        order_delta: float,
        reference_price: float,
    ) -> float:
        if existing_signed_quantity == 0.0:
            return abs(order_delta) * reference_price
        if order_delta == 0.0:
            return existing_notional
        if existing_signed_quantity * order_delta > 0.0:
            return existing_notional + abs(order_delta) * reference_price

        closed_quantity = min(abs(existing_signed_quantity), abs(order_delta))
        residual_existing_quantity = abs(existing_signed_quantity) - closed_quantity
        residual_order_quantity = abs(order_delta) - closed_quantity
        existing_unit_notional = cls._unit_notional(existing_signed_quantity, existing_notional, reference_price)
        return residual_existing_quantity * existing_unit_notional + residual_order_quantity * reference_price

    @staticmethod
    def _max_allowed_quantity(
        *,
        intent: OrderIntent,
        matching_signed_quantity: float,
        matching_notional: float,
        unchanged_notional: float,
        max_notional: float,
        reference_price: float,
    ) -> float:
        order_delta = _signed_order_quantity(intent)
        if _opposes_position(matching_signed_quantity, order_delta):
            close_quantity = min(abs(matching_signed_quantity), intent.quantity)
            residual_capacity = max_notional - unchanged_notional
            if residual_capacity <= 0.0:
                return close_quantity
            return min(intent.quantity, close_quantity + residual_capacity / reference_price)

        current_notional = unchanged_notional + matching_notional
        capacity = max_notional - current_notional
        if capacity <= 0.0:
            return 0.0
        return min(intent.quantity, capacity / reference_price)

    @staticmethod
    def _unit_notional(existing_signed_quantity: float, existing_notional: float, reference_price: float) -> float:
        if existing_signed_quantity == 0.0:
            return reference_price
        return existing_notional / abs(existing_signed_quantity)


class RiskPerTradeRule:
    """Reduce quantity so that per-trade risk does not exceed the limit."""

    def check(self, intent: OrderIntent, portfolio: PortfolioState, risk_profile: RiskProfile) -> _RuleResult:
        if intent.stop_loss is None:
            return _RuleResult(
                decision=RiskDecision.APPROVED,
                adjusted_quantity=intent.quantity,
                reason="",
                violated_rule="",
            )

        reference_price = _reference_price(intent)
        if reference_price is None:
            return _RuleResult(
                decision=RiskDecision.REJECTED,
                adjusted_quantity=0.0,
                reason="No reference price to size the order to the per-trade risk",
                violated_rule="RiskPerTradeRule",
            )

        per_unit_risk = abs(reference_price - intent.stop_loss)
        if per_unit_risk == 0.0:
            return _RuleResult(
                decision=RiskDecision.APPROVED,
                adjusted_quantity=intent.quantity,
                reason="",
                violated_rule="",
            )

        max_risk_amount = risk_profile.risk_per_trade * portfolio.equity
        max_allowed_quantity = max_risk_amount / per_unit_risk

        if max_allowed_quantity < intent.quantity:
            return _RuleResult(
                decision=RiskDecision.REDUCED,
                adjusted_quantity=max_allowed_quantity,
                reason=f"Reduced by RiskPerTradeRule to {max_allowed_quantity:.6f}",
                violated_rule="RiskPerTradeRule",
            )
        return _RuleResult(
            decision=RiskDecision.APPROVED,
            adjusted_quantity=intent.quantity,
            reason="",
            violated_rule="",
        )


def resolve_custom_rule(rule_name: str, rule_config: dict[str, Any]) -> Any:
    """Resolve a custom rule by name.

    Raises ValueError when the rule name is not recognized.
    """
    raise ValueError(f"Unrecognized custom rule: {rule_name!r} (config: {rule_config})")


class RiskEngine:
    """Deterministic risk evaluation for OrderIntent objects.

    Rules are evaluated sequentially. Rejection short-circuits.
    Multiple reductions use the most restrictive (smallest) quantity.
    """

    def __init__(self, risk_profile: RiskProfile, initial_equity: float) -> None:
        self.risk_profile = risk_profile
        self.initial_equity = initial_equity
        self._position_count_rule = MaxPositionCountRule()
        self._drawdown_rule = MaxDrawdownRule()
        self._exposure_rule = MaxSymbolExposureRule()
        self._risk_per_trade_rule = RiskPerTradeRule()

    def check_order(self, intent: OrderIntent, portfolio: PortfolioState) -> CheckOrderResponse:
        """Evaluate an OrderIntent against the risk profile.

        Returns a CheckOrderResponse with APPROVED, REJECTED, or REDUCED decision.
        """
        rules = [
            self._position_count_rule.check(intent, portfolio, self.risk_profile),
            self._drawdown_rule.check(intent, portfolio, self.risk_profile, self.initial_equity),
            self._exposure_rule.check(intent, portfolio, self.risk_profile),
            self._risk_per_trade_rule.check(intent, portfolio, self.risk_profile),
        ]

        # CE does not support custom rules; their presence is an error.
        if self.risk_profile.custom_rules:
            first_name = next(iter(self.risk_profile.custom_rules))
            first_config = self.risk_profile.custom_rules[first_name]
            resolve_custom_rule(first_name, first_config)

        violated_rules: list[str] = []
        min_quantity = intent.quantity
        final_decision = RiskDecision.APPROVED
        reasons: list[str] = []

        for result in rules:
            if result.decision == RiskDecision.REJECTED:
                return CheckOrderResponse(
                    decision=RiskDecision.REJECTED,
                    original_quantity=intent.quantity,
                    adjusted_quantity=0.0,
                    reason=result.reason,
                    violated_rules=[result.violated_rule, *violated_rules],
                )
            if result.decision == RiskDecision.REDUCED:
                final_decision = RiskDecision.REDUCED
                min_quantity = min(min_quantity, result.adjusted_quantity)
                violated_rules.append(result.violated_rule)
                reasons.append(result.reason)

        if final_decision == RiskDecision.REDUCED:
            return CheckOrderResponse(
                decision=RiskDecision.REDUCED,
                original_quantity=intent.quantity,
                adjusted_quantity=min_quantity,
                reason="; ".join(reasons),
                violated_rules=violated_rules,
            )

        return CheckOrderResponse(
            decision=RiskDecision.APPROVED,
            original_quantity=intent.quantity,
            adjusted_quantity=intent.quantity,
            reason="",
            violated_rules=[],
        )
