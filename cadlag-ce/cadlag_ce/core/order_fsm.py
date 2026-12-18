# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.





"""
Cadlag CE — Order Finite State Machine

Formal OrderStateMachine with transition table, validation,
InvalidTransitionError, and audit callback support.

Status strings match the DDL CHECK constraint in the initial migration:
  PENDING, SUBMITTED, FILLED, CANCELLED, REJECTED, EXPIRED, PARTIALLY_FILLED
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

import structlog

log = structlog.get_logger()

__all__ = [
    "TERMINAL_STATES",
    "VALID_TRANSITIONS",
    "InvalidTransitionError",
    "OrderStateMachine",
    "OrderStatus",
]

# ---------------------------------------------------------------------------
# State constants (match DDL CHECK constraint)
# ---------------------------------------------------------------------------


class OrderStatus:
    """String constants for order status values matching DDL CHECK constraints."""

    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    OrderStatus.PENDING: frozenset({OrderStatus.SUBMITTED, OrderStatus.REJECTED}),
    OrderStatus.SUBMITTED: frozenset(
        {
            OrderStatus.FILLED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
        }
    ),
    OrderStatus.PARTIALLY_FILLED: frozenset({OrderStatus.FILLED, OrderStatus.CANCELLED}),
    # Terminal states — no outgoing transitions
    OrderStatus.FILLED: frozenset(),
    OrderStatus.CANCELLED: frozenset(),
    OrderStatus.REJECTED: frozenset(),
    OrderStatus.EXPIRED: frozenset(),
}

TERMINAL_STATES: frozenset[str] = frozenset(
    {
        OrderStatus.FILLED,
        OrderStatus.CANCELLED,
        OrderStatus.REJECTED,
        OrderStatus.EXPIRED,
    }
)

ALL_STATES: frozenset[str] = frozenset(VALID_TRANSITIONS.keys())


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class InvalidTransitionError(Exception):
    """Raised when a state transition is not permitted by the FSM."""

    def __init__(self, order_id: str, current: str, target: str) -> None:
        self.order_id = order_id
        self.current = current
        self.target = target
        super().__init__(f"Order {order_id}: invalid transition {current!r} → {target!r}")


# ---------------------------------------------------------------------------
# OrderStateMachine — implements OrderFSM Protocol
# ---------------------------------------------------------------------------



class OrderStateMachine:
    """Enforces the Order FSM transition rules.

    Stateless — callers supply the current
    state on each call, and the machine returns or raises as appropriate.
    """

    CAPABILITY_KEY: str = "order_fsm"

    def transition(
        self,
        current: str,
        target: str,
        order_id: str,
        audit_callback: Callable[[str, str, str], None] | None = None,
    ) -> str:
        """Apply a state transition and return the new state.

        Raises InvalidTransitionError if the transition is not allowed
        (invalid current state, target not in VALID_TRANSITIONS[current],
        or current is a terminal state).

        Invokes audit_callback(order_id, current, target) when provided.
        """
        if current not in VALID_TRANSITIONS:
            raise InvalidTransitionError(order_id, current, target)

        allowed = VALID_TRANSITIONS[current]
        if target not in allowed:
            raise InvalidTransitionError(order_id, current, target)

        log.info(
            "order.fsm.transition",
            order_id=order_id,
            from_state=current,
            to_state=target,
        )

        if audit_callback is not None:
            audit_callback(order_id, current, target)

        return target

    def is_terminal(self, state: str) -> bool:
        """Return True if state is a terminal FSM state."""
        return state in TERMINAL_STATES

    def validate_transition(self, current: str, target: str) -> bool:
        """Return True if the transition from current → target is allowed."""
        if current not in VALID_TRANSITIONS:
            return False
        return target in VALID_TRANSITIONS[current]
