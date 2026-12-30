# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.





"""
Cadlag CE — Order Finite State Machine

Formal OrderStateMachine with transition table, validation,
InvalidTransitionError, and audit callback support.

Status strings match the check constraint of the orders table:
  PENDING, UNRESOLVED, SUBMITTED, PARTIALLY_FILLED, FILLED, CANCELLED, REJECTED, EXPIRED
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

import structlog

log = structlog.get_logger()

__all__ = [
    "ALL_STATES",
    "IN_DOUBT_STATES",
    "TERMINAL_STATES",
    "VALID_TRANSITIONS",
    "WORKING_STATES",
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
    UNRESOLVED = "UNRESOLVED"


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------

VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    OrderStatus.PENDING: frozenset(
        {
            OrderStatus.SUBMITTED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
            OrderStatus.UNRESOLVED,
        }
    ),
    OrderStatus.UNRESOLVED: frozenset(
        {
            OrderStatus.SUBMITTED,
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
        }
    ),
    OrderStatus.SUBMITTED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.REJECTED,
            OrderStatus.UNRESOLVED,
        }
    ),
    # A further part fill that leaves a remainder is the one listed move that keeps the state.
    OrderStatus.PARTIALLY_FILLED: frozenset(
        {
            OrderStatus.PARTIALLY_FILLED,
            OrderStatus.FILLED,
            OrderStatus.CANCELLED,
            OrderStatus.EXPIRED,
            OrderStatus.UNRESOLVED,
        }
    ),
    # Final states. A cancelled order becomes filled only as a late fill, which the caller has to say.
    OrderStatus.CANCELLED: frozenset({OrderStatus.FILLED}),
    OrderStatus.FILLED: frozenset(),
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

# The orders that work at the broker.
WORKING_STATES: frozenset[str] = frozenset({OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED})

# Not final, and not known to work at the broker: the orders that the broker has to be asked about.
IN_DOUBT_STATES: frozenset[str] = frozenset({OrderStatus.PENDING, OrderStatus.UNRESOLVED})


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
        *,
        late_fill: bool = False,
    ) -> str:
        """Apply a state transition and return the new state.

        Raises InvalidTransitionError if the transition is not allowed:
        an unknown current state, or a target that VALID_TRANSITIONS does
        not list for it. CANCELLED moves to FILLED only with ``late_fill``,
        when the order's fills reached its quantity before the cancel took
        effect.

        Invokes audit_callback(order_id, current, target) when provided.
        """
        if not self.validate_transition(current, target, late_fill=late_fill):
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

    def validate_transition(self, current: str, target: str, *, late_fill: bool = False) -> bool:
        """Return True if ``transition()`` with the same arguments would succeed."""
        if current == OrderStatus.CANCELLED and not late_fill:
            return False
        return target in VALID_TRANSITIONS.get(current, frozenset())
