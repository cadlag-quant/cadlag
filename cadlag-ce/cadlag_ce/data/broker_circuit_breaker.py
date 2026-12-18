# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Circuit breaker for broker gateway connections."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable


class CircuitState(StrEnum):
    """States of the circuit breaker FSM."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class BrokerCircuitBreaker:
    """Reusable circuit breaker for broker connections.

    Tracks consecutive failures and trips to OPEN state after reaching
    the failure threshold. After the reset window expires, moves to
    HALF_OPEN to allow a single probe call.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        reset_seconds: int = 60,
        reconnect_delays: list[int] | None = None,
    ) -> None:
        self._failure_threshold = failure_threshold
        self._reset_seconds = reset_seconds
        self._reconnect_delays = reconnect_delays or [5, 10, 30]
        self._failure_count = 0
        self._state = CircuitState.CLOSED
        self._opened_at: float = 0.0

    def record_success(self) -> None:
        """Record a successful operation — resets failure count and closes circuit."""
        self._failure_count = 0
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Record a failed operation — increments count and may trip to OPEN."""
        self._failure_count += 1
        if self._failure_count >= self._failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()

    @property
    def is_open(self) -> bool:
        """True if the circuit is OPEN (calls should be rejected)."""
        self._check_half_open()
        return self._state == CircuitState.OPEN

    @property
    def state(self) -> CircuitState:
        """Current circuit state, accounting for timeout-based HALF_OPEN transition."""
        self._check_half_open()
        return self._state

    @property
    def failure_count(self) -> int:
        """Current consecutive failure count."""
        return self._failure_count

    async def probe(self, health_fn: Callable[[], Awaitable[bool]]) -> bool:
        """Half-open probe: attempt one health check to see if circuit can close.

        If health_fn returns True, the circuit closes. Otherwise it re-opens.
        """
        try:
            result = await health_fn()
        except Exception:
            result = False

        if result:
            self.record_success()
        else:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()
        return result

    def _check_half_open(self) -> None:
        """Transition from OPEN to HALF_OPEN if reset window has elapsed."""
        if self._state == CircuitState.OPEN:
            elapsed = time.monotonic() - self._opened_at
            if elapsed >= self._reset_seconds:
                self._state = CircuitState.HALF_OPEN
