# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Shared async pub/sub clock that synchronises bar publication with order matching."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from cadlag_ce.core.broker_types import BrokerBar


class CancelHandle:
    """Opaque handle returned by PhantomClock.subscribe().

    Calling cancel() unregisters the subscriber. Safe to call multiple times.
    """

    def __init__(self, clock: PhantomClock, key: tuple[str, int | str], handler_id: int) -> None:
        self._clock = clock
        self._key = key
        self._handler_id = handler_id
        self._cancelled = False

    def cancel(self) -> None:
        """Unsubscribe. Idempotent."""
        if not self._cancelled:
            self._cancelled = True
            self._clock._unsubscribe(self._key, self._handler_id)


class PhantomClock:
    """Async pub/sub bus keyed by ``(symbol, interval)``.

    ``stream_bars()`` in :class:`~cadlag_ce.data.phantom.data_gateway.PhantomDataGateway`
    calls :meth:`advance` for each synthesized bar.  :meth:`advance` invokes
    **all** registered handlers and awaits them to completion *before* returning,
    so the order matcher always sees bar N before ``stream_bars()`` yields it to
    its consumer.

    Handler errors are isolated: if one handler raises, the exception is
    captured and stored; other handlers still run.  After all handlers complete,
    any captured exceptions are re-raised as an ``ExceptionGroup``.

    The ``interval`` key accepts either an ``int`` (seconds) or a string
    timeframe abbreviation (``"M1"``, ``"H1"``, etc.) so callers do not need to
    normalise before subscribing.
    """

    def __init__(self) -> None:
        # Maps (symbol, interval) -> {handler_id: handler}
        self._subscribers: dict[tuple[str, int | str], dict[int, Callable[[BrokerBar], Awaitable[Any]]]] = {}
        self._next_id: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def subscribe(
        self,
        symbol: str,
        interval: int | str,
        handler: Callable[[BrokerBar], Awaitable[Any]],
    ) -> CancelHandle:
        """Register *handler* to receive every bar for ``(symbol, interval)``.

        Args:
            symbol: Instrument symbol (e.g. ``"PHANTOM_EURUSD"``).
            interval: Bar interval in seconds or as a timeframe string.
            handler: Async callable that accepts a :class:`~cadlag_ce.core.broker_types.BrokerBar`.

        Returns:
            A :class:`CancelHandle` whose :meth:`~CancelHandle.cancel` method
            removes this subscription.
        """
        key = (symbol, interval)
        if key not in self._subscribers:
            self._subscribers[key] = {}
        handler_id = self._next_id
        self._next_id += 1
        self._subscribers[key][handler_id] = handler
        return CancelHandle(self, key, handler_id)

    async def advance(self, symbol: str, interval: int | str, bar: BrokerBar) -> None:
        """Publish *bar* to all subscribers of ``(symbol, interval)``.

        Awaits every handler sequentially before returning.  This guarantees
        that any code awaiting ``advance()`` (e.g. ``stream_bars()``) proceeds
        only after all handlers have processed the bar.

        Exceptions in individual handlers are collected and re-raised as an
        :exc:`ExceptionGroup` after all handlers have run, so a single failing
        handler does not prevent others from receiving the bar.

        Args:
            symbol: Instrument symbol.
            interval: Bar interval (same type used during :meth:`subscribe`).
            bar: The synthesized :class:`~cadlag_ce.core.broker_types.BrokerBar`.
        """
        key = (symbol, interval)
        handlers = dict(self._subscribers.get(key, {}))  # snapshot to tolerate cancel-during-advance
        errors: list[Exception] = []
        for handler in handlers.values():
            try:
                await handler(bar)
            except Exception as exc:
                errors.append(exc)
        # Also dispatch to wildcard "*" subscribers so the order gateway receives
        # bars regardless of which interval the data gateway publishes.
        wildcard_key = (symbol, "*")
        wildcard_handlers = dict(self._subscribers.get(wildcard_key, {}))
        for handler in wildcard_handlers.values():
            try:
                await handler(bar)
            except Exception as exc:
                errors.append(exc)
        if errors:
            raise ExceptionGroup("PhantomClock handler errors", errors)

    def subscriber_count(self, symbol: str, interval: int | str) -> int:
        """Return the number of active subscribers for ``(symbol, interval)``."""
        return len(self._subscribers.get((symbol, interval), {}))

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _unsubscribe(self, key: tuple[str, int | str], handler_id: int) -> None:
        """Remove a single subscriber by id. Called by CancelHandle."""
        subscribers = self._subscribers.get(key)
        if subscribers is not None:
            subscribers.pop(handler_id, None)
            if not subscribers:
                del self._subscribers[key]
