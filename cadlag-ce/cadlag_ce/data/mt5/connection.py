# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""MT5 broker connection with priority lanes and circuit breaker integration."""

from __future__ import annotations

import asyncio
import contextlib
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from cadlag_ce.core.exceptions import BrokerCircuitOpenError, BrokerConnectionError, BrokerError
from cadlag_ce.data.broker_circuit_breaker import BrokerCircuitBreaker

if TYPE_CHECKING:
    from cadlag_ce.data.mt5.bridge_client import MT5BridgeClient


class RequestPriority(StrEnum):
    """Priority levels for MT5 bridge requests.

    HIGH requests (orders, positions) are processed before MEDIUM (health,
    prices) which are processed before LOW (historical bars, backfill).
    """

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


_PRIORITY_RANK: dict[RequestPriority, int] = {
    RequestPriority.HIGH: 0,
    RequestPriority.MEDIUM: 1,
    RequestPriority.LOW: 2,
}


class _PendingRequest:
    """Priority queue item carrying method call context and completion future."""

    __slots__ = ("future", "kwargs", "method", "rank", "seq")

    def __init__(
        self,
        rank: int,
        seq: int,
        method: str,
        kwargs: dict[str, Any],
        future: asyncio.Future[Any],
    ) -> None:
        self.rank = rank
        self.seq = seq
        self.method = method
        self.kwargs = kwargs
        self.future = future

    def __lt__(self, other: _PendingRequest) -> bool:
        return (self.rank, self.seq) < (other.rank, other.seq)

    def __le__(self, other: _PendingRequest) -> bool:
        return (self.rank, self.seq) <= (other.rank, other.seq)


class MT5BrokerConnection:
    """Shared transport coordinator with priority lanes and circuit breaker.

    HIGH-priority requests (order submission, position queries) bypass the
    serialised queue and execute concurrently so that long-running LOW-priority
    historical-bar fetches can never starve them.  MEDIUM and LOW requests are
    serialised through a priority queue so that an in-flight MEDIUM does not
    indefinitely delay a queued LOW.
    """

    def __init__(
        self,
        bridge_client: MT5BridgeClient,
        circuit_breaker: BrokerCircuitBreaker | None = None,
    ) -> None:
        self._client = bridge_client
        self._circuit_breaker = circuit_breaker or BrokerCircuitBreaker()
        self._queue: asyncio.PriorityQueue[_PendingRequest] = asyncio.PriorityQueue()
        self._seq: int = 0
        self._worker_task: asyncio.Task[None] | None = None

    async def connect(self) -> None:
        """Start the MEDIUM/LOW queue worker task (idempotent)."""
        if self._worker_task is not None and not self._worker_task.done():
            return  # Already running - caller is safe to call connect() again
        # Re-create the queue so it binds to the *current* event loop.
        # The queue created in __init__ may be bound to a stale loop if
        # connect() is called from a different async context.
        self._queue = asyncio.PriorityQueue()
        loop = asyncio.get_running_loop()
        self._worker_task = loop.create_task(self._run_worker())

    async def disconnect(self) -> None:
        """Stop the worker and drain queued items.

        Does NOT close the underlying bridge client — the connection can be
        re-established by calling :meth:`connect` again.  Call :meth:`close`
        for permanent shutdown.
        """
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._worker_task
            self._worker_task = None
        # Drain any queued-but-unstarted items
        while not self._queue.empty():
            try:
                item = self._queue.get_nowait()
                if not item.future.done():
                    item.future.cancel()
            except asyncio.QueueEmpty:
                break

    async def close(self) -> None:
        """Permanently shut down: stop worker and close the HTTP client."""
        await self.disconnect()
        await self._client.close()

    async def health_check(self) -> bool:
        """Probe the MT5 bridge for connectivity. Returns True if connected."""
        try:
            result: dict[str, Any] = await self.request("health", priority=RequestPriority.MEDIUM)
            return bool(result.get("connected", False))
        except Exception:
            return False

    async def request(
        self,
        method: str,
        priority: RequestPriority = RequestPriority.MEDIUM,
        **kwargs: Any,
    ) -> Any:
        """Submit a bridge request and await its result.

        HIGH-priority requests are dispatched immediately (bypassing the queue),
        so they proceed concurrently even when a LOW historical fetch is in flight.
        MEDIUM and LOW requests are serialised through the priority queue.

        Raises BrokerCircuitOpenError immediately if the circuit is open.
        """
        if self._circuit_breaker.is_open:
            raise BrokerCircuitOpenError("Circuit breaker open for MT5 — requests rejected")
        if priority == RequestPriority.HIGH:
            # Bypass the queue — execute directly so order-critical calls are
            # never blocked behind an in-flight LOW historical request.
            try:
                result = await self._dispatch(method, kwargs)
                self._circuit_breaker.record_success()
                return result
            except Exception:
                self._circuit_breaker.record_failure()
                raise
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        rank = _PRIORITY_RANK.get(priority, 1)
        self._seq += 1
        item = _PendingRequest(
            rank=rank,
            seq=self._seq,
            method=method,
            kwargs=kwargs,
            future=future,
        )
        await self._queue.put(item)
        return await future

    async def _run_worker(self) -> None:
        """Process MEDIUM/LOW items from the priority queue in priority order."""
        while True:
            item = await self._queue.get()
            try:
                result = await self._dispatch(item.method, item.kwargs)
                self._circuit_breaker.record_success()
                if not item.future.done():
                    item.future.set_result(result)
            except asyncio.CancelledError:
                if not item.future.done():
                    item.future.cancel()
                raise
            except Exception as exc:
                self._circuit_breaker.record_failure()
                if not item.future.done():
                    item.future.set_exception(exc)

    async def _dispatch(self, method: str, kwargs: dict[str, Any]) -> Any:
        """Invoke the named MT5BridgeClient method with the given keyword arguments.

        Translates bridge-specific exceptions into broker-agnostic BrokerError
        subtypes so gateway consumers never see MT5BridgeError directly.
        """

        from cadlag_ce.data.mt5.bridge_client import (
            MT5BridgeConnectionError,
            MT5BridgeError,
            MT5BridgeTimeoutError,
        )

        handler = getattr(self._client, method)
        try:
            return await handler(**kwargs)
        except (MT5BridgeConnectionError, MT5BridgeTimeoutError) as exc:
            raise BrokerConnectionError(str(exc)) from exc
        except MT5BridgeError as exc:
            raise BrokerError(str(exc)) from exc
