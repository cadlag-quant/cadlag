# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""PostgreSQL advisory locks that order every writer of the OHLCV tiers."""

from __future__ import annotations

import asyncio
import hashlib
import math
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, Final, Literal, TypeVar

import asyncpg
import structlog

from cadlag_ce.core.exceptions import ConflictError

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Mapping

log = structlog.get_logger("data")

_T = TypeVar("_T")

LockMode = Literal["shared", "exclusive"]
OhlcvLockHolder = Literal["ingest", "freeze", "resync", "purge-questdb", "compact-ohlcv"]

# The interval-lock mode and the (symbol, interval)-lock mode of each holder; None takes no lock of that key.

HOLDER_MODES: Final[Mapping[OhlcvLockHolder, tuple[LockMode | None, LockMode | None]]] = {
    "ingest": ("shared", "exclusive"),
    "freeze": (None, "shared"),
    "resync": ("shared", "exclusive"),
    "purge-questdb": ("exclusive", None),
    "compact-ohlcv": (None, "exclusive"),
}

# One namespace int per key kind, so no OHLCV key is another feature's advisory key. A key is a pair of
# 32-bit ints: the namespace and a hash of the name.
_INTERVAL_NAMESPACE: Final = 0x4F484C49
_SYMBOL_INTERVAL_NAMESPACE: Final = 0x4F484C53

_LOCK_FUNCTIONS: Final[Mapping[LockMode, tuple[str, str, str]]] = {
    "shared": ("pg_advisory_lock_shared", "pg_try_advisory_lock_shared", "pg_advisory_unlock_shared"),
    "exclusive": ("pg_advisory_lock", "pg_try_advisory_lock", "pg_advisory_unlock"),
}


def _name_hash(name: str) -> int:
    """A signed 32-bit hash of a name that is the same in every process."""
    return int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:4], "big", signed=True)


def interval_lock_key(interval: str) -> tuple[int, int]:
    """The advisory key of the interval lock."""
    return _INTERVAL_NAMESPACE, _name_hash(interval)


def symbol_interval_lock_key(symbol: str, interval: str) -> tuple[int, int]:
    """The advisory key of the ``(symbol, interval)`` lock."""
    return _SYMBOL_INTERVAL_NAMESPACE, _name_hash(f"{symbol}\x00{interval}")


def _busy(holder: str, symbol: str | None, interval: str, wait: bool, wait_seconds: float) -> ConflictError:
    target = f"{symbol} {interval}" if symbol is not None else interval
    waited = f"after waiting {wait_seconds:g}s" if wait else "without waiting"
    return ConflictError(
        f"OHLCV lock busy: {holder} of {target} could not take its lock {waited}. "
        "Retry later, or raise ohlcv.lock_wait_seconds."
    )


async def _try_lock(conn: asyncpg.Connection, mode: LockMode, key: tuple[int, int]) -> bool:
    function = _LOCK_FUNCTIONS[mode][1]
    return bool(await conn.fetchval(f"SELECT {function}($1::integer, $2::integer)", *key))


async def _wait_lock(conn: asyncpg.Connection, mode: LockMode, key: tuple[int, int], remaining: float) -> bool:
    """Wait in PostgreSQL's lock queue for at most ``remaining`` seconds; False when the wait ran out."""
    function = _LOCK_FUNCTIONS[mode][0]
    # Whole milliseconds, rounded up so the wait is never shorter than asked. A lock_timeout of 0 would
    # disable the timeout, so it is at least 1.
    milliseconds = max(1, math.ceil(remaining * 1000))
    await conn.execute("SELECT set_config('lock_timeout', $1, false)", str(milliseconds))
    try:
        await conn.execute(f"SELECT {function}($1::integer, $2::integer)", *key)
    except asyncpg.exceptions.LockNotAvailableError:
        return False
    return True


async def _release(conn: asyncpg.Connection, held: list[tuple[LockMode, tuple[int, int]]]) -> None:
    """Release the held keys in the reverse of the order they were taken."""
    for mode, key in reversed(held):
        function = _LOCK_FUNCTIONS[mode][2]
        try:
            await conn.execute(f"SELECT {function}($1::integer, $2::integer)", *key)
        except (asyncpg.PostgresError, asyncpg.InterfaceError) as exc:
            # The pool's connection reset drops any lock still held when the connection is returned.
            log.warning("ohlcv.lock_release_failed", key=key, error=str(exc))


@asynccontextmanager
async def hold_ohlcv_locks(
    conn: asyncpg.Connection,
    holder: OhlcvLockHolder,
    interval: str,
    symbol: str | None = None,
    *,
    wait: bool = True,
    wait_seconds: float,
    deadline: float | None = None,
) -> AsyncIterator[None]:
    """Hold the OHLCV advisory locks of ``holder`` on ``conn`` for the body.

    The interval lock is taken before the ``(symbol, interval)`` lock. One deadline covers both keys:
    ``deadline`` (a ``time.monotonic()`` value) when given, else ``wait_seconds`` from now. With
    ``wait=True`` a request waits in PostgreSQL's lock queue, so a request for an exclusive lock is not
    overtaken by a shared one that arrives later. A wait that passes the deadline, or with ``wait=False`` a
    busy lock, raises ``ConflictError``. The locks are released when the body ends or raises.

    ``conn`` must not be in a transaction: a busy key would abort it, and session locks outlive a rollback.
    The body may open its own transactions on ``conn``, but must close them before it ends.
    """
    if conn.is_in_transaction():
        raise ValueError("hold_ohlcv_locks: the connection must not be in a transaction")
    interval_mode, symbol_mode = HOLDER_MODES[holder]
    if symbol_mode is not None and symbol is None:
        raise ValueError(f"hold_ohlcv_locks: holder {holder!r} takes the (symbol, interval) lock and needs a symbol")

    keys: list[tuple[LockMode, tuple[int, int]]] = []
    if interval_mode is not None:
        keys.append((interval_mode, interval_lock_key(interval)))
    if symbol_mode is not None and symbol is not None:
        keys.append((symbol_mode, symbol_interval_lock_key(symbol, interval)))

    if deadline is None:
        deadline = time.monotonic() + wait_seconds

    held: list[tuple[LockMode, tuple[int, int]]] = []
    try:
        try:
            for mode, key in keys:
                remaining = deadline - time.monotonic()
                if wait and remaining > 0:
                    taken = await _wait_lock(conn, mode, key, remaining)
                else:
                    # No wait asked for, or no time left: one try.
                    taken = await _try_lock(conn, mode, key)
                if not taken:
                    raise _busy(holder, symbol, interval, wait, wait_seconds)
                held.append((mode, key))
        finally:
            if wait and keys:
                # The caller's own statements on this connection have no timeout.
                await conn.execute("RESET lock_timeout")
        yield
    finally:
        await _release(conn, held)


async def run_in_thread_to_completion(func: Callable[..., _T], *args: Any) -> _T:
    """Run ``func(*args)`` in a worker thread and wait for it, even when the caller is cancelled.

    A thread cannot be stopped. When the awaiting task is cancelled, this keeps waiting, through any further
    cancellation, until ``func`` returns or raises, and only then re-raises ``CancelledError``. A caller's lock
    context therefore never exits while the thread is still writing.
    """
    task = asyncio.ensure_future(asyncio.to_thread(func, *args))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        while not task.done():
            try:
                await asyncio.wait({task})
            except asyncio.CancelledError:
                continue
        if not task.cancelled():
            task.exception()  # retrieved, so an error of the abandoned call is not reported as unretrieved
        raise
