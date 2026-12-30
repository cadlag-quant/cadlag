# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""One owner at a time for a session's broker deals and for its orders whose outcome is not known."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any
from weakref import WeakValueDictionary

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from uuid import UUID

__all__ = ["owned_session", "require_owned"]

# Kept for the process and not in an object that uses them, so all of them share one lock per session. A lock that
# nobody holds or waits for disappears.
_locks: WeakValueDictionary[UUID, asyncio.Lock] = WeakValueDictionary()
_owned_by_task: dict[asyncio.Task[Any], UUID] = {}


@asynccontextmanager
async def owned_session(session_id: UUID) -> AsyncIterator[None]:
    """Own a session while the block runs, after waiting for its present owner; the block's end gives it back.

    A task owns one session at a time, so no two tasks can wait for each other. One that asks for a second session,
    or again for its own, gets a ``RuntimeError`` at once.
    """
    task = _this_task()
    if task in _owned_by_task:
        raise RuntimeError(f"cannot own session {session_id}: this task already owns session {_owned_by_task[task]}")
    lock = _locks.get(session_id)
    if lock is None:
        lock = _locks[session_id] = asyncio.Lock()
    async with lock:
        _owned_by_task[task] = session_id
        try:
            yield
        finally:
            del _owned_by_task[task]


def require_owned(session_id: UUID) -> None:
    """Raise ``RuntimeError`` unless the current task owns the session."""
    if _owned_by_task.get(_this_task()) != session_id:
        raise RuntimeError(f"this task does not own session {session_id}")


def _this_task() -> asyncio.Task[Any]:
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("a session is owned by a running task")
    return task
